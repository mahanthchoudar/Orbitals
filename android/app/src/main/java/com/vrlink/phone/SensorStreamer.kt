package com.vrlink.phone

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import android.util.Log

/**
 * IMU acquisition, batched for the wire.
 *
 * Why batch: at 200 Hz a per-sample datagram would spend most of its bytes on
 * a 32-byte header. Accumulating ~4 samples per packet cuts the syscall rate by
 * 4x with no measurable change in freshness (~20 ms of buffering at 200 Hz).
 *
 * The Galaxy M06 exposes accelerometer, gyroscope and magnetometer. Each is
 * reported as present/absent at startup so the Mac can pick a fusion strategy
 * instead of assuming, and the accelerometer's reported value is passed through
 * unchanged -- the Mac's filter expects true device-frame units.
 */
class SensorStreamer(
    context: Context,
    private val onBatch: (List<Protocol.ImuSample>) -> Unit
) : SensorEventListener {

    companion object {
        private const val TAG = "VrLink.Sensors"
        const val TARGET_HZ = 200
        const val SAMPLES_PER_PACKET = 4
    }

    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val accel: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    private val gyro: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val mag: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_MAGNETIC_FIELD)
    private val rotationVector: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)

    private var thread: HandlerThread? = null
    private var handler: Handler? = null

    private var a = FloatArray(3)
    private var g = FloatArray(3)
    private val pending = ArrayList<Protocol.ImuSample>(SAMPLES_PER_PACKET)
    private var hasAccel = false
    private var hasGyro = false
    private var lastFlushNs = 0L

    /** True only when the sensors a 6DoF filter actually needs are present. */
    val supportsInertialTracking: Boolean get() = hasAccel && hasGyro

    fun capabilities(): Map<String, Boolean> = mapOf(
        "accelerometer" to (accel != null),
        "gyroscope" to (gyro != null),
        "magnetometer" to (mag != null),
        "rotation_vector" to (rotationVector != null)
    )

    fun start() {
        if (accel == null || gyro == null) {
            Log.e(TAG, "device lacks accelerometer or gyroscope; IMU streaming disabled")
        }
        thread = HandlerThread("vrlink-imu").also { it.start() }
        handler = Handler(thread!!.looper)
        val periodUs = 1_000_000 / TARGET_HZ
        accel?.let { sensorManager.registerListener(this, it, periodUs, handler) }
        gyro?.let { sensorManager.registerListener(this, it, periodUs, handler) }
        mag?.let { sensorManager.registerListener(this, it, periodUs, handler) }
        Log.i(TAG, "IMU started: ${capabilities()}")
    }

    fun stop() {
        sensorManager.unregisterListener(this)
        thread?.quitSafely()
        thread = null
        handler = null
    }

    override fun onSensorChanged(event: SensorEvent) {
        when (event.sensor.type) {
            Sensor.TYPE_ACCELEROMETER -> {
                a = event.values.copyOf(3)
                hasAccel = true
            }
            Sensor.TYPE_GYROSCOPE -> {
                g = event.values.copyOf(3)
                hasGyro = true
            }
            Sensor.TYPE_MAGNETIC_FIELD -> {
                /* magnetometer is optional; the Mac can consume it later */
            }
            else -> return
        }
        if (!hasAccel || !hasGyro) return

        // Gyroscope drives the sample cadence; accel is coincident at 200 Hz.
        if (event.sensor.type != Sensor.TYPE_GYROSCOPE) return

        val tNs = System.nanoTime()
        pending.add(Protocol.ImuSample(tNs, a[0], a[1], a[2], g[0], g[1], g[2]))
        if (pending.size >= SAMPLES_PER_PACKET) {
            onBatch(ArrayList(pending))
            pending.clear()
            lastFlushNs = tNs
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {
        Log.d(TAG, "accuracy changed: ${sensor?.name} -> $accuracy")
    }
}
