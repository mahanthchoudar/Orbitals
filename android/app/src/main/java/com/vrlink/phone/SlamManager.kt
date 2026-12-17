package com.vrlink.phone

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * SLAM Manager for continuous sensor data streaming on the phone.
 * Streams raw IMU and camera data to Mac for VIO processing.
 * Does NOT perform tracking on phone - Mac-side VIO handles all 6DoF.
 */
class SlamManager(
    private val context: Context,
    private val linkClient: LinkClient,
    private val onFatal: (String) -> Unit
) {

    companion object {
        private const val TAG = "VrLink.Slam"
        private const val TARGET_IMU_HZ = 200
        private const val IMU_INTERVAL_MS = 1000L / TARGET_IMU_HZ
    }

    // Current tracking state (received from Mac)
    private val currentPose = AtomicReference<PoseData>(PoseData())
    private val trackingState = AtomicReference<SlamTrackingState>(SlamTrackingState.INITIALIZING)

    // IMU sensor handling
    private var sensorManager: SensorManager? = null
    private var accelerometer: Sensor? = null
    private var gyroscope: Sensor? = null
    private var rotationVector: Sensor? = null
    private var sensorHandler: Handler? = null
    private var sensorThread: HandlerThread? = null
    private var running = false
    private val frameId = AtomicLong(0)
    private val lastPoseTimestamp = AtomicLong(0)

    // Last IMU readings
    private var lastAccel = FloatArray(3)
    private var lastGyro = FloatArray(3)
    private var lastRotVec = FloatArray(4)

    data class PoseData(
        val positionX: Float = 0f,
        val positionY: Float = 0f,
        val positionZ: Float = 0f,
        val rotationX: Float = 0f,
        val rotationY: Float = 0f,
        val rotationZ: Float = 0f,
        val rotationW: Float = 1f,
        val confidence: Float = 0f,
        val timestampNs: Long = 0,
        val frameId: Long = 0,
        val state: SlamTrackingState = SlamTrackingState.INITIALIZING
    )

    enum class SlamTrackingState {
        INITIALIZING, TRACKING, LIMITED_TRACKING, LOST_TRACKING, RELOCALIZING
    }

    /**
     * Start sensor streaming.
     */
    fun start(): Boolean {
        if (running) return true

        sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
        accelerometer = sensorManager?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        gyroscope = sensorManager?.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
        rotationVector = sensorManager?.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)

        if (accelerometer == null || gyroscope == null) {
            Log.e(TAG, "Required sensors not available")
            onFatal("Required sensors not available")
            return false
        }

        running = true
        sensorThread = HandlerThread("vrlink-slam-sensors").also { it.start() }
        sensorHandler = Handler(sensorThread!!.looper)

        // Register sensor listeners
        sensorManager?.registerListener(sensorListener, accelerometer, SensorManager.SENSOR_DELAY_FASTEST, sensorHandler)
        sensorManager?.registerListener(sensorListener, gyroscope, SensorManager.SENSOR_DELAY_FASTEST, sensorHandler)
        rotationVector?.let { sensorManager?.registerListener(sensorListener, it, SensorManager.SENSOR_DELAY_FASTEST, sensorHandler) }

        // Start IMU pump for regular transmission
        sensorHandler!!.post(imuPump)

        Log.i(TAG, "SLAM sensor streaming started")
        return true
    }

    private val sensorListener = object : SensorEventListener {
        override fun onSensorChanged(event: SensorEvent) {
            when (event.sensor.type) {
                Sensor.TYPE_ACCELEROMETER -> {
                    lastAccel[0] = event.values[0]
                    lastAccel[1] = event.values[1]
                    lastAccel[2] = event.values[2]
                }
                Sensor.TYPE_GYROSCOPE -> {
                    lastGyro[0] = event.values[0]
                    lastGyro[1] = event.values[1]
                    lastGyro[2] = event.values[2]
                }
                Sensor.TYPE_ROTATION_VECTOR -> {
                    lastRotVec[0] = event.values[0]
                    lastRotVec[1] = event.values[1]
                    lastRotVec[2] = event.values[2]
                    lastRotVec[3] = if (event.values.size > 3) event.values[3] else 1f
                }
            }
        }

        override fun onAccuracyChanged(sensor: Sensor, accuracy: Int) {
            // Ignore
        }
    }

    /** IMU pump - runs at target frequency to send IMU data. */
    private val imuPump = object : Runnable {
        override fun run() {
            if (!running) return

            val timestampNs = System.nanoTime()
            val currentFrameId = frameId.incrementAndGet()

            // Send IMU data (accel + gyro)
            linkClient.sendImu(
                lastAccel.copyOf(),
                lastGyro.copyOf(),
                timestampNs
            )

            // Send rotation vector if available
            linkClient.sendRotationVector(
                lastRotVec.copyOf(),
                timestampNs
            )

            // Reschedule at target frequency
            if (running) {
                sensorHandler?.postDelayed(this, IMU_INTERVAL_MS)
            }
        }
    }

    /**
     * Update pose from Mac VIO backend.
     * Called when Mac sends back pose estimates.
     */
    fun updatePose(
        position: FloatArray,
        rotation: FloatArray,
        confidence: Float,
        state: SlamTrackingState,
        timestampNs: Long,
        frameId: Long
    ) {
        val poseData = PoseData(
            positionX = position[0],
            positionY = position[1],
            positionZ = position[2],
            rotationX = rotation[0],
            rotationY = rotation[1],
            rotationZ = rotation[2],
            rotationW = rotation[3],
            confidence = confidence,
            timestampNs = timestampNs,
            frameId = frameId,
            state = state
        )
        this.currentPose.set(poseData)
        this.trackingState.set(state)
        lastPoseTimestamp.set(timestampNs)
    }

    fun getCurrentPose(): PoseData {
        return currentPose.get()
    }

    fun getTrackingState(): SlamTrackingState {
        return trackingState.get()
    }

    fun isTracking(): Boolean {
        val state = trackingState.get()
        return state == SlamTrackingState.TRACKING || state == SlamTrackingState.LIMITED_TRACKING
    }

    fun getLastPoseTimestamp(): Long {
        return lastPoseTimestamp.get()
    }

    fun stop() {
        running = false
        sensorHandler?.removeCallbacksAndMessages(null)
        sensorThread?.quitSafely()
        sensorThread = null
        sensorHandler = null

        try {
            sensorManager?.unregisterListener(sensorListener)
        } catch (e: Exception) {
            Log.w(TAG, "Sensor unregister error: ${e.message}")
        }
        sensorManager = null
        accelerometer = null
        gyroscope = null
        rotationVector = null

        Log.i(TAG, "SLAM manager stopped")
    }

    fun pause() {
        sensorManager?.unregisterListener(sensorListener)
    }

    fun resume() {
        accelerometer?.let { sensorManager?.registerListener(sensorListener, it, SensorManager.SENSOR_DELAY_FASTEST, sensorHandler) }
        gyroscope?.let { sensorManager?.registerListener(sensorListener, it, SensorManager.SENSOR_DELAY_FASTEST, sensorHandler) }
        rotationVector?.let { sensorManager?.registerListener(sensorListener, it, SensorManager.SENSOR_DELAY_FASTEST, sensorHandler) }
        sensorHandler?.post(imuPump)
    }
}