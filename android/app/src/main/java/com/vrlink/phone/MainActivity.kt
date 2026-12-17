package com.vrlink.phone

import android.Manifest
import android.app.Activity
import android.content.SharedPreferences
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.util.Log
import android.view.SurfaceView
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import java.util.Locale

/**
 * The phone application: sensor streaming, the link, and stereo display.
 *
 * This class is deliberately thin glue. It owns the Android lifecycle and wires
 * three things together, each of which is independently testable:
 *
 *  - [SensorStreamer]  : IMU acquisition, batched for the wire
 *  - [CameraStreamer]  : camera capture + H.264 encoding for Mac VIO
 *  - [LinkClient]      : pairing, IMU/camera TX, frame RX
 *  - [StereoRenderer]  : the display surface the Mac's frames land on
 *
 * Tracking is Mac-side only via VIO (Visual-Inertial Odometry).
 * The phone streams IMU + camera data to the Mac, which runs VIO and renders.
 *
 * The one non-obvious rule: **all UI work happens on the main thread**. The link
 * and sensor callbacks arrive on their own threads, so every status update goes
 * through [postStatus].
 */
class MainActivity : Activity(), LinkClient.Listener {

    companion object {
        private const val TAG = "VrLink.Main"
        private const val REQ_CAMERA = 1001
        private const val DEFAULT_PORT = 47777
        private const val PREFS = "vrlink"

        private val CAMERA_PERMISSIONS = arrayOf(Manifest.permission.CAMERA)
    }

    private lateinit var surface: SurfaceView
    private lateinit var setupPanel: View
    private lateinit var hostEdit: EditText
    private lateinit var codeEdit: EditText
    private lateinit var connectButton: Button
    private lateinit var calibrateButton: Button
    private lateinit var recenterButton: Button
    private lateinit var statusText: TextView

    private var renderer: StereoRenderer? = null
    private var sensors: SensorStreamer? = null
    private var camera: CameraStreamer? = null
    private var link: LinkClient? = null
    private var prefs: SharedPreferences? = null

    private var uiVisible = true
    private var modeNote = "connecting..."
    private var statsNote = ""

    // ------------------------------------------------------------------ //
    // Lifecycle
    // ------------------------------------------------------------------ //
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // This panel reports a 49 px cutout on the short edge in landscape. By
        // default the window is inset by it, so the surface is only 1551 px
        // wide and the leftmost strip of the video is never shown. Draw under
        // the cutout: the optics crop the edges anyway.
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            window.attributes = window.attributes.apply {
                layoutInDisplayCutoutMode =
                        WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
            }
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            window.setDecorFitsSystemWindows(false)
        }
        setContentView(R.layout.activity_main)

        // Keep the panel awake: a headset that blanks mid-session is useless.
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        enterImmersive()

        surface = findViewById(R.id.surface)
        setupPanel = findViewById(R.id.setupPanel)
        hostEdit = findViewById(R.id.hostEdit)
        codeEdit = findViewById(R.id.codeEdit)
        connectButton = findViewById(R.id.connectButton)
        calibrateButton = findViewById(R.id.calibrateButton)
        recenterButton = findViewById(R.id.recenterButton)
        statusText = findViewById(R.id.statusText)

        prefs = getSharedPreferences(PREFS, MODE_PRIVATE)
        prefs?.getString("host", null)?.let { hostEdit.setText(it) }
        // The pairing code is a secret and is valid for one Mac run only; it is
        // deliberately never written to disk. A stale code would only fail.
        codeEdit.setText("")

        renderer = StereoRenderer(this, surface) { fps ->
            statsNote = String.format(Locale.US, "display %.1f fps", fps)
            postStatus()
        }

        // Tapping the screen brings the panel back so the session can be ended.
        surface.setOnClickListener { if (uiVisible) hideSetup() else showSetup() }

        connectButton.setOnClickListener { if (link == null) connect() else disconnect() }
        calibrateButton.setOnClickListener {
            link?.sendControl("calibrate")
            setStatus("asked the Mac to calibrate")
        }
        recenterButton.setOnClickListener {
            link?.sendControl("reset_origin")
            setStatus("asked the Mac to reset the world origin")
        }
    }

    override fun onResume() {
        super.onResume()
        enterImmersive()
        // Coming back from the background: restart the streams we released in
        // onPause, but only if a session is (still) open.
        if (link != null) {
            startSensors()
            startCamera()
        }
    }

    override fun onPause() {
        // A backgrounded headset session must not keep the camera and IMU
        // powered: both cost battery and the camera blocks other apps.
        camera?.stop()
        camera = null
        sensors?.stop()
        sensors = null
        super.onPause()
    }

    override fun onDestroy() {
        teardown()
        renderer?.release()
        renderer = null
        super.onDestroy()
    }

    // ------------------------------------------------------------------ //
    // Connect / teardown
    // ------------------------------------------------------------------ //
    private fun connect() {
        val hostSpec = hostEdit.text.toString().trim()
        if (hostSpec.isEmpty()) {
            setStatus("Enter the Mac's address first")
            return
        }
        val code = codeEdit.text.toString().trim()
        if (code.length != 6) {
            setStatus("Enter the 6-digit pairing code shown on the Mac")
            return
        }
        val (host, port) = splitHostPort(hostSpec)
        prefs?.edit()?.putString("host", hostSpec)?.apply()

        val client = LinkClient(host, port, this)
        link = client
        // The code must be in place *before* start(), because the client answers
        // the Mac's challenge automatically as soon as it arrives.
        client.setPairingCode(code)
        client.start()

        modeNote = "connecting to $host:$port"
        setStatus(modeNote)
        connectButton.text = getString(R.string.disconnect)

        startSensors()
        startCamera()
        hideSetup()
    }

    private fun disconnect() {
        teardown()
        modeNote = "disconnected"
        statsNote = ""
        setStatus("Disconnected")
        connectButton.text = getString(R.string.connect)
        showSetup()
    }

    private fun teardown() {
        camera?.stop()
        camera = null
        sensors?.stop()
        sensors = null
        link?.stop()
        link = null
    }

    /** `"host"`, `"host:port"`, or `"[v6::addr]:port"`. */
    private fun splitHostPort(spec: String): Pair<String, Int> {
        val close = spec.lastIndexOf(']')
        val colon = spec.lastIndexOf(':')
        if (colon > 0 && colon > close) {
            val host = spec.substring(0, colon).trim('[', ']')
            val port = spec.substring(colon + 1).toIntOrNull() ?: DEFAULT_PORT
            return host to port
        }
        return spec.trim('[', ']') to DEFAULT_PORT
    }

    // ------------------------------------------------------------------ //
    // Subsystems
    // ------------------------------------------------------------------ //
    private fun startSensors() {
        if (sensors != null) return
        val s = SensorStreamer(this) { batch -> link?.sendImuBatch(batch) }
        sensors = s
        Log.i(TAG, "sensor capabilities: ${s.capabilities()}")
        if (!s.supportsInertialTracking) {
            // Honest failure: without a gyro there is no 6DoF, and pretending
            // otherwise would be a 3DoF downgrade by accident.
            setStatus("This phone has no gyroscope/accelerometer: 6DoF is not possible.")
        }
        s.start()
    }

    private fun ensureCameraPermission() {
        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            requestPermissions(CAMERA_PERMISSIONS, REQ_CAMERA)
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int, permissions: Array<out String>, grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != REQ_CAMERA) return
        if (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            Log.w(TAG, "camera denied: Mac VIO unavailable")
            appendNote("camera denied (no VIO)")
        }
    }

    private fun startCamera() {
        val client = link ?: return
        if (camera != null) return
        val c = CameraStreamer(this, client) { reason ->
            Log.w(TAG, "camera: $reason")
            appendNote("camera: $reason")
        }
        camera = c
        if (!c.isSupported) {
            appendNote("no H.264 encoder")
            return
        }
        try {
            c.start()
        } catch (t: Throwable) {
            Log.w(TAG, "camera start failed: ${t.message}")
        }
    }

    // ------------------------------------------------------------------ //
    // LinkClient.Listener  (called from the link/sensor threads)
    // ------------------------------------------------------------------ //
    override fun onConnected() {
        appendNote("link up, pairing")
    }

    override fun onPaired() {
        Log.i(TAG, "paired; entering VR")
        modeNote = "Mac VIO, paired"
        // A reconnect re-pairs on its own; without this the setup panel stays
        // up over the stereo view and the video looks absent.
        runOnUiThread { hideSetup() }
        postStatus()
    }

    override fun onVrFrameHeader(header: Protocol.DecodedFrameHeader) {
        renderer?.onFrameHeader(header)
    }

    override fun onVrFrame(payload: ByteArray) {
        renderer?.onFrame(payload)
    }

    override fun onDisconnected(reason: String) {
        Log.w(TAG, "disconnected: $reason")
        runOnUiThread {
            // The client keeps retrying in the background; say so rather than
            // pretending the session is gone for good.
            setStatus("Disconnected: $reason — reconnecting…")
            showSetup()
        }
    }

    override fun onPairingFailed(reason: String) {
        Log.w(TAG, "pairing failed: $reason")
        runOnUiThread {
            setStatus("Pairing failed: $reason")
            connectButton.text = getString(R.string.connect)
            showSetup()
        }
        // Do not leave the camera and IMU streaming into a link that is gone.
        camera?.stop()
        camera = null
        sensors?.stop()
        sensors = null
        link?.stop()
        link = null
    }

    override fun onStats(rttMs: Float, lossPercent: Float, fps: Float) {
        statsNote = String.format(
            Locale.US, "rtt %.0f ms | loss %.1f%% | %.1f fps | Mac VIO",
            rttMs, lossPercent, fps
        )
        postStatus()
    }

    // ------------------------------------------------------------------ //
    // UI helpers
    // ------------------------------------------------------------------ //
    private fun setStatus(message: String) {
        statusText.text = message
    }

    private fun appendNote(note: String) {
        modeNote = note
        postStatus()
    }

    /** Compose and show the mode + link statistics. Safe from any thread. */
    private fun postStatus() {
        runOnUiThread {
            val text = if (statsNote.isEmpty()) modeNote else "$modeNote — $statsNote"
            statusText.text = text
        }
    }

    private fun showSetup() {
        uiVisible = true
        setupPanel.visibility = View.VISIBLE
    }

    private fun hideSetup() {
        uiVisible = false
        setupPanel.visibility = View.GONE
    }

    private fun enterImmersive() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            window.insetsController?.let { controller ->
                controller.hide(WindowInsets.Type.systemBars())
                controller.systemBarsBehavior =
                        WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            }
        } else {
            @Suppress("DEPRECATION")
            window.decorView.systemUiVisibility = (
                    View.SYSTEM_UI_FLAG_LAYOUT_STABLE
                            or View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION
                            or View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
                            or View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                            or View.SYSTEM_UI_FLAG_FULLSCREEN
                            or View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                    )
        }
    }
}
