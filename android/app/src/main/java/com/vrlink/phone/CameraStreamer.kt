package com.vrlink.phone

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.media.Image
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.util.Range
import java.nio.ByteBuffer

/**
 * Rear-camera capture + RAW YUV/RGB transmission for visual odometry.
 *
 * Division of labour: the *phone* owns capture because those are free on its
 * dedicated video blocks; the Mac owns the tracking maths because that is the
 * part that needs a real CPU.
 *
 * The camera captures raw YUV/RGB frames at a modest resolution and frame rate
 * and transmits them uncompressed over USB. No H.264/JPEG encoding.
 *
 * Target: 480x270 @ 30 FPS, YUV420 or RGB888.
 */
class CameraStreamer(
    private val context: Context,
    private val link: LinkClient,
    private val onFatal: (String) -> Unit
) {
    companion object {
        private const val TAG = "VrLink.Camera"
        // Raw uncompressed stream at 30 FPS
        const val WIDTH = 480
        const val HEIGHT = 270
        const val FPS = 30
        // YUV420 format: Y plane + UV interleaved
        const val IMAGE_FORMAT = ImageFormat.YUV_420_888
        // Or RGB888 if preferred by Mac-side VIO
        // const val IMAGE_FORMAT = ImageFormat.RGB_888
    }

    private var camera: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var imageReader: ImageReader? = null
    private var thread: HandlerThread? = null
    private var handler: Handler? = null
    private var running = false
    private var frameIndex = 0L
    private var fpsRange: Range<Int>? = null

    @SuppressLint("MissingPermission")
    fun start() {
        if (running) return
        running = true
        thread = HandlerThread("vrlink-camera").also { it.start() }
        handler = Handler(thread!!.looper)

        // Create ImageReader for raw frame capture
        imageReader = ImageReader.newInstance(WIDTH, HEIGHT, IMAGE_FORMAT, 4)
        imageReader?.setOnImageAvailableListener({ reader ->
            if (!running) return@setOnImageAvailableListener
            val image = reader.acquireLatestImage()
            if (image != null) {
                try {
                    sendRawFrame(image)
                } finally {
                    image.close()
                }
            }
        }, handler)

        val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val cameraId = manager.cameraIdList.firstOrNull { id ->
            val chars = manager.getCameraCharacteristics(id)
            chars.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
        } ?: manager.cameraIdList.firstOrNull()

        if (cameraId == null) {
            onFatal("no camera available")
            return
        }

        fpsRange = try {
            chooseFpsRange(manager.getCameraCharacteristics(cameraId))
        } catch (t: Throwable) {
            Log.w(TAG, "cannot query FPS ranges: ${t.message}")
            null
        }

        try {
            manager.openCamera(cameraId, stateCallback, handler)
        } catch (e: SecurityException) {
            onFatal("camera permission not granted")
        }
    }

    fun stop() {
        running = false
        try {
            session?.close()
            camera?.close()
        } catch (e: Exception) {
            Log.w(TAG, "capture shutdown: ${e.message}")
        }
        session = null
        camera = null
        imageReader?.close()
        imageReader = null
        thread?.quitSafely()
        thread = null
        handler = null
    }

    /**
     * Pick a target FPS range the camera actually advertises.
     */
    private fun chooseFpsRange(chars: CameraCharacteristics): Range<Int>? {
        val ranges = chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
            ?: return null
        return ranges.filter { it.upper >= FPS }.minByOrNull { it.upper - FPS }
            ?: ranges.maxByOrNull { it.upper }
    }

    val isSupported: Boolean
        get() = true

    private val stateCallback = object : CameraDevice.StateCallback() {
        override fun onOpened(device: CameraDevice) {
            camera = device
            openSession(device)
        }

        override fun onDisconnected(device: CameraDevice) {
            device.close()
            camera = null
            onFatal("camera disconnected")
        }

        override fun onError(device: CameraDevice, error: Int) {
            device.close()
            camera = null
            onFatal("camera error $error")
        }
    }

    private fun openSession(device: CameraDevice) {
        val readerSurface = imageReader?.surface ?: return
        try {
            val request = device.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
                addTarget(readerSurface)
                try {
                    fpsRange?.let { set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
                    set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                    // Continuous video AF: exposure hunting is a classic source
                    // of VIO feature dropouts, but the mode is not available on
                    // every sensor, so never let it abort the session.
                    set(CaptureRequest.CONTROL_AF_MODE,
                        CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
                } catch (t: Throwable) {
                    Log.w(TAG, "capture request tuning skipped: ${t.message}")
                }
            }
            device.createCaptureSession(listOf(readerSurface), object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) {
                    session = s
                    s.setRepeatingRequest(request.build(), null, handler)
                    Log.i(TAG, "camera streaming ${WIDTH}x$HEIGHT @$FPS raw ${ImageFormat.getBitsPerPixel(IMAGE_FORMAT)}bpp")
                }

                override fun onConfigureFailed(s: CameraCaptureSession) {
                    onFatal("camera session configuration failed")
                }
            }, handler)
        } catch (e: Exception) {
            onFatal("camera session: ${e.message}")
        }
    }

    /**
     * Extract the Y-channel (luminance) from a YUV420 image as 8-bit grayscale.
     * This implements the FCBF requirement for uncompressed 8-bit grayscale Y-channel.
     * Returns byte array of size WIDTH * HEIGHT (8-bit per pixel).
     */
    private fun extractYChannel(image: Image): ByteArray {
        val planes = image.planes
        if (planes.size < 1) {
            return ByteArray(0)
        }

        val yPlane = planes[0]
        val yBuffer = yPlane.buffer
        val yRowStride = yPlane.rowStride
        val yPixelStride = yPlane.pixelStride

        val ySize = WIDTH * HEIGHT
        val yData = ByteArray(ySize)

        // Copy Y plane efficiently
        if (yPixelStride == 1 && yPlane.rowStride == WIDTH) {
            // Optimal case: tightly packed, can copy in one go
            val yBuffer = planes[0].buffer
            val yDataArray = ByteArray(WIDTH * HEIGHT)
            yBuffer.rewind()
            yBuffer.get(yDataArray)
            return yDataArray
        } else {
            // General case: row by row copy handling stride
            val yDataArray = ByteArray(WIDTH * HEIGHT)
            val yBuffer = yPlane.buffer
            for (y in 0 until HEIGHT) {
                val srcOffset = y * yPlane.rowStride
                yBuffer.position(srcOffset)
                yBuffer.get(yDataArray, y * WIDTH, WIDTH)
            }
            return yDataArray
        }
    }

    /**
     * Send only the Y-channel (8-bit grayscale) over the link.
     * This replaces the full YUV420 transmission with uncompressed 8-bit grayscale.
     */
    private fun sendYChannelFrame(image: Image) {
        if (!running) return

        val planes = image.planes
        if (planes.size < 1) return

        // Extract Y channel
        val yData = extractYChannel(image)
        if (yData.size == 0) return

        frameIndex++
        val keyframe = true // Every frame is a keyframe
        // Send as YUV420 with zeroed UV - Mac will decode as grayscale
        // We send Y + zeroed UV to maintain protocol compatibility
        val ySize = WIDTH * HEIGHT
        val uvSize = (WIDTH / 2) * (HEIGHT / 2) * 2
        val totalSize = ySize + uvSize
        val frameData = ByteArray(totalSize)

        // Copy Y plane
        yData.copyInto(frameData, 0, 0, ySize)

        // Zero UV plane (grayscale)
        for (i in ySize until totalSize) {
            frameData[i] = 128.toByte() // 128 = neutral UV (grayscale)
        }

        link.sendCameraFrame(frameData, true, WIDTH, HEIGHT)
    }

    /**
     * Send raw YUV/RGB frame data over the link.
     * Now uses Y-channel only mode for FCBF compliance.
     */
    private fun sendRawFrame(image: Image) {
        // For FCBF compliance, use Y-channel only mode
        sendYChannelFrame(image)
    }
}