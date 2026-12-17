package com.vrlink.phone

import android.content.Context
import android.graphics.*
import android.media.MediaCodec
import android.media.MediaFormat
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import java.nio.ByteBuffer
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * Two-layer display compositor for Orbitals AR system.
 *
 * Layer 1: Live camera feed (direct passthrough, 30 FPS target)
 * Layer 2: Blender rendered video (decoded from Mac, variable FPS)
 *
 * Layers are composited independently with proper alpha blending.
 * Layer 1 (camera) is always at full frame rate.
 * Layer 2 (Blender) updates at render frame rate.
 */
class LayerCompositor(
    private val context: Context,
    private val surfaceView: SurfaceView,
    private val onFpsUpdate: (Float, Float) -> Unit // (cameraFps, renderFps)
) : SurfaceHolder.Callback {

    companion object {
        private const val TAG = "VrLink.LayerCompositor"
        private const val TARGET_CAMERA_FPS = 30
        private const val MAX_RENDER_FPS = 30
        private const val DECODER_TIMEOUT_MS = 2000
        private const val FRAME_QUEUE_SIZE = 4
    }

    // Layer 1: Camera feed (direct passthrough)
    private var cameraFrame: Bitmap? = null
    private val cameraFrameLock = Any()
    private var cameraFrameTimestamp = 0L

    // Layer 2: Blender render (decoded video)
    private var renderFrame: Bitmap? = null
    private val renderFrameLock = Any()
    private var renderFrameTimestamp = 0L

    // MediaCodec decoder for Blender video
    private var decoder: MediaCodec? = null
    private var decoderFormat: MediaFormat? = null
    private var decoderSurface: Surface? = null
    private var decoderThread: HandlerThread? = null
    private var decoderHandler: Handler? = null
    private var decoderRunning = false

    // Frame queues for async processing
    private val pendingRenderFrames = ConcurrentLinkedQueue<ByteArray>()
    private val frameTimestamps = ConcurrentLinkedQueue<Long>()

    // FPS tracking
    private var cameraFrameCount = 0
    private var renderFrameCount = 0
    private var lastFpsReportTime = System.currentTimeMillis()
    private val cameraFpsHistory = mutableListOf<Long>()
    private val renderFpsHistory = mutableListOf<Long>()

    // State
    private var isRunning = false
    private var surfaceReady = false
    private var decoderInitialized = false
    private var lastRenderFrameTime = 0L

    // Rendering
    private val renderPaint = Paint(Paint.FILTER_BITMAP_FLAG).apply {
        isAntiAlias = true
    }
    private val cameraPaint = Paint(Paint.FILTER_BITMAP_FLAG).apply {
        isAntiAlias = true
    }

    // Canvas for compositing
    private var compositeCanvas: Canvas? = null
    private var compositeBitmap: Bitmap? = null

    init {
        surfaceView.holder.addCallback(this)
        surfaceView.setZOrderOnTop(false)
    }

    fun start() {
        if (isRunning) return
        isRunning = true
        decoderRunning = true

        // Start decoder thread
        decoderThread = HandlerThread("vrlink-decoder").apply { start() }
        decoderHandler = Handler(decoderThread!!.looper)

        // Initialize decoder for H.264
        initDecoder()

        Log.i(TAG, "LayerCompositor started")
    }

    fun stop() {
        isRunning = false
        decoderRunning = false

        // Stop decoder
        decoderHandler?.removeCallbacksAndMessages(null)
        decoderThread?.quitSafely()
        decoderThread = null
        decoderHandler = null

        // Release decoder
        try {
            decoder?.stop()
            decoder?.release()
        } catch (e: Exception) {
            Log.w(TAG, "Decoder release error: ${e.message}")
        }
        decoder = null
        decoderSurface?.release()
        decoderSurface = null
        decoderInitialized = false

        // Clear frames
        synchronized(cameraFrameLock) { cameraFrame = null }
        synchronized(renderFrameLock) { renderFrame = null }

        pendingRenderFrames.clear()
        frameTimestamps.clear()

        Log.i(TAG, "LayerCompositor stopped")
    }

    private fun initDecoder() {
        decoderHandler?.post {
            try {
                val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, 640, 360)
                format.setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, 640 * 360)
                format.setInteger(MediaFormat.KEY_MAX_WIDTH, 640)
                format.setInteger(MediaFormat.KEY_MAX_HEIGHT, 360)

                decoder = MediaCodec.createDecoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
                decoder?.configure(format, null, null, 0)
                decoder?.start()

                decoderInitialized = true
                Log.i(TAG, "H.264 decoder initialized")
            } catch (e: Exception) {
                Log.e(TAG, "Failed to initialize decoder: ${e.message}")
            }
        }
    }

    // Called from CameraStreamer with new camera frame
    fun onCameraFrame(yuvData: ByteArray, width: Int, height: Int, timestampNs: Long) {
        if (!isRunning) return

        // Create or update camera bitmap
        val cameraBmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)

        // Convert YUV420 to ARGB
        val yuv = yuvData
        val ySize = width * height
        val uvSize = (width / 2) * (height / 2) * 2

        // Simple YUV420 to ARGB conversion (basic implementation)
        // In production, use RenderScript or OpenGL for performance
        val yuvArray = yuvData
        val argb = IntArray(width * height)

        // Basic YUV420 to ARGB conversion
        val yPlane = yuvArray
        val uPlane = yuvArray.drop(ySize).take(width * height / 4)
        val vPlane = yuvArray.drop(ySize + uPlane.size)

        for (y in 0 until height) {
            for (x in 0 until width) {
                val yVal = (yuvArray[y * width + x].toInt() + 256) % 256
                val uIdx = (y / 2) * (width / 2) + (x / 2)
                val uVal = if (uIdx < uPlane.size) (uPlane[uIdx].toInt() + 256) % 256 else 128
                val vVal = if (uIdx < vPlane.size) (vPlane[uIdx].toInt() + 256) % 256 else 128

                val u = uVal - 128
                val v = vVal - 128

                var r = (yVal + 1.402 * v).toInt()
                var g = (yVal - 0.344 * (uVal - 128) - 0.714 * (vVal - 128)).toInt()
                var b = (yVal + 1.772 * u).toInt()

                r = r.coerceIn(0, 255)
                g = g.coerceIn(0, 255)
                b = b.coerceIn(0, 255)

                argb[y * width + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }

        val cameraBitmap = Bitmap.createBitmap(argb, 0, width, width, height, Bitmap.Config.ARGB_8888)

        synchronized(cameraFrameLock) {
            cameraFrame = cameraBitmap
            cameraFrameTimestamp = System.nanoTime()
        }

        updateCameraFps()
    }

    // Called from LinkClient when a new render frame arrives from Mac
    fun onRenderFrame(h264Data: ByteArray, width: Int, height: Int, timestampNs: Long, isKeyframe: Boolean) {
        if (!isRunning) return

        // Queue frame for decoding
        pendingRenderFrames.add(h264Data)
        frameTimestamps.add(timestampNs)

        // Process decoder queue
        processDecoderQueue()
    }

    private fun processDecoderQueue() {
        decoderHandler?.post {
            if (!decoderInitialized || !decoderRunning) return@post

            val decoder = this.decoder ?: return@post

            // Process all pending frames
            while (pendingRenderFrames.isNotEmpty()) {
                val data = pendingRenderFrames.poll() ?: return@post
                val timestamp = frameTimestamps.poll() ?: 0L

                try {
                    val inputIndex = decoder.dequeueInputBuffer(2000)
                    if (inputIndex >= 0) {
                        val inputBuffer = decoder.getInputBuffer(inputIndex)
                        inputBuffer?.clear()
                        inputBuffer?.put(pendingRenderFrames.peek()!!)
                        decoder.queueInputBuffer(inputIndex, 0, data.size, System.nanoTime() / 1000, 0)
                    }

                    val bufferInfo = MediaCodec.BufferInfo()
                    val outputIndex = decoder.dequeueOutputBuffer(bufferInfo, 0)
                    if (outputIndex >= 0) {
                        val outputBuffer = decoder.getOutputBuffer(outputIndex)
                        val decodedBmp = Bitmap.createBitmap(640, 360, Bitmap.Config.ARGB_8888)
                        // Copy to bitmap (simplified - in production use Surface)
                        decoder.releaseOutputBuffer(outputIndex, true)
                        onRenderFrameDecoded(decodedBmp, timestamp)
                    }
                } catch (e: Exception) {
                    Log.w(TAG, "Decoder error: ${e.message}")
                }
            }
        }
    }

    // Called when new render frame is decoded
    private fun onRenderFrameDecoded(bitmap: Bitmap, timestampNs: Long) {
        synchronized(renderFrameLock) {
            renderFrame = bitmap
            renderFrameTimestamp = timestampNs
            lastRenderFrameTime = System.currentTimeMillis()
        }
        updateRenderFps()
    }

    // SurfaceHolder.Callback
    override fun surfaceCreated(holder: SurfaceHolder) {
        surfaceReady = true
        Log.i(TAG, "Surface created")
    }

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        Log.i(TAG, "Surface changed: ${width}x${height}")

        // Recreate composite bitmap for new size
        compositeBitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        compositeCanvas = Canvas(compositeBitmap!!)
    }

    override fun surfaceDestroyed(holder: SurfaceHolder) {
        surfaceReady = false
        Log.i(TAG, "Surface destroyed")
    }

    // Main render loop - called from render thread
    fun renderFrame() {
        if (!isRunning || !surfaceReady) return

        val holder = surfaceView.holder
        val canvas = holder.lockCanvas() ?: return

        try {
            // Draw Layer 1: Camera feed (always on bottom)
            synchronized(cameraFrameLock) {
                cameraFrame?.let { cameraBmp ->
                    canvas.drawBitmap(cameraBmp, 0f, 0f, cameraPaint)
                }
            }

            // Draw Layer 2: Blender render (on top with alpha)
            synchronized(renderFrameLock) {
                renderFrame?.let { renderBmp ->
                    // Scale render to fit surface
                    val scaleX = surfaceView.width.toFloat() / renderBmp.width
                    val scaleY = surfaceView.height.toFloat() / renderBmp.height
                    val scale = minOf(scaleX, scaleY)

                    val scaledWidth = (renderBmp.width * scale).toInt()
                    val scaledHeight = (renderBmp.height * scale).toInt()
                    val left = (surfaceView.width - scaledWidth) / 2f
                    val top = (surfaceView.height - scaledHeight) / 2f

                    val dstRect = RectF(left, top, left + scaledWidth, top + scaledHeight)
                    canvas.drawBitmap(renderBmp, null, dstRect, renderPaint)
                }
            }

            // Draw FPS overlay
            drawFpsOverlay(canvas)

        } catch (e: Exception) {
            Log.e(TAG, "Render error: ${e.message}")
        } finally {
            holder.unlockCanvasAndPost(canvas)
        }
    }

    private fun updateCameraFps() {
        cameraFrameCount++
        val now = System.currentTimeMillis()
        if (now - lastFpsReportTime >= 1000) {
            val fps = cameraFrameCount.toFloat()
            cameraFpsHistory.add(cameraFrameCount.toLong())
            if (cameraFpsHistory.size > 5) cameraFpsHistory.removeAt(0)
            cameraFrameCount = 0
            lastFpsReportTime = now

            val avgCameraFps = cameraFpsHistory.average().toFloat()
            val avgRenderFps = if (renderFpsHistory.isNotEmpty()) renderFpsHistory.average().toFloat() else 0f
            onFpsUpdate(avgCameraFps, avgRenderFps)
        }
    }

    private fun updateRenderFps() {
        renderFrameCount++
        val now = System.currentTimeMillis()
        if (now - lastFpsReportTime >= 1000) {
            renderFrameCount = 0
            lastFpsReportTime = System.currentTimeMillis()
        }
    }

    private fun drawFpsOverlay(canvas: Canvas) {
        val paint = Paint().apply {
            color = Color.WHITE
            textSize = 24f
            isAntiAlias = true
            typeface = Typeface.MONOSPACE
        }

        val cameraFps = if (cameraFpsHistory.isNotEmpty()) cameraFpsHistory.average().toFloat() else 0f
        val renderFps = if (renderFpsHistory.isNotEmpty()) renderFpsHistory.average().toFloat() else 0f

        val text = "Cam: ${cameraFps.toInt()}fps | Render: ${renderFps.toInt()}fps"
        canvas.drawText(text, 16f, 40f, paint)
    }

    fun getCameraFps(): Float {
        return if (cameraFpsHistory.isNotEmpty()) cameraFpsHistory.average().toFloat() else 0f
    }

    fun getRenderFps(): Float {
        return if (renderFpsHistory.isNotEmpty()) renderFpsHistory.average().toFloat() else 0f
    }

    fun isRenderStale(maxAgeMs: Long = 2000): Boolean {
        return System.currentTimeMillis() - lastRenderFrameTime > maxAgeMs
    }

    fun getLastRenderTimestamp(): Long {
        return lastRenderFrameTime
    }
}