package com.vrlink.phone

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.media.MediaCodec
import android.media.MediaFormat
import android.os.Build
import android.util.Log
import android.view.SurfaceHolder
import android.view.SurfaceView

/**
 * Displays the stereo frame the Mac streams back.
 *
 * Two paths, because the Mac may send either:
 *
 *  * **RAW_RGB** - used by the default/low-latency configuration and by the
 *    simulator. Blitted straight into the surface with no decoder in the loop.
 *  * **H.264/H.265** - handed to a hardware `MediaCodec` decoding directly onto
 *    the display surface, so frames never round-trip through system memory.
 *
 * The view also draws an alignment overlay (a centre line per eye) which is what
 * you actually need when seating a phone into a DIY headset.
 *
 * Note on presentation: this renderer does NOT re-apply lens distortion. The Mac
 * already warps each eye for the headset optics (see `vr/vr/lens.py`), so doing
 * it again here would double-correct. Keeping the correction in one place is
 * deliberate.
 *
 * ## Decoder lifetime (this used to be the black-screen bug)
 *
 * `SurfaceView.holder.surface` returns a *new* `Surface` object on every call,
 * so comparing it with `==` is always false. The previous implementation did
 * exactly that and therefore released and re-created the decoder for every
 * frame-header datagram -- and the Mac sends a header before every fragment,
 * i.e. several times per frame. There was never a decoder alive long enough to
 * emit a frame. The decoder is now keyed on (mime, width, height) plus a
 * surface *generation* counter that only changes on surface create/destroy.
 */
class StereoRenderer(
    @Suppress("UNUSED_PARAMETER") private val context: Context,
    private val view: SurfaceView,
    private val onFps: (Float) -> Unit
) : SurfaceHolder.Callback {

    companion object {
        private const val TAG = "VrLink.Display"
        private const val SHOW_OVERLAY = true

        /** Drain at most this many decoded frames per input to avoid stalling RX. */
        private const val MAX_DRAIN_PER_CALL = 8

        /** Errors in a row before the decoder is rebuilt from scratch. */
        private const val MAX_CONSECUTIVE_ERRORS = 30

        /** Upper bound for one access unit; far above a 720p IDR. */
        private const val MAX_INPUT_BYTES = 1 shl 20
    }

    private var decoder: MediaCodec? = null
    private var decoderMime: String? = null
    private var decoderWidth = 0
    private var decoderHeight = 0

    /** Bumped on surface create/destroy; a decoder belongs to one generation. */
    private var surfaceGeneration = 0
    private var decoderGeneration = -1

    /** Feed nothing until the first keyframe after a (re)configure. */
    private var needKeyframe = true
    private var consecutiveErrors = 0

    private var bitmap: Bitmap? = null
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val overlayPaint = Paint().apply {
        color = Color.argb(90, 255, 255, 255)
        strokeWidth = 2f
    }

    private var frames = 0
    private var windowStart = System.currentTimeMillis()
    private var latestHeader: Protocol.DecodedFrameHeader? = null

    private var presented = 0L
    private var dropped = 0L
    //: Wall clock of the last rendered frame and the last accepted input.
    //: MediaCodec can wedge silently -- inputs are accepted, outputs never
    //: arrive, no exception is raised -- so a stall has to be detected and the
    //: decoder rebuilt rather than waiting for an error that never comes.
    private var lastPresentMs = 0L
    private var lastFeedMs = 0L

    init {
        view.holder.addCallback(this)
        view.keepScreenOn = true
    }

    // ------------------------------------------------------------------ //
    override fun surfaceCreated(holder: SurfaceHolder) {
        surfaceGeneration++
        Log.i(TAG, "surface created (generation $surfaceGeneration)")
    }

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        // A resize is handled by the decoder's scaler; the surface object itself
        // is unchanged, so this must NOT invalidate a working decoder.
        Log.i(TAG, "surface ${width}x$height")
    }

    override fun surfaceDestroyed(holder: SurfaceHolder) {
        surfaceGeneration++
        releaseDecoder()
        bitmap?.recycle()
        bitmap = null
        Log.i(TAG, "surface destroyed")
    }

    // ------------------------------------------------------------------ //
    fun onFrameHeader(header: Protocol.DecodedFrameHeader) {
        latestHeader = header
        if (header.codec == Protocol.Codec.H264 || header.codec == Protocol.Codec.H265) {
            ensureDecoder(header)
        }
    }

    fun onFrame(payload: ByteArray) {
        val header = latestHeader ?: return
        val showed = when (header.codec) {
            Protocol.Codec.RAW_RGB -> drawRaw(payload, header)
            Protocol.Codec.H264, Protocol.Codec.H265 -> feedDecoder(payload, header)
            else -> {
                Log.w(TAG, "unsupported codec ${header.codec}")
                false
            }
        }
        // The H.264 path counts each buffer in drainOutput (one input can render
        // more than one output); counting here too doubled the reported fps.
        if (!showed) dropped++
        else if (header.codec == Protocol.Codec.RAW_RGB) countFrame()
    }

    private fun drawRaw(payload: ByteArray, header: Protocol.DecodedFrameHeader): Boolean {
        val w = header.width
        val h = header.height
        if (w <= 0 || h <= 0 || payload.size < w * h * 3) return false
        val holder = view.holder
        if (!holder.surface.isValid) return false

        // The Mac sends side-by-side RGB; we blit the whole thing and let the
        // headset optics map each half to an eye.
        val pixels = IntArray(w * h)
        var src = 0
        for (i in 0 until w * h) {
            val r = payload[src].toInt() and 0xFF
            val g = payload[src + 1].toInt() and 0xFF
            val b = payload[src + 2].toInt() and 0xFF
            pixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            src += 3
        }

        val bmp = bitmap?.takeIf { it.width == w && it.height == h }
            ?: Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).also {
                bitmap?.recycle()
                bitmap = it
            }
        bmp.setPixels(pixels, 0, w, 0, 0, w, h)

        var canvas: Canvas? = null
        return try {
            canvas = holder.lockCanvas()
            if (canvas == null) {
                false
            } else {
                canvas.drawBitmap(bmp, null, Rect(0, 0, canvas.width, canvas.height), paint)
                drawOverlay(canvas)
                true
            }
        } catch (t: Throwable) {
            // Surface torn down between the validity check and lockCanvas.
            Log.w(TAG, "raw draw: ${t.message}")
            false
        } finally {
            if (canvas != null) {
                try {
                    holder.unlockCanvasAndPost(canvas)
                } catch (t: Throwable) {
                    Log.w(TAG, "unlockCanvasAndPost: ${t.message}")
                }
            }
        }
    }

    private fun drawOverlay(canvas: Canvas) {
        if (!SHOW_OVERLAY) return
        val midY = canvas.height / 2f
        canvas.drawLine(0f, midY, canvas.width.toFloat(), midY, overlayPaint)
        val eyeSplit = canvas.width / 2f
        canvas.drawLine(eyeSplit, 0f, eyeSplit, canvas.height.toFloat(), overlayPaint)
    }

    private fun countFrame() {
        frames++
        presented++
        lastPresentMs = System.currentTimeMillis()
        val now = System.currentTimeMillis()
        val elapsed = (now - windowStart) / 1000f
        if (elapsed >= 1f) {
            val fps = frames / elapsed
            // One line per second: enough to tell a starved decoder from a
            // damaged stream without spamming logcat at 30 fps.
            Log.i(TAG, String.format(java.util.Locale.US,
                "display %.1f fps, dropped %d, presented %d", fps, dropped, presented))
            onFps(fps)
            frames = 0
            windowStart = now
        }
    }

    /** Diagnostics for the setup panel; safe to call from any thread. */
    fun statsLine(): String =
        String.format(java.util.Locale.US, "display %d frames, %d dropped", presented, dropped)

    // ------------------------------------------------------------------ //
    // H.264 decode
    // ------------------------------------------------------------------ //
    private fun ensureDecoder(header: Protocol.DecodedFrameHeader) {
        val holder = view.holder
        if (!holder.surface.isValid) return
        if (header.width <= 0 || header.height <= 0) return

        val mime = if (header.codec == Protocol.Codec.H265)
            MediaFormat.MIMETYPE_VIDEO_HEVC else MediaFormat.MIMETYPE_VIDEO_AVC

        val current = decoder
        if (current != null &&
            decoderMime == mime &&
            decoderWidth == header.width &&
            decoderHeight == header.height &&
            decoderGeneration == surfaceGeneration
        ) {
            return
        }
        releaseDecoder()

        val format = MediaFormat.createVideoFormat(mime, header.width, header.height).apply {
            setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, MAX_INPUT_BYTES)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
                // 0 = realtime priority: the display pipeline must not queue
                // behind background work.
                setInteger(MediaFormat.KEY_PRIORITY, 0)
            }
        }
        try {
            val codec = MediaCodec.createDecoderByType(mime)
            codec.configure(format, holder.surface, null, 0)
            codec.start()
            decoder = codec
            decoderMime = mime
            decoderWidth = header.width
            decoderHeight = header.height
            decoderGeneration = surfaceGeneration
            needKeyframe = true
            consecutiveErrors = 0
            lastPresentMs = System.currentTimeMillis()
            Log.i(TAG, "decoder ready: $mime ${header.width}x${header.height}")
        } catch (t: Throwable) {
            decoder = null
            decoderMime = null
            decoderGeneration = -1
            Log.e(TAG, "decoder init failed: ${t.message}")
        }
    }

    private fun feedDecoder(payload: ByteArray, header: Protocol.DecodedFrameHeader): Boolean {
        val codec = decoder ?: return false
        // Joining a stream mid-GOP means the first frames reference pictures we
        // never saw; feeding them produces nothing but decoder errors.
        if (needKeyframe && !header.keyframe) return false
        val nowMs = System.currentTimeMillis()
        if (lastPresentMs > 0 && nowMs - lastPresentMs > 1800) {
            Log.w(TAG, "no frame for ${nowMs - lastPresentMs} ms; rebuilding decoder")
            releaseDecoder()
            needKeyframe = true
            return false
        }
        lastFeedMs = nowMs

        return try {
            val index = codec.dequeueInputBuffer(2000)
            if (index < 0) return false
            val buf = codec.getInputBuffer(index)
            if (buf == null || payload.size > buf.capacity()) {
                // Hand the buffer back untouched rather than throwing.
                codec.queueInputBuffer(index, 0, 0, 0, 0)
                Log.w(TAG, "decoder input too small for ${payload.size} bytes")
                return false
            }
            buf.clear()
            buf.put(payload)
            val ptsUs = if (header.ptsNs > 0) header.ptsNs / 1000 else System.nanoTime() / 1000
            codec.queueInputBuffer(index, 0, payload.size, ptsUs, 0)
            needKeyframe = false
            consecutiveErrors = 0
            drainOutput(codec)
            true
        } catch (t: Throwable) {
            consecutiveErrors++
            Log.w(TAG, "decode: ${t.message}")
            if (consecutiveErrors >= MAX_CONSECUTIVE_ERRORS) {
                Log.w(TAG, "decoder unhealthy; rebuilding on the next frame")
                releaseDecoder()
                needKeyframe = true
            }
            false
        }
    }

    private fun drainOutput(codec: MediaCodec) {
        val info = MediaCodec.BufferInfo()
        var n = 0
        while (n < MAX_DRAIN_PER_CALL) {
            val out = try {
                codec.dequeueOutputBuffer(info, 0)
            } catch (t: Throwable) {
                Log.w(TAG, "dequeueOutputBuffer: ${t.message}")
                return
            }
            when {
                out >= 0 -> {
                    val hasFrame = info.size > 0
                    codec.releaseOutputBuffer(out, hasFrame)   // render to the surface
                    if (hasFrame) countFrame()
                }
                out == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED ->
                    Log.i(TAG, "decoder format: ${codec.outputFormat}")
                out == MediaCodec.INFO_TRY_AGAIN_LATER -> return
                else -> return
            }
            n++
        }
    }

    fun releaseDecoder() {
        val codec = decoder
        decoder = null
        decoderMime = null
        decoderGeneration = -1
        needKeyframe = true
        if (codec != null) {
            try {
                codec.stop()
            } catch (t: Throwable) {
                Log.d(TAG, "decoder stop: ${t.message}")
            }
            try {
                codec.release()
            } catch (t: Throwable) {
                Log.w(TAG, "decoder release: ${t.message}")
            }
        }
    }

    fun release() {
        releaseDecoder()
        bitmap?.recycle()
        bitmap = null
        view.holder.removeCallback(this)
    }
}
