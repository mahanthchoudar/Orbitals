package com.vrlink.phone

import android.util.Log
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import javax.crypto.Mac
import javax.crypto.spec.SecretKeySpec

/**
 * The phone end of the vrlink link.
 *
 * Responsibilities, matching the architecture:
 *  - own the UDP socket and the packet sequence number,
 *  - pair with the Mac using a short code (HMAC-SHA256 challenge/response),
 *  - push pose / IMU / gesture packets, and hand received VR frames upward,
 *  - track RTT and loss, and drive reconnection with backoff.
 *
 * UDP is used for the media path on purpose: a retransmit stall on a pose
 * packet is strictly worse than dropping it, because the next pose supersedes
 * it within a few milliseconds.
 */
class LinkClient(
    private val macHost: String,
    private val macPort: Int,
    private val listener: Listener
) {
    interface Listener {
        /** First datagram seen: the link itself is up (not yet necessarily paired). */
        fun onConnected()
        /** Pairing succeeded; the channel is usable for streaming. */
        fun onPaired()
        fun onVrFrameHeader(header: Protocol.DecodedFrameHeader)
        fun onVrFrame(payload: ByteArray)
        fun onDisconnected(reason: String)
        fun onPairingFailed(reason: String)
        fun onStats(rttMs: Float, lossPercent: Float, fps: Float)
    }

    companion object {
        private const val TAG = "VrLink"
        private const val HEARTBEAT_MS = 500L
        private const val TIMEOUT_MS = 3000L
        private const val HISTORY = 64

        /** Fail visibly if the Mac never answers at all (wrong IP/firewall). */
        private const val CONNECT_TIMEOUT_MS = 5000L

        /**
         * Re-send the handshake while connected but unpaired. UDP loses the
         * occasional datagram; without this a single lost challenge or AUTH
         * leaves both sides waiting for the 3 s session timeout, which is what
         * made the first real-device pairing take ~10 s of retries.
         */
        private const val AUTH_RETRY_MS = 750L
        private const val RECONNECT_MIN_MS = 1000L
        private const val RECONNECT_MAX_MS = 8000L

        /** Refuse absurd fragment counts instead of allocating for them. */
        private const val MAX_FRAGMENTS = 4096
    }

    @Volatile private var socket: DatagramSocket? = null
    @Volatile private var macAddress: InetAddress? = null
    private val running = AtomicBoolean(false)
    private val sequence = AtomicInteger(0)
    private val sessionId = AtomicLong(System.nanoTime())

    private val connected = AtomicBoolean(false)
    //: True once we hold the session keys and can *read* sealed traffic.
    private val authenticated = AtomicBoolean(false)
    //: True once the Mac has accepted us and we may *write* sealed traffic.
    private val canSeal = AtomicBoolean(false)
    //: Whether the negotiated channel actually encrypts. Learned from the
    //: challenge; without it a fresh device would have to guess, and guessing
    //: wrong means the link never comes up (see Protocol/Handshake docs).
    private val encryptionEnabled = AtomicBoolean(false)
    private var sendKey: ByteArray? = null
    private var recvKey: ByteArray? = null
    private var macNonce: ByteArray? = null
    private var phoneNonce: ByteArray = ByteArray(16).also { java.util.Random().nextBytes(it) }
    private val sendCounter = AtomicLong(0)
    private val seenCounters = HashSet<Long>()

    private var lastRxMs = 0L
    private var lastTxMs = 0L
    private var lastRttEwma = 0f
    private val rttHistory = ArrayDeque<Float>()
    private var packetsReceived = 0
    private var packetsLost = 0
    private var lastSequence = -1
    private var framesThisSecond = 0
    private var framesDelivered = 0
    private var rateWindowStart = System.currentTimeMillis()

    private var thread: Thread? = null
    private var startedMs = 0L
    private var lastHelloMs = 0L
    private var lastAuthMs = 0L
    private var reconnectDelayMs = RECONNECT_MIN_MS
    private var connectTimeoutReported = false

    private val frameSerial = AtomicInteger(0)

    // --- inbound VR frame reassembly -----------------------------------
    private var vrHeader: Protocol.DecodedFrameHeader? = null
    private var vrSerial = -1L
    private var vrCount = 1
    private var vrTotal = 0
    private val vrParts = HashMap<Int, ByteArray>()
    //: The Mac sends each video fragment twice for loss tolerance; once a
    //: frame is delivered, its late duplicates must not be decoded again.
    private var lastDeliveredSerial = -1L

    val isConnected: Boolean get() = connected.get()

    fun start() {
        if (!running.compareAndSet(false, true)) return
        startedMs = System.currentTimeMillis()
        lastHelloMs = startedMs
        lastAuthMs = 0L
        macNonce = null
        reconnectDelayMs = RECONNECT_MIN_MS
        connectTimeoutReported = false
        // DNS resolution, socket creation and the first send are network
        // operations. Running them here (the UI thread) makes Android throw
        // NetworkOnMainThreadException, which silently killed the first HELLO
        // on a real device while looking like a Wi-Fi problem.
        thread = Thread({ receiveLoop() }, "vrlink-rx").apply { start() }
    }

    /** Resolve the Mac and open the UDP socket. Returns false on failure. */
    private fun openSocket(): Boolean {
        try {
            macAddress = InetAddress.getByName(macHost)
            socket = DatagramSocket().apply {
                soTimeout = 20
                sendBufferSize = 4 * 1024 * 1024
                receiveBufferSize = 4 * 1024 * 1024
            }
            return true
        } catch (t: Throwable) {
            // A bad host name or a closed socket must not crash the activity.
            running.set(false)
            socket = null
            Log.e(TAG, "cannot open link to $macHost:$macPort: ${t.message}")
            listener.onDisconnected("cannot reach $macHost:$macPort (${t.message})")
            return false
        }
    }

    fun stop() {
        running.set(false)
        // stop() is reachable from the RX thread (pairing failure). Joining
        // ourselves would stall for the full timeout for no reason.
        val t = thread
        if (t != null && t !== Thread.currentThread()) t.join(600)
        thread = null
        try {
            socket?.close()
        } catch (_: Exception) {
            // Already closed by the receive loop.
        }
        socket = null
        connected.set(false)
        authenticated.set(false)
        canSeal.set(false)
    }

    // ------------------------------------------------------------------ //
    // Sending
    // ------------------------------------------------------------------ //
    private fun nextSequence(): Int = sequence.incrementAndGet() and 0x7FFFFFFF

    private fun sendRaw(data: ByteArray) {
        val sock = socket ?: return
        val addr = macAddress ?: return
        try {
            val out = if (canSeal.get() && encryptionEnabled.get() && sendKey != null) seal(data) else data
            sock.send(DatagramPacket(out, out.size, addr, macPort))
            lastTxMs = System.currentTimeMillis()
        } catch (e: Exception) {
            // Class name matters: several Android socket failures report a null
            // message, which previously read as the useless "send failed: null".
            Log.w(TAG, "send failed: ${e.javaClass.simpleName}: ${e.message}")
        }
    }

    fun sendHello(deviceName: String = android.os.Build.MODEL) {
        // A fresh HELLO starts a fresh challenge exchange; the previous Mac
        // nonce must not be reused, or the retried AUTH is rejected outright.
        macNonce = null
        lastAuthMs = System.currentTimeMillis()
        sendRaw(Protocol.encode(Protocol.Type.HELLO, Protocol.encodeHello(deviceName, capabilities = 0x03)))
    }

    /** Phase 1: prove knowledge of the pairing code using the Mac's nonce. */
    fun sendAuth(pairingCode: String) {
        setPairingCode(pairingCode)
        sendAuth()
    }

    /** Sends AUTH using the code supplied to [setPairingCode]. */
    fun sendAuth() {
        val macN = macNonce ?: run {
            Log.w(TAG, "no Mac nonce received yet")
            return
        }
        if (pairingCodeBytes.isEmpty()) {
            listener.onPairingFailed("no pairing code supplied")
            return
        }
        val tag = hmac(pairingCodeBytes, phoneNonce + macN + "vrlink-auth".toByteArray())
        // Deliberately unsealed: the Mac cannot read our ciphertext until it has
        // verified this very message (see Handshake.can_seal).
        lastAuthMs = System.currentTimeMillis()
        sendRaw(Protocol.encode(Protocol.Type.AUTH, Protocol.encodeAuth(phoneNonce, tag)))
    }

    /** Ask the Mac to run a control command (calibrate / reset_origin / ...). */
    fun sendControl(command: String) {
        val body = "{\"command\":\"$command\"}".toByteArray(Charsets.UTF_8)
        sendRaw(Protocol.encode(Protocol.Type.CONTROL, body, sequence = nextSequence()))
    }

    fun sendPose(position: FloatArray, quaternionWxyz: FloatArray, state: Protocol.TrackingState) {
        sendRaw(Protocol.encode(Protocol.Type.POSE,
            Protocol.encodePose(position, quaternionWxyz, state), sequence = nextSequence()))
    }

    fun sendSlamPose(
        position: FloatArray,
        quaternionWxyz: FloatArray,
        state: Protocol.TrackingState = Protocol.TrackingState.TRACKING,
        confidence: Float = 1.0f,
        frameId: Long = 0L,
        timestampNs: Long = System.nanoTime()
    ) {
        sendRaw(Protocol.encode(Protocol.Type.SLAM_POSE,
            Protocol.encodeSlamPose(position, quaternionWxyz, state, confidence, frameId, timestampNs),
            sequence = nextSequence()))
    }

    fun sendImuBatch(samples: List<Protocol.ImuSample>) {
        if (samples.isEmpty()) return
        sendRaw(Protocol.encode(Protocol.Type.IMU_BATCH, Protocol.encodeImuBatch(samples), sequence = nextSequence()))
    }

    fun sendImu(accel: FloatArray, gyro: FloatArray, timestampNs: Long) {
        val sample = Protocol.ImuSample(
            tNs = timestampNs,
            ax = accel[0], ay = accel[1], az = accel[2],
            gx = gyro[0], gy = gyro[1], gz = gyro[2],
            accuracy = 3
        )
        sendRaw(Protocol.encode(Protocol.Type.IMU_BATCH, Protocol.encodeImuBatch(listOf(sample)), sequence = nextSequence()))
    }

    fun sendRotationVector(rotVec: FloatArray, timestampNs: Long) {
        // Send as SLAM_POSE with zero position, rotation vector as quaternion
        val position = floatArrayOf(0f, 0f, 0f)
        sendRaw(Protocol.encode(Protocol.Type.SLAM_POSE,
            Protocol.encodeSlamPose(position, rotVec, Protocol.TrackingState.TRACKING, 1.0f, 0L, timestampNs),
            sequence = nextSequence()))
    }

    fun sendGesture(name: String, hand: Int, confidence: Float, position: FloatArray) {
        val nm = name.toByteArray(Charsets.US_ASCII).let { if (it.size > 15) it.copyOf(15) else it }
        // 1 (length) + 15 (fixed name field) + 1 (hand) + 4 + 4 + 12 (xyz).
        val buf = java.nio.ByteBuffer.allocate(Protocol.GESTURE_BODY_BYTES)
            .order(java.nio.ByteOrder.LITTLE_ENDIAN)
        buf.put(nm.size.toByte())
        buf.put(nm)
        while (buf.position() < 16) buf.put(0)   // pad the 15-byte name field
        buf.put(hand.toByte())
        buf.putFloat(confidence)
        buf.putFloat(0f)
        position.forEach { buf.putFloat(it) }
        sendRaw(Protocol.encode(Protocol.Type.GESTURE, buf.array(), sequence = nextSequence()))
    }

    /**
     * Send one camera frame, split across as many datagrams as it needs.
     *
     * A single-datagram send looks fine until the payload passes ~65 KB, at
     * which point the socket refuses it (EMSGSIZE) and the Mac silently gets no
     * images. H.264 keyframes can be tens of kilobytes, so the frame is always
     * fragmented the same way the Mac fragments the VR frames it sends back.
     *
     * The fragment bookkeeping rides in the frame header's four reserved float
     * slots -- float32 represents these small integers exactly, so the 40-byte
     * header layout is unchanged: index, count, total bytes, frame serial.
     */
    fun sendCameraFrame(data: ByteArray, keyframe: Boolean, width: Int, height: Int) {
        // 9 KB, not the 65 KB UDP maximum: a 65 KB datagram is IP-fragmented
        // into ~45 pieces over Wi-Fi and one lost piece destroys the whole
        // frame. The Mac uses the same 9216-byte ceiling.
        val limit = minOf(Protocol.MAX_DATAGRAM_PAYLOAD, Protocol.SAFE_DATAGRAM_PAYLOAD)
        val count = if (data.isEmpty()) 1 else (data.size + limit - 1) / limit
        val serial = (frameSerial.incrementAndGet() and 0xFFFFFF).toFloat()
        for (i in 0 until count) {
            val start = i * limit
            val end = minOf(start + limit, data.size)
            val meta = floatArrayOf(i.toFloat(), count.toFloat(),
                data.size.toFloat(), serial)
            sendRaw(Protocol.encode(Protocol.Type.CAMERA_HEADER,
                Protocol.encodeFrameHeader(width, height, Protocol.Codec.H264,
                    System.nanoTime(), keyframe, meta),
                sequence = nextSequence()))
            sendRaw(Protocol.encode(Protocol.Type.CAMERA_FRAME,
                data.copyOfRange(start, end), sequence = nextSequence(),
                flags = if (keyframe) Protocol.Flag.KEYFRAME else 0))
        }
    }

    private fun sendPing() {
        sendRaw(Protocol.encode(Protocol.Type.PING, ByteArray(0), sequence = nextSequence()))
    }

    private fun sendHeartbeat() {
        sendRaw(Protocol.encode(Protocol.Type.HEARTBEAT, ByteArray(0), sequence = nextSequence()))
    }

    // ------------------------------------------------------------------ //
    // Receiving
    // ------------------------------------------------------------------ //
    private fun receiveLoop() {
        if (!openSocket()) return
        val sock = socket ?: return
        // Send the opening HELLO from this thread, never from the caller's.
        sendHello()
        Log.i(TAG, "link started toward $macHost:$macPort")
        val buffer = ByteArray(65507)
        while (running.get()) {
            try {
                val packet = DatagramPacket(buffer, buffer.size)
                sock.receive(packet)
                // Unseal as soon as we hold the keys *and* the peer encrypts --
                // which is earlier than "accepted", because the acceptance
                // itself arrives sealed when encryption is on.
                val raw = packet.data.copyOf(packet.length)
                val data = if (authenticated.get() && encryptionEnabled.get() && recvKey != null)
                    open(raw) else raw
                val decoded = Protocol.decode(data)
                lastRxMs = System.currentTimeMillis()
                noteSequence(decoded.header.sequence)   // feeds loss accounting
                if (!connected.get()) {
                    connected.set(true)
                    listener.onConnected()
                }
                when (decoded.header.type) {
                    Protocol.Type.AUTH_RESULT -> handleAuthResult(decoded.payload)
                    Protocol.Type.PONG -> handlePong()
                    Protocol.Type.VR_FRAME_HEADER ->
                        // Stored, not announced: a fragmented frame repeats its
                        // header before every datagram, and the renderer only
                        // wants to hear about each frame once.
                        vrHeader = Protocol.decodeFrameHeader(decoded.payload)
                    Protocol.Type.VR_FRAME -> {
                        framesThisSecond++
                        handleVrFrame(decoded.payload)
                    }
                    Protocol.Type.CONTROL -> Log.i(TAG, "control: ${String(decoded.payload)}")
                    Protocol.Type.ERROR -> Log.w(TAG, "peer error: ${String(decoded.payload)}")
                    else -> Unit
                }
            } catch (e: java.net.SocketTimeoutException) {
                tick()
            } catch (e: Exception) {
                if (running.get()) Log.w(TAG, "rx error: ${e.message}")
            }
        }
    }

    /**
     * Deliver a VR frame, reassembling it first if it arrived fragmented.
     *
     * A lost fragment means the frame is dropped rather than displayed
     * half-built, and the next frame's serial resets the buffer, so a partial
     * frame can never be mistaken for a complete one.
     */
    private fun handleVrFrame(payload: ByteArray) {
        val header = vrHeader
        val meta = header?.meta
        val index = meta?.getOrNull(0)?.toInt() ?: 0
        val count = meta?.getOrNull(1)?.toInt() ?: 1
        val total = meta?.getOrNull(2)?.toInt() ?: 0
        val serial = meta?.getOrNull(3)?.toLong() ?: 0L
        // Frames without meta carry no serial, so they cannot be deduplicated.
        if (meta != null && serial == lastDeliveredSerial) return

        if (count <= 1) {
            header?.let { listener.onVrFrameHeader(it) }
            if (meta != null) lastDeliveredSerial = serial
            framesDelivered++
            listener.onVrFrame(payload)
            return
        }
        if (count > MAX_FRAGMENTS || total <= 0 || total > Protocol.MAX_PAYLOAD) {
            vrParts.clear()
            vrSerial = -1L
            return
        }
        if (serial != vrSerial) {
            // New frame: whatever was buffered was never completed. Announce the
            // header now, since fragment order is not guaranteed.
            vrParts.clear()
            vrSerial = serial
            vrCount = count
            vrTotal = total
            header?.let { listener.onVrFrameHeader(it) }
        }
        vrParts[index] = payload
        if (vrParts.size < vrCount) return
        for (i in 0 until vrCount) if (!vrParts.containsKey(i)) return

        val out = ByteArray(vrTotal)
        var offset = 0
        for (i in 0 until vrCount) {
            val part = vrParts[i] ?: return
            if (offset + part.size > vrTotal) {
                vrParts.clear()
                vrSerial = -1L
                return
            }
            System.arraycopy(part, 0, out, offset, part.size)
            offset += part.size
        }
        vrParts.clear()
        vrSerial = -1L
        if (offset == vrTotal) {
            if (meta != null) lastDeliveredSerial = serial
            framesDelivered++
            listener.onVrFrame(out)
        }
    }

    private fun onPacket() {
        packetsReceived++
        reportStats()
    }

    /** Highest sequence seen; exposed so the UI can show a live loss figure. */
    val sequenceOfLastPacket: Int get() = lastSequence

    private fun handleAuthResult(payload: ByteArray) {
        if (payload.size < 17) {
            Log.w(TAG, "short AUTH_RESULT (${payload.size} bytes)")
            return
        }
        macNonce = payload.copyOfRange(0, 16)
        // Optional 18th byte tells us whether the Mac encrypts. Only trust it
        // when present so we stay compatible with older peers.
        if (payload.size >= 18) encryptionEnabled.set(payload[17].toInt() != 0)
        when (payload[16].toInt()) {
            0 -> {
                // Challenge: we can derive keys immediately because we now hold
                // both nonces. Sealing stays off until the Mac accepts.
                deriveKeys()
                authenticated.set(true)
                connectTimeoutReported = false
                reconnectDelayMs = RECONNECT_MIN_MS
                Log.i(TAG, "pairing challenge received (encryption=${encryptionEnabled.get()})")
                sendAuth()
            }
            1 -> {
                deriveKeys()
                authenticated.set(true)
                canSeal.set(true)
                connectTimeoutReported = false
                reconnectDelayMs = RECONNECT_MIN_MS
                Log.i(TAG, "paired with the Mac (encryption=${encryptionEnabled.get()})")
                listener.onPaired()
            }
            2 -> {
                connected.set(false)
                authenticated.set(false)
                canSeal.set(false)
                listener.onPairingFailed("Mac rejected the pairing code")
            }
        }
    }

    private fun handlePong() {
        val rtt = (System.currentTimeMillis() - lastTxMs).toFloat().coerceAtLeast(0f)
        lastRttEwma = if (lastRttEwma == 0f) rtt else lastRttEwma * 0.8f + rtt * 0.2f
        rttHistory.addLast(rtt)
        if (rttHistory.size > HISTORY) rttHistory.removeFirst()
    }

    private fun tick() {
        val now = System.currentTimeMillis()
        if (connected.get() && now - lastRxMs > TIMEOUT_MS) {
            connected.set(false)
            authenticated.set(false)
            canSeal.set(false)
            macNonce = null
            lastAuthMs = 0L
            reconnectDelayMs = RECONNECT_MIN_MS
            lastHelloMs = 0L
            startedMs = now
            Log.w(TAG, "link timed out; re-pairing")
            listener.onDisconnected("no packets for ${TIMEOUT_MS}ms")
        }

        if (!connected.get() && running.get()) {
            // Tell the user once when the Mac has never answered, instead of
            // leaving "connecting..." on screen forever.
            if (!connectTimeoutReported && now - startedMs > CONNECT_TIMEOUT_MS) {
                connectTimeoutReported = true
                listener.onDisconnected(
                    "no reply from $macHost:$macPort after ${CONNECT_TIMEOUT_MS}ms " +
                        "(check the IP, the port, Wi-Fi, and that vrlink-server is running)")
            }
            // Reconnect with exponential backoff: HELLO is unsealed, so the Mac
            // answers with a fresh challenge and we re-pair with the same code.
            if (now - lastHelloMs >= reconnectDelayMs) {
                lastHelloMs = now
                reconnectDelayMs = minOf(reconnectDelayMs * 2, RECONNECT_MAX_MS)
                authenticated.set(false)
                canSeal.set(false)
                sendHello()
                Log.i(TAG, "reconnect attempt toward $macHost:$macPort")
            }
        }

        if (connected.get() && now - lastTxMs >= HEARTBEAT_MS) {
            sendHeartbeat()
            sendPing()
        }

        // Connected but unpaired: keep the handshake moving instead of waiting
        // for the session timeout. HELLO when the challenge never arrived,
        // AUTH when it did.
        if (connected.get() && !canSeal.get() && now - lastAuthMs >= AUTH_RETRY_MS) {
            if (macNonce == null) sendHello() else sendAuth()
        }
        reportStats()
    }

    private fun reportStats() {
        val now = System.currentTimeMillis()
        val elapsed = (now - rateWindowStart) / 1000f
        if (elapsed >= 1f) {
            val fps = framesThisSecond / elapsed
            framesThisSecond = 0
            rateWindowStart = now
            val loss = if (packetsReceived + packetsLost == 0) 0f
            else 100f * packetsLost / (packetsReceived + packetsLost)
            Log.d(TAG, String.format(java.util.Locale.US,
                "rx datagrams %.0f/s, video frames %.1f/s, loss %.1f%%",
                fps, framesDelivered / elapsed, loss))
            framesDelivered = 0
            listener.onStats(lastRttEwma, loss, fps)
        }
    }

    private fun noteSequence(seq: Int) {
        if (lastSequence >= 0) {
            val gap = (seq - lastSequence) and 0x7FFFFFFF
            if (gap > 1 && gap < 1000) packetsLost += gap - 1
        }
        lastSequence = seq
        onPacket()
    }

    // ------------------------------------------------------------------ //
    // Security
    // ------------------------------------------------------------------ //
    private fun hmac(key: ByteArray, message: ByteArray): ByteArray {
        val mac = Mac.getInstance("HmacSHA256")
        mac.init(SecretKeySpec(key, "HmacSHA256"))
        return mac.doFinal(message)
    }

    private fun deriveKeys() {
        val macN = macNonce ?: return
        if (pairingCodeBytes.isEmpty()) return
        val base = hkdfExpand(pairingCodeBytes, phoneNonce + macN, "vrlink-session".toByteArray(), 96)
        // Mac encrypts with macToPhone; the phone therefore sends phoneToMac.
        sendKey = base.copyOfRange(32, 64)
        recvKey = base.copyOfRange(0, 32)
    }

    private var pairingCodeBytes: ByteArray = ByteArray(0)

    fun setPairingCode(code: String) {
        pairingCodeBytes = code.toByteArray(Charsets.US_ASCII)
    }

    private fun hkdfExpand(secret: ByteArray, salt: ByteArray, info: ByteArray, length: Int): ByteArray {
        val prk = hmac(if (salt.isEmpty()) "vrlink".toByteArray() else salt, secret)
        val out = ByteArray(length)
        var block = ByteArray(0)
        var counter = 1
        var offset = 0
        while (offset < length) {
            block = hmac(prk, block + info + byteArrayOf(counter.toByte()))
            val n = minOf(block.size, length - offset)
            System.arraycopy(block, 0, out, offset, n)
            offset += n
            counter++
        }
        return out
    }

    private fun keystream(key: ByteArray, nonce: ByteArray, length: Int): ByteArray {
        val out = ByteArray(length)
        var counter = 0L
        var offset = 0
        val md = java.security.MessageDigest.getInstance("SHA-256")
        while (offset < length) {
            md.reset()
            md.update(key); md.update(nonce)
            md.update(java.nio.ByteBuffer.allocate(8).order(java.nio.ByteOrder.LITTLE_ENDIAN).putLong(counter).array())
            val block = md.digest()
            val n = minOf(block.size, length - offset)
            System.arraycopy(block, 0, out, offset, n)
            offset += n
            counter++
        }
        return out
    }

    private fun xor(a: ByteArray, b: ByteArray): ByteArray {
        val out = ByteArray(a.size)
        for (i in a.indices) out[i] = (a[i].toInt() xor b[i].toInt()).toByte()
        return out
    }

    private fun seal(data: ByteArray): ByteArray {
        val key = sendKey ?: return data
        val counter = sendCounter.getAndIncrement()
        val nonce = java.nio.ByteBuffer.allocate(8).order(java.nio.ByteOrder.LITTLE_ENDIAN).putLong(counter).array()
        val ct = xor(data, keystream(key, nonce, data.size))
        val tag = hmac(key, nonce + ct)
        return nonce + ct + tag
    }

    private fun open(sealed: ByteArray): ByteArray {
        val key = recvKey ?: return sealed
        if (sealed.size < 40) throw Protocol.ProtocolException("sealed too short: ${sealed.size}")
        val nonce = sealed.copyOfRange(0, 8)
        val ct = sealed.copyOfRange(8, sealed.size - 32)
        val tag = sealed.copyOfRange(sealed.size - 32, sealed.size)
        val expected = hmac(key, nonce + ct)
        if (!tag.contentEquals(expected)) throw Protocol.ProtocolException("bad MAC")
        val counter = java.nio.ByteBuffer.wrap(nonce).order(java.nio.ByteOrder.LITTLE_ENDIAN).long
        synchronized(seenCounters) {
            if (seenCounters.contains(counter)) throw Protocol.ProtocolException("replayed datagram")
            seenCounters.add(counter)
            if (seenCounters.size > 4096) seenCounters.clear()
        }
        return xor(ct, keystream(key, nonce, ct.size))
    }
}
