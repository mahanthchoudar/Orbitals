package com.vrlink.phone

import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * The vrlink wire protocol, byte-for-byte identical to
 * `src/vrlink/shared/protocol.py`.
 *
 * Header layout, little endian, 32 bytes total:
 *
 * ```
 * offset size field
 * 0      4    magic = 'VRLK'
 * 4      1    version
 * 5      1    message type
 * 6      1    flags
 * 7      1    reserved
 * 8      4    sequence (uint32)
 * 12     8    capture timestamp (int64 nanoseconds)
 * 20     4    payload length (uint32)
 * 24     8    session id (uint64)
 * ```
 *
 * Keeping this duplicated (rather than generated) is deliberate: the Android
 * side must not depend on the Mac's build, and 32 bytes of header is small
 * enough that a shared IDL would cost more than it saves. The layout is pinned
 * by tests on the Python side.
 */
object Protocol {
    val MAGIC = byteArrayOf('V'.code.toByte(), 'R'.code.toByte(), 'L'.code.toByte(), 'K'.code.toByte())
    const val VERSION = 1
    const val HEADER_SIZE = 32
    const val MAX_PAYLOAD = 4 * 1024 * 1024

    /** Largest whole datagram we will put on the wire (UDP/IPv4 maximum). */
    const val MAX_DATAGRAM = 65507

    /** Largest frame payload that fits in one datagram, header included. */
    const val MAX_DATAGRAM_PAYLOAD = MAX_DATAGRAM - HEADER_SIZE

    /**
     * Fragmentation ceiling used for media, matching the Mac's
     * `SAFE_DATAGRAM` (9216). Sending at the 65 KB UDP maximum invites IP
     * fragmentation, and one lost IP fragment loses the whole datagram.
     */
    const val SAFE_DATAGRAM = 9216
    const val SAFE_DATAGRAM_PAYLOAD = SAFE_DATAGRAM - HEADER_SIZE

    /** One packed IMU sample: t_ns(8) + 6 float32(24) + accuracy(1). Mirrors
     *  the Python `struct.Struct("<Q6fB")`; keep the two in step. */
    const val IMU_SAMPLE_BYTES = 33

    /** Gesture body: nameLen(1) + name(15) + hand(1) + conf(4) + extra(4) + xyz(12). */
    const val GESTURE_BODY_BYTES = 37

    /** Pose body: position(12) + quaternion wxyz(16) + state(1) + velocity(12). */
    const val POSE_BODY_BYTES = 41

    /** SLAM Pose body: position(12) + quaternion wxyz(16) + state(1) + confidence(4) + frameId(8) + timestampNs(8). */
    const val SLAM_POSE_BODY_BYTES = 53

    /** Frame header body: w(4) + h(4) + codec(4) + pts_ns(8) + keyframe(4) + meta(16). */
    const val FRAME_HEADER_BYTES = 40

    enum class Type(val id: Byte) {
        HELLO(1), HELLO_ACK(2), AUTH(3), AUTH_RESULT(4), PING(5), PONG(6),
        HEARTBEAT(7), CONTROL(8), ERROR(9), DISCONNECT(10),
        IMU_BATCH(20), POSE(21), CAMERA_HEADER(22), CAMERA_FRAME(23),
        HAND_LANDMARKS(24), GESTURE(25), SLAM_POSE(26),
        VR_FRAME_HEADER(40), VR_FRAME(41), UI_STATE(42), STATS(43);

        companion object {
            private val byId = values().associateBy { it.id }
            fun of(id: Byte): Type? = byId[id]
        }
    }

    object Flag {
        const val KEYFRAME = 0x01
        const val KEYPOINTS = 0x02
        const val COMPRESSED = 0x04
    }

    enum class Codec(val id: Int) {
        H264(1), H265(2), JPEG(3), RAW_RGB(4), YUV420(5);

        companion object {
            fun of(id: Int): Codec? = values().firstOrNull { it.id == id }
        }
    }

    enum class TrackingState(val id: Int) {
        INITIALIZING(0), TRACKING(1), PAUSED(2), LOST(3), RELOCALIZING(4)
    }

    data class Header(
        val type: Type,
        val sequence: Int,
        val timestampNs: Long,
        val payloadLength: Int,
        val sessionId: Long,
        val flags: Int
    )

    class Packet(val header: Header, val payload: ByteArray)

    class ProtocolException(message: String) : Exception(message)

    // ------------------------------------------------------------------ //
    // Framing
    // ------------------------------------------------------------------ //
    fun encode(
        type: Type,
        payload: ByteArray = ByteArray(0),
        sequence: Int = 0,
        timestampNs: Long = System.nanoTime(),
        sessionId: Long = 0L,
        flags: Int = 0
    ): ByteArray {
        require(payload.size <= MAX_PAYLOAD) { "payload too large" }
        val buf = ByteBuffer.allocate(HEADER_SIZE + payload.size).order(ByteOrder.LITTLE_ENDIAN)
        buf.put(MAGIC)
        buf.put(VERSION.toByte())
        buf.put(type.id)
        buf.put((flags and 0xFF).toByte())
        buf.put(0)
        buf.putInt(sequence)
        buf.putLong(timestampNs and 0x7FFFFFFFFFFFFFFFL)
        buf.putInt(payload.size)
        buf.putLong(sessionId)
        buf.put(payload)
        return buf.array()
    }

    fun decode(datagram: ByteArray): Packet {
        if (datagram.size < HEADER_SIZE) {
            throw ProtocolException("header truncated: ${datagram.size}")
        }
        val buf = ByteBuffer.wrap(datagram).order(ByteOrder.LITTLE_ENDIAN)
        val magic = ByteArray(4).also { buf.get(it) }
        if (!magic.contentEquals(MAGIC)) throw ProtocolException("bad magic")
        val version = buf.get().toInt()
        if (version != VERSION) throw ProtocolException("unsupported version $version")
        val typeId = buf.get()
        val type = Type.of(typeId) ?: throw ProtocolException("unknown type $typeId")
        val flags = buf.get().toInt() and 0xFF
        buf.get()  // reserved
        val sequence = buf.int
        val timestampNs = buf.long
        val payloadLength = buf.int
        val sessionId = buf.long
        if (payloadLength < 0 || payloadLength > MAX_PAYLOAD) {
            throw ProtocolException("payload too large: $payloadLength")
        }
        if (datagram.size - HEADER_SIZE != payloadLength) {
            throw ProtocolException("length mismatch")
        }
        val payload = ByteArray(payloadLength)
        buf.get(payload)
        return Packet(Header(type, sequence, timestampNs, payloadLength, sessionId, flags), payload)
    }

    // ------------------------------------------------------------------ //
    // Payloads
    // ------------------------------------------------------------------ //
    fun encodeHello(deviceName: String, capabilities: Int): ByteArray {
        val name = deviceName.toByteArray(Charsets.UTF_8).let {
            if (it.size > 63) it.copyOf(63) else it
        }
        val buf = ByteBuffer.allocate(3 + name.size).order(ByteOrder.LITTLE_ENDIAN)
        buf.put(capabilities.toByte())
        buf.putShort(name.size.toShort())
        buf.put(name)
        return buf.array()
    }

    fun encodeAuth(nonce: ByteArray, tag: ByteArray): ByteArray {
        require(nonce.size == 16 && tag.size == 32) { "auth nonce 16B, tag 32B" }
        return nonce + tag
    }

    /** `t_ns` (int64) then six float32 values (ax, ay, az, gx, gy, gz) + accuracy. */
    fun encodeImuBatch(samples: List<ImuSample>): ByteArray {
        // Capacity must match what we actually write, or the buffer overflows.
        val buf = ByteBuffer.allocate(2 + samples.size * IMU_SAMPLE_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)
        buf.putShort(samples.size.toShort())
        for (s in samples) {
            buf.putLong(s.tNs)
            buf.putFloat(s.ax); buf.putFloat(s.ay); buf.putFloat(s.az)
            buf.putFloat(s.gx); buf.putFloat(s.gy); buf.putFloat(s.gz)
            buf.put(s.accuracy.toByte())
        }
        return buf.array()
    }

    fun encodePose(
        position: FloatArray,
        quaternionWxyz: FloatArray,
        state: TrackingState = TrackingState.TRACKING,
        velocity: FloatArray = FloatArray(3)
    ): ByteArray {
        require(position.size == 3 && quaternionWxyz.size == 4 && velocity.size == 3)
        val buf = ByteBuffer.allocate(POSE_BODY_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        position.forEach { buf.putFloat(it) }
        quaternionWxyz.forEach { buf.putFloat(it) }
        buf.put(state.id.toByte())
        velocity.forEach { buf.putFloat(it) }
        return buf.array()
    }

    fun encodeSlamPose(
        position: FloatArray,
        quaternionWxyz: FloatArray,
        state: TrackingState = TrackingState.TRACKING,
        confidence: Float = 1.0f,
        frameId: Long = 0L,
        timestampNs: Long = System.nanoTime()
    ): ByteArray {
        require(position.size == 3 && quaternionWxyz.size == 4)
        val buf = ByteBuffer.allocate(SLAM_POSE_BODY_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        position.forEach { buf.putFloat(it) }
        quaternionWxyz.forEach { buf.putFloat(it) }
        buf.put(state.id.toByte())
        buf.putFloat(confidence)
        buf.putLong(frameId)
        buf.putLong(timestampNs)
        return buf.array()
    }

    fun decodeSlamPose(body: ByteArray): SlamPoseData {
        if (body.size < SLAM_POSE_BODY_BYTES) {
            throw ProtocolException("SLAM pose payload too small: ${body.size}")
        }
        val buf = ByteBuffer.wrap(body).order(ByteOrder.LITTLE_ENDIAN)
        val position = floatArrayOf(buf.getFloat(), buf.getFloat(), buf.getFloat())
        val quaternionWxyz = floatArrayOf(buf.getFloat(), buf.getFloat(), buf.getFloat(), buf.getFloat())
        val stateId = buf.get().toInt()
        val state = TrackingState.values().firstOrNull { it.id == stateId } ?: TrackingState.LOST
        val confidence = buf.getFloat()
        val frameId = buf.getLong()
        val timestampNs = buf.getLong()
        return SlamPoseData(position, quaternionWxyz, state, confidence, frameId, timestampNs)
    }

    data class SlamPoseData(
        val position: FloatArray,
        val quaternionWxyz: FloatArray,
        val state: TrackingState,
        val confidence: Float,
        val frameId: Long,
        val timestampNs: Long
    )

    fun encodeFrameHeader(
        width: Int, height: Int, codec: Codec, ptsNs: Long,
        keyframe: Boolean, meta: FloatArray = FloatArray(4)
    ): ByteArray {
        val buf = ByteBuffer.allocate(FRAME_HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        buf.putInt(width); buf.putInt(height); buf.putInt(codec.id)
        buf.putLong(ptsNs)
        buf.putInt(if (keyframe) 1 else 0)
        repeat(4) { buf.putFloat(if (it < meta.size) meta[it] else 0f) }
        return buf.array()
    }

    data class DecodedFrameHeader(
        val width: Int, val height: Int, val codec: Codec,
        val ptsNs: Long, val keyframe: Boolean, val meta: FloatArray
    )

    fun decodeFrameHeader(payload: ByteArray): DecodedFrameHeader {
        val buf = ByteBuffer.wrap(payload).order(ByteOrder.LITTLE_ENDIAN)
        val width = buf.int
        val height = buf.int
        val codec = Codec.of(buf.int) ?: throw ProtocolException("unknown codec")
        val pts = buf.long
        val keyframe = buf.int == 1
        val meta = FloatArray(4) { buf.float }
        return DecodedFrameHeader(width, height, codec, pts, keyframe, meta)
    }

    data class ImuSample(
        val tNs: Long,
        val ax: Float, val ay: Float, val az: Float,
        val gx: Float, val gy: Float, val gz: Float,
        val accuracy: Int = 3
    )
}
