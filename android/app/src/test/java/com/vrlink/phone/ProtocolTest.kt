package com.vrlink.phone

import org.junit.Assert.*
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets

/**
 * Unit tests for the vrlink wire protocol.
 * These tests verify byte-exact compatibility with the Python implementation
 * in src/vrlink/shared/protocol.py.
 */
class ProtocolTest {

    @Test
    fun testHeaderEncoding() {
        val buf = ByteBuffer.allocate(Protocol.HEADER_SIZE).order(ByteOrder.LITTLE_ENDIAN)
        buf.put(Protocol.MAGIC)
        buf.put(Protocol.VERSION.toByte())
        buf.put(Protocol.Type.POSE.id)
        buf.put(0.toByte())
        buf.put(0.toByte())
        buf.putInt(42)
        buf.putLong(123456789012345L)
        buf.putInt(41) // POSE body size
        buf.putLong(0xDEADBEEFL)

        val header = buf.array()
        assertEquals(Protocol.HEADER_SIZE, header.size)

        // Verify magic
        assertArrayEquals(Protocol.MAGIC, header.copyOfRange(0, 4))
        assertEquals(Protocol.VERSION, header[4].toInt())
        assertEquals(Protocol.Type.POSE.id.toInt(), header[5].toInt())
    }

    @Test
    fun testHeaderDecoding() {
        val buf = ByteBuffer.allocate(Protocol.HEADER_SIZE + 41).order(ByteOrder.LITTLE_ENDIAN)
        buf.put(Protocol.MAGIC)
        buf.put(Protocol.VERSION.toByte())
        buf.put(Protocol.Type.POSE.id)
        buf.put(0.toByte())
        buf.put(0.toByte())
        buf.putInt(42)
        buf.putLong(123456789012345L)
        buf.putInt(41)
        buf.putLong(0xDEADBEEFL)
        buf.put(ByteArray(41)) // dummy payload

        val packet = Protocol.decode(buf.array())
        assertEquals(Protocol.Type.POSE, packet.header.type)
        assertEquals(42, packet.header.sequence)
        assertEquals(123456789012345L, packet.header.timestampNs)
        assertEquals(41, packet.header.payloadLength)
        assertEquals(0xDEADBEEFL, packet.header.sessionId)
    }

    @Test
    fun testHelloEncoding() {
        val payload = Protocol.encodeHello("TestDevice", 0x03)
        val buf = ByteBuffer.wrap(payload).order(ByteOrder.LITTLE_ENDIAN)

        val capabilities = buf.get().toInt()
        val nameLen = buf.getShort().toInt()
        val nameBytes = ByteArray(nameLen)
        buf.get(nameBytes)
        val name = String(nameBytes)

        assertEquals(0x03, capabilities)
        assertEquals("TestDevice", name)
    }

    @Test
    fun testPoseEncoding() {
        val position = floatArrayOf(1.0f, 2.0f, 3.0f)
        val quaternion = floatArrayOf(1.0f, 0.0f, 0.0f, 0.0f) // w, x, y, z
        val velocity = floatArrayOf(0.1f, 0.2f, 0.3f)

        val payload = Protocol.encodePose(position, quaternion, Protocol.TrackingState.TRACKING, velocity)
        assertEquals(Protocol.POSE_BODY_BYTES, payload.size)

        val buf = ByteBuffer.wrap(payload).order(ByteOrder.LITTLE_ENDIAN)
        val epsilon = 1e-6f
        assertEquals(1.0f, buf.getFloat(), epsilon)
        assertEquals(2.0f, buf.getFloat(), epsilon)
        assertEquals(3.0f, buf.getFloat(), epsilon)
        assertEquals(1.0f, buf.getFloat(), epsilon) // w
        assertEquals(0.0f, buf.getFloat(), epsilon) // x
        assertEquals(0.0f, buf.getFloat(), epsilon) // y
        assertEquals(0.0f, buf.getFloat(), epsilon) // z
        assertEquals(Protocol.TrackingState.TRACKING.id, buf.get().toInt())
        assertEquals(0.1f, buf.getFloat(), epsilon)
        assertEquals(0.2f, buf.getFloat(), epsilon)
        assertEquals(0.3f, buf.getFloat(), epsilon)
    }

    @Test
    fun testFrameHeaderEncoding() {
        val meta = floatArrayOf(0f, 1f, 1000f, 42f) // index, count, total, serial
        val payload = Protocol.encodeFrameHeader(640, 480, Protocol.Codec.H264, 123456789L, true, meta)
        assertEquals(Protocol.FRAME_HEADER_BYTES, payload.size)

        val decoded = Protocol.decodeFrameHeader(payload)
        assertEquals(640, decoded.width)
        assertEquals(480, decoded.height)
        assertEquals(Protocol.Codec.H264, decoded.codec)
        assertEquals(123456789L, decoded.ptsNs)
        assertTrue(decoded.keyframe)
        for (i in 0..3) {
            assertEquals(meta[i], decoded.meta[i], 1e-6f)
        }
    }

    @Test
    fun testImuBatchEncoding() {
        val samples = listOf(
            Protocol.ImuSample(1000L, 0f, 9.80665f, 0f, 0f, 0f, 0f),
            Protocol.ImuSample(2000L, 0f, 9.80665f, 0f, 0f, 0f, 0f),
            Protocol.ImuSample(3000L, 0f, 9.80665f, 0f, 0f, 0f, 0f)
        )

        val payload = Protocol.encodeImuBatch(samples)
        assertEquals(2 + 3 * Protocol.IMU_SAMPLE_BYTES, payload.size)

        val buf = ByteBuffer.wrap(payload).order(ByteOrder.LITTLE_ENDIAN)
        val count = buf.getShort().toInt()
        assertEquals(3, count)

        for (i in samples.indices) {
            assertEquals(samples[i].tNs, buf.getLong())
            val epsilon = 1e-6f
            assertEquals(samples[i].ax, buf.getFloat(), epsilon)
            assertEquals(samples[i].ay, buf.getFloat(), epsilon)
            assertEquals(samples[i].az, buf.getFloat(), epsilon)
            assertEquals(samples[i].gx, buf.getFloat(), epsilon)
            assertEquals(samples[i].gy, buf.getFloat(), epsilon)
            assertEquals(samples[i].gz, buf.getFloat(), epsilon)
            assertEquals(samples[i].accuracy, buf.get().toInt())
        }
    }

    // Gesture encoding is done in LinkClient, not Protocol object
// @Test
// fun testGestureEncoding() {
//     val position = floatArrayOf(0.5f, 0.5f, 0.0f)
//     val payload = Protocol.encodeGesture("pinch", 0, 0.95f, position, 0.0f)
//     assertEquals(Protocol.GESTURE_BODY_BYTES, payload.size)
// }
}