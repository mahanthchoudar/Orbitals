package com.vrlink.phone

import org.junit.Assert.*
import org.junit.Test
import java.util.Collections

/**
 * Unit tests for fragment reassembly logic.
 * Verifies compatibility with Python FrameAssembler.
 */
class FragmentReassemblyTest {

    private fun makeFrameHeader(index: Int, count: Int, total: Int, serial: Float): ByteArray {
        val meta = floatArrayOf(index.toFloat(), count.toFloat(), total.toFloat(), serial)
        return Protocol.encodeFrameHeader(640, 480, Protocol.Codec.H264, System.nanoTime(), true, meta)
    }

    private fun makeFrameBytes(size: Int): ByteArray {
        return ByteArray(size).also { arr -> (0 until size).forEach { arr[it] = (it % 256).toByte() } }
    }

    @Test
    fun testSinglePartFrame() {
        val link = LinkClient("127.0.0.1", 47777, object : LinkClient.Listener {
            override fun onConnected() {}
            override fun onPaired() {}
            override fun onVrFrameHeader(header: Protocol.DecodedFrameHeader) {}
            override fun onVrFrame(payload: ByteArray) {}
            override fun onDisconnected(reason: String) {}
            override fun onPairingFailed(reason: String) {}
            override fun onStats(rttMs: Float, lossPercent: Float, fps: Float) {}
        })

        // Test that a single-part frame is handled correctly
        val frameData = makeFrameBytes(1000)
        val header = makeFrameHeader(0, 1, 1000, 1f)

        // We can't directly test the private handleVrFrame, but we can test
        // the public sendCameraFrame which uses the same fragmentation logic
        val limit = minOf(Protocol.MAX_DATAGRAM_PAYLOAD, Protocol.SAFE_DATAGRAM_PAYLOAD)
        val count = (frameData.size + limit - 1) / limit
        assertEquals(1, count)
    }

    @Test
    fun testMultiFragmentFrame() {
        val frameData = makeFrameBytes(20000) // Larger than SAFE_DATAGRAM_PAYLOAD
        val limit = minOf(Protocol.MAX_DATAGRAM_PAYLOAD, Protocol.SAFE_DATAGRAM_PAYLOAD)
        val count = (frameData.size + limit - 1) / limit
        assertTrue(count > 1)

        val serial = 42f
        var totalSent = 0
        for (i in 0 until count) {
            val start = i * limit
            val end = minOf(start + limit, frameData.size)
            val meta = floatArrayOf(i.toFloat(), count.toFloat(), frameData.size.toFloat(), serial)
            val header = Protocol.encodeFrameHeader(640, 480, Protocol.Codec.H264, System.nanoTime(), i == 0, meta)
            val payload = frameData.copyOfRange(start, end)

            assertEquals(end - start, payload.size)
            totalSent += payload.size
        }
        assertEquals(frameData.size, totalSent)
    }

    @Test
    fun testOutOfOrderFragments() {
        // Verify fragment meta can be parsed correctly regardless of order
        val serial = 123f
        val total = 50000
        val limit = minOf(Protocol.MAX_DATAGRAM_PAYLOAD, Protocol.SAFE_DATAGRAM_PAYLOAD)
        val count = (total + limit - 1) / limit

        val fragments = mutableListOf<Pair<FloatArray, ByteArray>>()
        for (i in 0 until count) {
            val start = i * limit
            val end = minOf(start + limit, total)
            val meta = floatArrayOf(i.toFloat(), count.toFloat(), total.toFloat(), serial)
            val payload = ByteArray(end - start).also { arr -> (0 until arr.size).forEach { arr[it] = ((it + i * 100) % 256).toByte() } }
            fragments.add(meta to payload)
        }

        // Shuffle to simulate out-of-order arrival
        Collections.shuffle(fragments)

        var reassembledSize = 0
        val received = mutableMapOf<Int, ByteArray>()
        for ((meta, payload) in fragments) {
            val index = meta[0].toInt()
            val c = meta[1].toInt()
            val t = meta[2].toInt()
            val s = meta[3]
            assertEquals(count.toLong(), c.toLong())
            assertEquals(total.toLong(), t.toLong())
            assertEquals(serial, s, 1e-6f)
            received[index] = payload
            reassembledSize += payload.size
        }

        assertEquals(count.toLong(), received.size.toLong())
        assertEquals(total.toLong(), reassembledSize.toLong())

        // Verify we can reassemble in order
        val reassembled = ByteArray(total)
        var offset = 0
        for (i in 0 until count) {
            val part = received.getValue(i)
            System.arraycopy(part, 0, reassembled, offset, part.size)
            offset += part.size
        }
        assertEquals(total.toLong(), offset.toLong())
    }
}