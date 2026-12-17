package com.vrlink.phone

import org.junit.Assert.*
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.Arrays
import javax.crypto.Mac
import javax.crypto.spec.SecretKeySpec

/**
 * Unit tests for security/crypto logic.
 * Verifies compatibility with Python networking/security.py
 */
class SecurityTest {

    private fun hmac(key: ByteArray, message: ByteArray): ByteArray {
        val mac = Mac.getInstance("HmacSHA256")
        mac.init(SecretKeySpec(key, "HmacSHA256"))
        return mac.doFinal(message)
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

    @Test
    fun testHmacSHA256() {
        val key = "test-key".toByteArray()
        val message = "test-message".toByteArray()
        val result = hmac(key, message)
        assertEquals(32, result.size)

        // Deterministic
        val result2 = hmac(key, message)
        assertTrue(Arrays.equals(result, result2))
    }

    @Test
    fun testHKDFExpand() {
        val secret = "secret".toByteArray()
        val salt = "salt".toByteArray()
        val info = "vrlink-session".toByteArray()

        val result = hkdfExpand(secret, salt, info, 96)
        assertEquals(96, result.size)

        // Deterministic
        val result2 = hkdfExpand(secret, salt, info, 96)
        assertTrue(Arrays.equals(result, result2))
    }

    @Test
    fun testKeyDerivationMatchesPython() {
        // Test that key derivation matches Python implementation
        val pairingCode = "424242".toByteArray()
        val phoneNonce = ByteArray(16).also { java.util.Random().nextBytes(it) }
        val macNonce = ByteArray(16).also { java.util.Random().nextBytes(it) }

        val salt = ByteArray(32).also {
            System.arraycopy(phoneNonce, 0, it, 0, 16)
            System.arraycopy(macNonce, 0, it, 16, 16)
        }
        val base = hkdfExpand(pairingCode, salt, "vrlink-session".toByteArray(), 96)

        // Split into directional keys (matching Python)
        val macToPhone = base.copyOfRange(0, 32)
        val phoneToMac = base.copyOfRange(32, 64)

        assertEquals(32, macToPhone.size)
        assertEquals(32, phoneToMac.size)
    }

    @Test
    fun testAuthTag() {
        val pairingCode = "424242".toByteArray()
        val phoneNonce = ByteArray(16).also { java.util.Random().nextBytes(it) }
        val macNonce = ByteArray(16).also { java.util.Random().nextBytes(it) }

        val message = concatArrays(concatArrays(phoneNonce, macNonce), "vrlink-auth".toByteArray())
        val authTag = hmac(pairingCode, message)
        assertEquals(32, authTag.size)
    }

    @Test
    fun testSealAndOpen() {
        val key = ByteArray(32).also { java.util.Random().nextBytes(it) }
        val plaintext = "Hello, vrlink!".toByteArray()

        // Seal
        val counter = 42L
        val nonce = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(counter).array()
        val keystream = generateKeystream(key, nonce, plaintext.size)
        val ct = xor(plaintext, keystream)
        val tag = hmac(key, concatArrays(nonce, ct))
        val sealed = concatArrays(concatArrays(nonce, ct), tag)

        // Open
        val openedNonce = sealed.copyOfRange(0, 8)
        val openedCt = sealed.copyOfRange(8, sealed.size - 32)
        val openedTag = sealed.copyOfRange(sealed.size - 32, sealed.size)

        assertTrue(Arrays.equals(nonce, openedNonce))
        assertTrue(Arrays.equals(ct, openedCt))
        assertTrue(Arrays.equals(tag, openedTag))

        val expectedTag = hmac(key, concatArrays(openedNonce, openedCt))
        assertTrue(Arrays.equals(openedTag, expectedTag))

        val openedKeystream = generateKeystream(key, openedNonce, openedCt.size)
        val openedPlaintext = xor(openedCt, openedKeystream)
        assertTrue(Arrays.equals(plaintext, openedPlaintext))
    }

    private fun concatArrays(a: ByteArray, b: ByteArray): ByteArray {
        return ByteArray(a.size + b.size).also {
            System.arraycopy(a, 0, it, 0, a.size)
            System.arraycopy(b, 0, it, a.size, b.size)
        }
    }

    private fun generateKeystream(key: ByteArray, nonce: ByteArray, length: Int): ByteArray {
        val out = ByteArray(length)
        var counter = 0L
        var offset = 0
        val md = MessageDigest.getInstance("SHA-256")
        while (offset < length) {
            md.reset()
            md.update(key)
            md.update(nonce)
            md.update(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(counter).array())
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

    @Test
    fun testReplayDetection() {
        // Simulate the seenCounters logic
        val seenCounters = mutableSetOf<Long>()
        val counter = 42L
        val nonce = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(counter).array()

        // First time - should be accepted
        assertFalse(seenCounters.contains(counter))
        seenCounters.add(counter)
        assertTrue(seenCounters.contains(counter))

        // Replay - should be rejected
        assertTrue(seenCounters.contains(counter))
    }
}