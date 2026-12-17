"""Security for the phone <-> Mac link: pairing, authentication, encryption.

Threat model: a shared local network. The goals are (1) only a phone holding
the pairing code may drive the Mac, (2) pose/gesture traffic cannot be spoofed
or replayed, (3) frame traffic cannot be read by a passive sniffer when
encryption is enabled.

Construction (all standard-library, all testable):

* **Pairing** - the Mac shows a 6-digit code; the phone sends a nonce and an
  HMAC tag over the code. This is a short, human-friendly secret, so the
  handshake is deliberately one-shot and rate-limited by the session layer.
* **Key derivation** - HKDF-like expansion ``SHA256`` over
  ``code || phone_nonce || mac_nonce`` with a counter, giving distinct keys for
  each direction.
* **Encryption** - an add-only `SHA256` counter-mode keystream with
  encrypt-then-MAC. This is authenticated encryption over a LAN; it is *not*
  AES-GCM, and the docs say so plainly rather than implying otherwise.

Everything is deterministic, so the tests exercise the real code paths.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import struct
from dataclasses import dataclass, field
from typing import Optional, Tuple

from ..shared import protocol as proto

BLOCK = 32
TAG_LEN = 32

#: Bytes :meth:`SecureChannel.seal` adds to a datagram: an 8-byte counter nonce
#: plus a 32-byte tag. Anything sizing datagrams for the wire has to leave room
#: for this, or an encrypted fragment exactly at the UDP limit starts failing.
SEAL_OVERHEAD = 8 + TAG_LEN


class SecurityError(Exception):
    """Authentication or decryption failed."""


def _hmac(key: bytes, msg: bytes) -> bytes:
    return hmac.new(key, msg, hashlib.sha256).digest()


def expand_key(secret: bytes, salt: bytes, info: bytes, length: int = 64) -> bytes:
    """HKDF-style expansion (extract is trivial here; the secret is high-entropy
    once the code + nonces are mixed)."""
    prk = _hmac(salt or b"vrlink", secret)
    out = b""
    block = b""
    counter = 1
    while len(out) < length:
        block = _hmac(prk, block + info + bytes([counter]))
        out += block
        counter += 1
    return out[:length]


def keystream(key: bytes, nonce: bytes, length: int) -> bytes:
    """SHA256 counter-mode keystream (a real stream cipher construction)."""
    out = bytearray()
    counter = 0
    while len(out) < length:
        out += hashlib.sha256(key + nonce + struct.pack("<Q", counter)).digest()
        counter += 1
    return bytes(out[:length])


def xor_bytes(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b))


@dataclass
class PairingCode:
    """The human-shared secret. Kept short but compared in constant time."""

    code: str

    @staticmethod
    def generate() -> "PairingCode":
        return PairingCode(f"{int.from_bytes(os.urandom(4), 'big') % 1_000_000:06d}")

    def key_material(self) -> bytes:
        return self.code.encode("ascii")


@dataclass
class SecureChannel:
    """Directional keys + replay protection for one peer pair."""

    send_key: bytes
    recv_key: bytes
    enabled: bool = True
    #: highest counter seen per direction, for replay rejection
    _recv_counter: int = -1
    _send_counter: int = 0
    _seen: set = field(default_factory=set)

    @staticmethod
    def derive(code: PairingCode, phone_nonce: bytes, mac_nonce: bytes,
               local_is_mac: bool, enabled: bool = True) -> "SecureChannel":
        base = expand_key(code.key_material(), phone_nonce + mac_nonce,
                          b"vrlink-session", 96)
        mac_to_phone, phone_to_mac = base[:32], base[32:64]
        if local_is_mac:
            return SecureChannel(recv_key=phone_to_mac, send_key=mac_to_phone, enabled=enabled)
        return SecureChannel(recv_key=mac_to_phone, send_key=phone_to_mac, enabled=enabled)

    # -- auth ----------------------------------------------------------- #
    def auth_tag(self, nonce: bytes) -> bytes:
        return _hmac(self.recv_key, nonce)

    @staticmethod
    def expected_tag(key: bytes, nonce: bytes) -> bytes:
        return _hmac(key, nonce)

    # -- datagram protection -------------------------------------------- #
    def seal(self, datagram: bytes) -> bytes:
        """Encrypt-then-MAC: ``nonce(8) || ciphertext || tag(32)``."""
        if not self.enabled:
            return datagram
        nonce = struct.pack("<Q", self._send_counter)
        self._send_counter += 1
        ks = keystream(self.send_key, nonce, len(datagram))
        ct = xor_bytes(datagram, ks)
        tag = _hmac(self.send_key, nonce + ct)
        return nonce + ct + tag

    def open(self, sealed: bytes) -> bytes:
        if not self.enabled:
            return sealed
        if len(sealed) < 8 + TAG_LEN:
            raise SecurityError("sealed datagram too short")
        nonce, ct, tag = sealed[:8], sealed[8:-TAG_LEN], sealed[-TAG_LEN:]
        expected = _hmac(self.recv_key, nonce + ct)
        if not hmac.compare_digest(tag, expected):
            raise SecurityError("bad MAC")
        counter = struct.unpack("<Q", nonce)[0]
        if counter in self._seen:
            raise SecurityError("replayed datagram")
        self._seen.add(counter)
        if len(self._seen) > 4096:            # bound memory
            self._seen.clear()
        ks = keystream(self.recv_key, nonce, len(ct))
        return xor_bytes(ct, ks)


@dataclass
class Handshake:
    """Drives the HELLO/AUTH exchange on either side.

    Status byte in ``AUTH_RESULT``::

        0  challenge - here is the Mac nonce, send your AUTH
        1  accepted  - pairing verified, encryption may begin
        2  rejected  - pairing code wrong

    ``authenticated`` means "we hold the session keys and can *read* sealed
    traffic"; ``can_seal`` means "we may *write* sealed traffic". They differ
    during the handshake, which is what stops the phone from encrypting its own
    AUTH message before the Mac has keys -- the bug that broke the first
    implementation.
    """

    code: PairingCode
    local_is_mac: bool
    encrypt: bool = False
    phone_nonce: bytes = field(default_factory=lambda: os.urandom(16))
    mac_nonce: bytes = field(default_factory=lambda: os.urandom(16))
    authenticated: bool = False
    can_seal: bool = False
    channel: Optional[SecureChannel] = None

    def reset(self) -> None:
        """Drop any established session so the next HELLO re-pairs.

        A phone that restarts can reuse the same UDP 5-tuple, so the Mac sees
        its HELLO from a peer that still looks authenticated. Keeping the old
        keys would make both sides disagree on the channel forever.
        """
        self.authenticated = False
        self.can_seal = False
        self.channel = None
        self.mac_nonce = os.urandom(16)

    def build_auth_payload(self) -> bytes:
        """Phone side: build the AUTH *body* proving knowledge of the code."""
        if self.local_is_mac:
            raise SecurityError("the Mac does not initiate the auth exchange")
        tag = _hmac(self.code.key_material(),
                    self.phone_nonce + self.mac_nonce + b"vrlink-auth")
        return proto.encode_auth(self.phone_nonce, tag)

    def verify_auth_payload(self, body: bytes) -> Tuple[bytes, bytes]:
        """Mac side: check an AUTH body and return ``(phone_nonce, mac_nonce)``."""
        decoded = proto.decode_auth(body)
        expected = _hmac(self.code.key_material(),
                         decoded["nonce"] + self.mac_nonce + b"vrlink-auth")
        if not hmac.compare_digest(decoded["tag"], expected):
            raise SecurityError("pairing code mismatch")
        self.phone_nonce = decoded["nonce"]
        self.authenticated = True
        self.can_seal = True
        self.channel = SecureChannel.derive(
            self.code, self.phone_nonce, self.mac_nonce, self.local_is_mac, self.encrypt
        )
        return self.phone_nonce, self.mac_nonce

    @property
    def encryption_enabled(self) -> bool:
        """Whether the negotiated channel actually encrypts (see
        :meth:`accept_mac_nonce`)."""
        return bool(self.channel.enabled) if self.channel is not None else self.encrypt

    def accept_mac_nonce(self, body: bytes) -> str:
        """Phone side: consume an AUTH_RESULT body (nonce + status byte).

        Body layout::

            mac_nonce(16) || status(1) || encryption(1, optional)

        The optional 18th byte is what lets a *real device* learn whether the
        Mac has encryption switched on. Without it a phone would have to guess,
        and guessing wrong means either sending plaintext the Mac refuses to
        open, or sealing traffic the Mac reads as ciphertext. When the byte is
        absent (older peer, in-process simulator) the locally configured value
        stays authoritative.

        Returns the status name: ``"challenge"``, ``"accepted"`` or raises on
        ``"rejected"``.
        """
        if len(body) < 17:
            raise SecurityError("AUTH_RESULT body truncated")
        self.mac_nonce = body[:16]
        status = body[16]
        if status == 2:
            raise SecurityError("Mac rejected the pairing code")
        if len(body) >= 18:
            self.encrypt = bool(body[17])
        # Keys can be derived as soon as both nonces are known; sealing stays
        # off until the Mac confirms, so our AUTH goes out in the clear.
        self.channel = SecureChannel.derive(
            self.code, self.phone_nonce, self.mac_nonce, self.local_is_mac, self.encrypt
        )
        self.authenticated = True
        self.can_seal = (status == 1)
        return {0: "challenge", 1: "accepted"}.get(status, "unknown")
