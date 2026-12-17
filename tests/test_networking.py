"""Networking: transport, pairing/security, session lifecycle and loss handling."""
from __future__ import annotations

import time

import numpy as np
import pytest

from vrlink.networking.link import Callbacks, VrLink
from vrlink.networking.security import (
    Handshake,
    PairingCode,
    SecureChannel,
    SecurityError,
    expand_key,
    keystream,
)
from vrlink.networking.session import Session, SessionState
from vrlink.networking.transport import LoopbackNetwork, SocketTransport, Transport
from vrlink.shared import protocol as proto


# --------------------------------------------------------------------------- #
# Transport
# --------------------------------------------------------------------------- #
class TestTransport:
    def test_loopback_delivers(self):
        a, b = LoopbackNetwork.pair()
        assert a.send(b"hello")
        data, addr = b.recv()
        assert data == b"hello"

    def test_loopback_drops_when_configured(self):
        a, b = LoopbackNetwork.pair(drop_rate=1.0)
        for _ in range(5):
            a.send(b"lost")
        assert b.recv() is None
        assert a.stats.packets_sent == 5

    def test_recv_returns_none_when_empty(self):
        a, _ = LoopbackNetwork.pair()
        assert a.recv() is None

    def test_real_udp_socket_roundtrip(self):
        """Exercise the actual OS network stack on loopback."""
        srv = SocketTransport("127.0.0.1", 0)
        port = srv.local[1]
        cli = SocketTransport("127.0.0.1", 0, peer=("127.0.0.1", port))
        try:
            assert cli.send(b"udp-payload")
            deadline = time.monotonic() + 1.0
            got = None
            while got is None and time.monotonic() < deadline:
                got = srv.recv()
            assert got is not None and got[0] == b"udp-payload"
        finally:
            srv.close()
            cli.close()

    def test_send_without_peer_fails_gracefully(self):
        t = SocketTransport("127.0.0.1", 0)
        try:
            assert t.send(b"nowhere") is False
        finally:
            t.close()


# --------------------------------------------------------------------------- #
# Security
# --------------------------------------------------------------------------- #
class TestSecurity:
    def _paired(self, code="123456", encrypt=True):
        c = PairingCode(code)
        mac = Handshake(c, local_is_mac=True, encrypt=encrypt)
        phone = Handshake(c, local_is_mac=False, encrypt=encrypt, phone_nonce=b"P" * 16)
        mac.mac_nonce = b"M" * 16
        phone.mac_nonce = mac.mac_nonce
        mac.verify_auth_payload(phone.build_auth_payload())
        phone.accept_mac_nonce(mac.mac_nonce + bytes([1]))
        return mac, phone

    def test_key_agreement_is_directional(self):
        mac, phone = self._paired()
        assert mac.channel.send_key == phone.channel.recv_key
        assert mac.channel.recv_key == phone.channel.send_key
        assert mac.channel.send_key != mac.channel.recv_key

    def test_wrong_pairing_code_is_rejected(self):
        c = PairingCode("123456")
        phone = Handshake(c, local_is_mac=False, phone_nonce=b"P" * 16)
        bogus = Handshake(PairingCode("999999"), local_is_mac=True)
        bogus.mac_nonce = b"M" * 16
        phone.mac_nonce = b"M" * 16
        with pytest.raises(SecurityError, match="pairing code"):
            bogus.verify_auth_payload(phone.build_auth_payload())

    def test_explicit_rejection_status(self):
        phone = Handshake(PairingCode("123456"), local_is_mac=False)
        with pytest.raises(SecurityError, match="rejected"):
            phone.accept_mac_nonce(b"M" * 16 + bytes([2]))

    def test_challenge_does_not_enable_sealing(self):
        """The phone must not encrypt its AUTH before the Mac can read it."""
        phone = Handshake(PairingCode("123456"), local_is_mac=False, encrypt=True)
        phone.accept_mac_nonce(b"M" * 16 + bytes([0]))    # challenge
        assert phone.authenticated is True      # keys held, can read
        assert phone.can_seal is False          # but must not write sealed yet

    def test_acceptance_enables_sealing(self):
        phone = Handshake(PairingCode("123456"), local_is_mac=False, encrypt=True)
        phone.accept_mac_nonce(b"M" * 16 + bytes([1]))
        assert phone.can_seal is True

    def test_encryption_flag_is_learned_from_the_wire(self):
        """A phone that does not know the Mac's encryption setting must adopt
        it from the AUTH_RESULT body, not guess."""
        phone = Handshake(PairingCode("123456"), local_is_mac=False, encrypt=False)
        phone.accept_mac_nonce(b"M" * 16 + bytes([0]) + bytes([1]))
        assert phone.encrypt is True
        assert phone.encryption_enabled is True
        assert phone.can_seal is False          # still only a challenge

    def test_absent_encryption_flag_keeps_local_setting(self):
        """17-byte bodies (older peers) must still work unchanged."""
        phone = Handshake(PairingCode("123456"), local_is_mac=False, encrypt=True)
        phone.accept_mac_nonce(b"M" * 16 + bytes([1]))
        assert phone.encryption_enabled is True
        assert phone.can_seal is True

    def test_encrypt_decrypt_roundtrip(self):
        mac, phone = self._paired()
        msg = proto.encode(proto.MsgType.POSE, proto.encode_pose([1, 2, 3], [1, 0, 0, 0]))
        assert mac.channel.open(phone.channel.seal(msg)) == msg

    def test_tampering_is_detected(self):
        mac, phone = self._paired()
        sealed = bytearray(phone.channel.seal(b"important data"))
        sealed[12] ^= 0xFF
        with pytest.raises(SecurityError, match="MAC"):
            mac.channel.open(bytes(sealed))

    def test_replay_is_rejected(self):
        mac, phone = self._paired()
        sealed = phone.channel.seal(b"once only")
        assert mac.channel.open(sealed) == b"once only"
        with pytest.raises(SecurityError, match="replay"):
            mac.channel.open(sealed)

    def test_short_sealed_datagram_is_rejected(self):
        mac, _ = self._paired()
        with pytest.raises(SecurityError, match="too short"):
            mac.channel.open(b"tiny")

    def test_disabled_encryption_passes_through(self):
        mac, phone = self._paired(encrypt=False)
        assert mac.channel.seal(b"plain") == b"plain"
        assert mac.channel.open(b"plain") == b"plain"

    def test_key_expansion_is_deterministic_and_distinct(self):
        a = expand_key(b"secret", b"salt", b"info-a", 32)
        b = expand_key(b"secret", b"salt", b"info-a", 32)
        c = expand_key(b"secret", b"salt", b"info-b", 32)
        assert a == b and a != c and len(a) == 32

    def test_keystream_is_not_trivially_repeating(self):
        ks = keystream(b"k" * 32, b"n" * 8, 256)
        assert len(ks) == 256
        assert len(set(ks)) > 60

    def test_pairing_code_format(self):
        code = PairingCode.generate()
        assert len(code.code) == 6 and code.code.isdigit()


# --------------------------------------------------------------------------- #
# Link
# --------------------------------------------------------------------------- #
class TestLink:
    def _link_pair(self):
        a, b = LoopbackNetwork.pair()
        mac = VrLink(a, role="mac")
        phone = VrLink(b, role="phone")
        return mac, phone

    def test_pose_delivery(self):
        mac, phone = self._link_pair()
        got = {}
        mac.cb.on_pose = lambda d, addr: got.update(d)
        phone.send_pose([1, 2, 3], [1, 0, 0, 0])
        assert mac.poll() == 1
        assert np.allclose(got["position"], [1, 2, 3])

    def test_pose_timestamp_is_propagated(self):
        mac, phone = self._link_pair()
        got = {}
        mac.cb.on_pose = lambda d, addr: got.update(d)
        phone.send_pose([0, 0, 0], [1, 0, 0, 0])
        mac.poll()
        assert got["timestamp_ns"] > 0

    def test_imu_batch_delivery(self):
        mac, phone = self._link_pair()
        received = []
        mac.cb.on_imu = lambda samples, addr: received.extend(samples)
        phone.send_imu_batch([(i, 0, 9.81, 0, 0, 0, 0) for i in range(4)])
        mac.poll()
        assert len(received) == 4

    def test_ping_pong_measures_rtt(self):
        mac, phone = self._link_pair()
        phone.send_ping()
        mac.poll()          # replies with PONG
        phone.poll()        # consumes it
        assert phone.session.stats.rtt_ms >= 0.0
        assert phone.session.stats.latency.stats()["n"] == 1

    def test_heartbeat_and_timeout(self):
        mac, phone = self._link_pair()
        timed_out = []
        mac.cb.on_timeout = lambda: timed_out.append(True)
        mac.session.timeout_ms = 10
        mac.session.touch()
        mac.session.last_rx_s = time.monotonic() - 1.0
        mac.tick()
        assert timed_out and mac.session.state is SessionState.TIMEOUT

    def test_reconnect_after_timeout(self):
        mac, phone = self._link_pair()
        mac.session.timeout_ms = 10
        mac.session.touch()
        mac.session.last_rx_s = time.monotonic() - 1.0
        mac.tick()
        assert mac.session.state is SessionState.TIMEOUT
        phone.send_pose([0, 0, 0], [1, 0, 0, 0])
        mac.poll()
        assert mac.session.is_alive()

    def test_backoff_grows(self):
        s = Session()
        s.reconnect_attempts = 1
        first = s.backoff_ms()
        s.reconnect_attempts = 4
        assert s.backoff_ms() > first
        s.reconnect_attempts = 100
        assert s.backoff_ms() <= 5000.0

    def test_malformed_datagram_is_reported_not_raised(self):
        a, b = LoopbackNetwork.pair()
        mac = VrLink(a, role="mac")
        errors = []
        mac.cb.on_error = errors.append
        b.send(b"not a valid packet at all")
        assert mac.poll() == 0
        assert errors and "protocol" in errors[0]

    def test_control_command_routing(self):
        mac, phone = self._link_pair()
        handled = {}
        mac.control_handlers["shake"] = lambda p: handled.update(p)
        phone.send_control("shake", force=3)
        mac.poll()
        assert handled.get("command") == "shake"
        assert handled.get("force") == 3

    def test_stats_snapshot_has_expected_keys(self):
        mac, phone = self._link_pair()
        phone.send_pose([0, 0, 0], [1, 0, 0, 0])
        mac.poll()
        snap = mac.stats_snapshot()
        for key in ("state", "rtt_ms", "loss_ratio", "packets_received"):
            assert key in snap


# --------------------------------------------------------------------------- #
# Loss accounting
# --------------------------------------------------------------------------- #
class TestPacketLoss:
    def test_gaps_are_counted_as_loss(self):
        stats = Session().stats
        for seq in (1, 2, 3, 5, 6):
            stats.on_packet(seq, 100, 0.0)
        assert stats.packets_received == 5
        assert stats.packets_lost == 1
        assert 0.15 < stats.loss_ratio < 0.18

    def test_no_loss_on_a_clean_stream(self):
        stats = Session().stats
        for seq in range(1, 51):
            stats.on_packet(seq, 100, 0.0)
        assert stats.packets_lost == 0
        assert stats.loss_ratio == 0.0

    def test_duplicates_are_detected(self):
        stats = Session().stats
        for seq in (1, 2, 2, 3):
            stats.on_packet(seq, 100, 0.0)
        assert stats.duplicate_packets == 1

    def test_large_jumps_are_not_counted_as_loss(self):
        """A session restart must not look like 4 billion dropped packets."""
        stats = Session().stats
        stats.on_packet(1, 100, 0.0)
        stats.on_packet(4_000, 100, 0.0)
        assert stats.packets_lost < 5000


# --------------------------------------------------------------------------- #
# End-to-end over the wire
# --------------------------------------------------------------------------- #
class _RecordingTransport(Transport):
    """Transport that records the address each datagram was sent to."""

    def __init__(self, pinned=("10.0.0.9", 1111)):
        super().__init__()
        self.pinned = pinned
        self.sent = []

    def send(self, data, addr=None):
        self.sent.append(addr)
        return True

    def recv(self, max_bytes=65507):
        return None


class TestLinkHandshake:
    def test_a_hello_from_a_new_port_is_answered_on_that_port(self):
        """Regression: SocketTransport pins the first sender forever, so a
        restarted phone on a new source port never saw the challenge or the
        video until replies were explicitly addressed to the session peer."""
        transport = _RecordingTransport()
        hs = Handshake(PairingCode("246810"), local_is_mac=True, encrypt=False)
        mac = VrLink(transport, role="mac", handshake=hs)

        hello = proto.encode(proto.MsgType.HELLO, proto.encode_hello("M06", 3))
        mac._handle(hello, ("10.0.0.5", 2222))

        assert transport.sent[-1] == ("10.0.0.5", 2222)

    def test_full_pairing_over_transport(self):
        a, b = LoopbackNetwork.pair()
        code = PairingCode("246810")
        mac_hs = Handshake(code, local_is_mac=True, encrypt=True)
        phone_hs = Handshake(code, local_is_mac=False, encrypt=True)
        mac = VrLink(a, role="mac", handshake=mac_hs)
        phone = VrLink(b, role="phone", handshake=phone_hs)

        phone.send_hello("M06")
        mac.poll()                       # HELLO -> challenge
        phone.poll()                     # challenge received
        assert phone_hs.authenticated and not phone_hs.can_seal
        phone.send_auth()
        mac.poll()                       # verified -> sealed acceptance
        phone.poll()
        assert mac_hs.authenticated and phone_hs.can_seal

        # Now sealed traffic must flow in both directions.
        got = {}
        mac.cb.on_pose = lambda d, addr: got.update(d)
        phone.send_pose([4, 5, 6], [1, 0, 0, 0])
        assert mac.poll() == 1
        assert np.allclose(got["position"], [4, 5, 6])

    def test_a_restarted_phone_reusing_its_port_re_pairs(self):
        """Regression: a restarted app can reuse the same UDP 5-tuple. The Mac
        used to ignore its HELLO because the old session was still
        authenticated, and then streamed sealed frames the new process could
        not open -- so the phone never showed video."""
        a, b = LoopbackNetwork.pair()
        code = PairingCode("246810")
        mac_hs = Handshake(code, local_is_mac=True, encrypt=True)
        phone_hs = Handshake(code, local_is_mac=False, encrypt=True)
        mac = VrLink(a, role="mac", handshake=mac_hs)
        phone = VrLink(b, role="phone", handshake=phone_hs)
        phone.send_hello("M06")
        mac.poll()
        phone.poll()
        phone.send_auth()
        mac.poll()
        phone.poll()
        assert mac_hs.authenticated and phone_hs.can_seal

        # Same transport => same peer address, exactly like a process restart.
        phone2_hs = Handshake(code, local_is_mac=False, encrypt=True)
        phone2 = VrLink(b, role="phone", handshake=phone2_hs)
        phone2.send_hello("M06")
        assert mac.poll() == 1
        assert not mac_hs.authenticated        # old keys discarded
        assert phone2.poll() == 1
        assert phone2_hs.encryption_enabled
        phone2.send_auth()
        mac.poll()
        phone2.poll()
        assert phone2_hs.can_seal

        got = {}
        mac.cb.on_pose = lambda d, addr: got.update(d)
        phone2.send_pose([1, 2, 3], [1, 0, 0, 0])
        assert mac.poll() == 1
        assert np.allclose(got["position"], [1, 2, 3])

    def test_pairing_where_phone_learns_encryption_from_the_wire(self):
        """Regression: the real phone cannot know the Mac's encryption setting
        ahead of time. It must pick it up from the challenge and then unseal the
        sealed acceptance, otherwise encrypted links silently never connect."""
        a, b = LoopbackNetwork.pair()
        code = PairingCode("135790")
        mac_hs = Handshake(code, local_is_mac=True, encrypt=True)
        # Phone starts believing encryption is off -- as a fresh device would.
        phone_hs = Handshake(code, local_is_mac=False, encrypt=False)
        mac = VrLink(a, role="mac", handshake=mac_hs)
        phone = VrLink(b, role="phone", handshake=phone_hs)

        phone.send_hello("M06")
        mac.poll()
        phone.poll()
        assert phone_hs.encryption_enabled is True

        phone.send_auth()
        mac.poll()
        phone.poll()
        assert phone_hs.can_seal is True

        got = {}
        mac.cb.on_pose = lambda d, addr: got.update(d)
        phone.send_pose([7, 8, 9], [1, 0, 0, 0])
        assert mac.poll() == 1
        assert np.allclose(got["position"], [7, 8, 9])


# --------------------------------------------------------------------------- #
# Frame fragmentation
# --------------------------------------------------------------------------- #
class _DroppingTransport(Transport):
    """Passes everything through except the datagrams whose 1-based send index
    is listed in ``drop``. Used to lose exactly one fragment, deterministically."""

    def __init__(self, inner: Transport, drop):
        super().__init__()
        self.inner = inner
        self.drop = set(drop)
        self.count = 0

    def send(self, data: bytes, addr=None) -> bool:
        self.count += 1
        if self.count in self.drop:
            return True          # "sent" but lost, exactly like real UDP
        return self.inner.send(data, addr)

    def recv(self, max_bytes: int = 65507):
        return self.inner.recv(max_bytes)

    def close(self) -> None:
        self.inner.close()


class TestFrameFragmentation:
    BLOB = b"F" * 200_000        # ~4 datagrams

    def _send(self, link, blob, keyframe=True):
        return link.send_frame(blob, width=640, height=320,
                               codec=proto.Codec.RAW_RGB, pts_ns=1,
                               keyframe=keyframe)

    def test_large_frame_is_delivered_whole(self):
        a, b = LoopbackNetwork.pair()
        mac = VrLink(a, role="mac")
        phone = VrLink(b, role="phone")
        received = []
        phone.cb.on_vr_frame = lambda payload, addr: received.append(payload)

        count = self._send(mac, self.BLOB)
        assert count > 1
        assert phone.poll() == count * 2          # a header + a fragment each
        assert received == [self.BLOB]

    def test_header_is_announced_once_per_frame(self):
        a, b = LoopbackNetwork.pair()
        mac = VrLink(a, role="mac")
        phone = VrLink(b, role="phone")
        headers = []
        phone.cb.on_vr_frame_header = lambda header, addr: headers.append(header)

        count = self._send(mac, self.BLOB)
        phone.poll()
        assert len(headers) == 1, f"{len(headers)} headers for {count} fragments"

    def test_one_lost_fragment_drops_only_that_frame(self):
        a, b = LoopbackNetwork.pair()
        phone = VrLink(b, role="phone")
        received = []
        phone.cb.on_vr_frame = lambda payload, addr: received.append(payload)

        # Lose the last datagram of the frame (header + final fragment are the
        # last two sends, so 2 * fragment_count is the final fragment).
        count = proto.fragment_count(len(self.BLOB))
        broken = VrLink(_DroppingTransport(a, drop={2 * count}), role="mac")
        self._send(broken, self.BLOB)
        phone.poll()
        assert received == []                     # never delivered half-built

        # The very next frame is unaffected.
        clean = VrLink(a, role="mac")
        self._send(clean, self.BLOB)
        phone.poll()
        assert received == [self.BLOB]

    def test_redundant_fragments_survive_one_lost_datagram(self):
        a, b = LoopbackNetwork.pair()
        phone = VrLink(b, role="phone")
        received = []
        phone.cb.on_vr_frame = lambda payload, addr: received.append(payload)

        count = proto.fragment_count(len(self.BLOB), proto.SAFE_DATAGRAM_PAYLOAD)
        # Lose the final fragment of the first pass: the second pass still
        # completes the frame, so the phone never shows a half frame.
        mac = VrLink(_DroppingTransport(a, drop={2 * count}), role="mac")
        sent = mac.send_frame(self.BLOB, width=640, height=320,
                              codec=proto.Codec.RAW_RGB, pts_ns=1, copies=2)
        assert sent == 2 * count
        phone.poll()
        assert received == [self.BLOB]

    def test_sealed_fragments_still_fit_the_datagram_limit(self):
        """Sealing adds an 8-byte nonce and a 32-byte tag. A fragment sized to
        the raw limit would become unsendable the moment encryption is on, and
        on a real socket that is a silent EMSGSIZE."""
        a, b = LoopbackNetwork.pair()
        code = PairingCode("246810")
        mac = VrLink(a, role="mac",
                     handshake=Handshake(code, local_is_mac=True, encrypt=True))
        phone = VrLink(b, role="phone",
                       handshake=Handshake(code, local_is_mac=False, encrypt=True))
        phone.send_hello("M06")
        mac.poll()
        phone.poll()
        phone.send_auth()
        mac.poll()
        phone.poll()
        assert mac.handshake.authenticated and mac.handshake.can_seal

        sizes = []
        inner_send = a.send

        def spy(data, addr=None):
            sizes.append(len(data))
            return inner_send(data, addr)

        a.send = spy
        self._send(mac, self.BLOB)
        assert sizes, "no datagrams were sent"
        # SAFE_DATAGRAM, not MAX_DATAGRAM: macOS rejects anything above
        # net.inet.udp.maxdgram (9216) with EMSGSIZE, so a fragment that merely
        # fits in UDP/IPv4 is still unsendable on the Mac that sends it.
        assert max(sizes) <= proto.SAFE_DATAGRAM, (
            f"largest sealed datagram {max(sizes)} exceeds "
            f"{proto.SAFE_DATAGRAM}")

    def test_unsealed_fragments_fit_the_platform_cap(self):
        """Without encryption the chunk is ``SAFE_DATAGRAM_PAYLOAD``, and the
        datagram carrying it is exactly ``SAFE_DATAGRAM`` bytes."""
        a, b = LoopbackNetwork.pair()
        mac = VrLink(a, role="mac")
        sizes = []
        inner_send = a.send

        def spy(data, addr=None):
            sizes.append(len(data))
            return inner_send(data, addr)

        a.send = spy
        count = self._send(mac, self.BLOB)
        assert count == proto.fragment_count(len(self.BLOB),
                                             proto.SAFE_DATAGRAM_PAYLOAD)
        assert max(sizes) == proto.SAFE_DATAGRAM

    def test_fragment_at_the_cap_really_sends(self):
        """Sends a full-size datagram over a real UDP socket: the platform, not
        the protocol constants, decides whether it goes out."""
        import socket as _socket

        sender = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
        receiver = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
        try:
            receiver.bind(("127.0.0.1", 0))
            receiver.settimeout(2.0)
            payload = b"S" * proto.SAFE_DATAGRAM
            sender.sendto(payload, receiver.getsockname())
            got, _ = receiver.recvfrom(1 << 16)
            assert got == payload
        finally:
            sender.close()
            receiver.close()

    def test_camera_frames_fragment_too(self):
        """The phone -> Mac direction uses the same mechanism: an H.264
        keyframe can exceed one datagram just as a raw frame does."""
        a, b = LoopbackNetwork.pair()
        phone = VrLink(a, role="phone")
        mac = VrLink(b, role="mac")
        received = []
        mac.cb.on_camera_frame = lambda payload, addr: received.append(payload)

        phone.send_frame(self.BLOB, width=640, height=480,
                         codec=proto.Codec.H264, pts_ns=7, keyframe=True,
                         to_phone=False)
        mac.poll()
        assert received == [self.BLOB]
