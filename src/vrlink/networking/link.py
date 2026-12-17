"""The link engine: turns datagrams into typed, authenticated events.

``VrLink`` is transport-agnostic and contains no application logic. It knows
how to parse a packet, who to route it to, and how to send the reply -- nothing
about rendering, scenes or gestures. That separation is what lets the same
engine serve VR today and AR/VFX later.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import numpy as np

from ..shared import protocol as proto
from ..shared.logging_setup import get_logger
from . import security
from .security import Handshake, SecurityError
from .session import Session, SessionState
from .transport import Transport

log = get_logger("net.link")


@dataclass
class Callbacks:
    on_pose: Optional[Callable[[Dict, tuple], None]] = None
    on_imu: Optional[Callable[[list, tuple], None]] = None
    on_camera_header: Optional[Callable[[Dict, tuple], None]] = None
    on_camera_frame: Optional[Callable[[bytes, tuple], None]] = None
    on_gesture: Optional[Callable[[Dict, tuple], None]] = None
    on_hand_landmarks: Optional[Callable[[bytes, tuple], None]] = None
    on_control: Optional[Callable[[Dict, tuple], None]] = None
    on_vr_frame: Optional[Callable[[bytes, tuple], None]] = None
    on_vr_frame_header: Optional[Callable[[Dict, tuple], None]] = None
    on_stats: Optional[Callable[[Dict, tuple], None]] = None
    on_connected: Optional[Callable[[tuple], None]] = None
    on_timeout: Optional[Callable[[], None]] = None
    on_error: Optional[Callable[[str], None]] = None


class VrLink:
    """Datagram protocol engine for one peer, over any :class:`Transport`."""

    def __init__(self, transport: Transport, role: str = "mac",
                 handshake: Optional[Handshake] = None,
                 session: Optional[Session] = None,
                 callbacks: Optional[Callbacks] = None,
                 encrypt: bool = False):
        if role not in ("mac", "phone"):
            raise ValueError("role must be 'mac' or 'phone'")
        self.transport = transport
        self.role = role
        self.handshake = handshake
        self.session = session or Session()
        self.cb = callbacks or Callbacks()
        self.encrypt = encrypt
        self.seq = 0
        self._frame_serial = 0
        self._pending_pings: Dict[int, float] = {}
        self._was_alive = False
        self.control_handlers: Dict[str, Callable[[Dict], None]] = {}
        # One assembler and one "header seen so far" per frame stream, so a
        # consumer's callback keeps receiving complete payloads regardless of
        # how many datagrams carried them.
        self._assemblers = {
            proto.MsgType.VR_FRAME: proto.FrameAssembler(),
            proto.MsgType.CAMERA_FRAME: proto.FrameAssembler(),
        }
        self._frame_headers: Dict[object, Optional[Dict]] = {
            proto.MsgType.VR_FRAME: None,
            proto.MsgType.CAMERA_FRAME: None,
        }
        #: Phone monotonic clock -> Mac wall clock offset (ns), learned from the
        #: smallest observed ``arrival - capture``. Phones stamp packets with
        #: ``System.nanoTime()`` (counts from boot), so comparing that directly
        #: with the Mac's ``time.time_ns()`` makes every pose look decades old
        #: and the pipeline drops 100% of frames as "stale".
        self._clock_offset_ns: Optional[int] = None
        self._last_capture_ns = 0

    # -- sending -------------------------------------------------------- #
    def _next_seq(self) -> int:
        self.seq = (self.seq + 1) & 0xFFFFFFFF
        return self.seq

    def send_raw(self, datagram: bytes, *, seal: bool = True) -> bool:
        # Seal only once the peer can actually read it (see Handshake.can_seal).
        if seal and self.handshake and self.handshake.can_seal and self.handshake.channel:
            datagram = self.handshake.channel.seal(datagram)
        # Address the current session peer, not whatever port the transport
        # first saw: a restarted phone comes back on a new source port, and a
        # pinned peer would send every challenge and frame to the dead one.
        ok = self.transport.send(datagram, self.session.peer)
        self.session.last_tx_s = time.monotonic()
        return ok

    def send(self, msg_type: proto.MsgType, payload: bytes = b"", flags: int = 0,
             *, seal: bool = True) -> bool:
        data = proto.encode(msg_type, payload, sequence=self._next_seq(),
                            timestamp_ns=time.time_ns(), session_id=self.session.session_id,
                            flags=flags)
        return self.send_raw(data, seal=seal)

    def _auth_result_body(self, status: int) -> bytes:
        """``mac_nonce || status || encryption``. The trailing byte tells the
        phone which direction's traffic is encrypted so a real device never has
        to guess (see :meth:`Handshake.accept_mac_nonce`).

        The authoritative flag lives on the handshake (that is what derived the
        channel); the link's own ``encrypt`` is only a convenience copy.
        """
        assert self.handshake is not None
        encrypting = bool(self.handshake.encrypt)
        return (self.handshake.mac_nonce + bytes([status])
                + bytes([1 if encrypting else 0]))

    def send_hello(self, device_name: str = "vrlink-phone", capabilities: int = 0) -> bool:
        return self.send(proto.MsgType.HELLO, proto.encode_hello(device_name, capabilities))

    def send_auth(self) -> bool:
        """Phone side: send the AUTH body built by the handshake."""
        if not self.handshake:
            return False
        return self.send(proto.MsgType.AUTH, self.handshake.build_auth_payload())

    def send_pose(self, position, quaternion_wxyz, state=None, velocity=None) -> bool:
        from ..shared.protocol import TrackingState

        return self.send(proto.MsgType.POSE, proto.encode_pose(
            position, quaternion_wxyz, state=state or TrackingState.TRACKING, velocity=velocity))

    def send_imu_batch(self, samples) -> bool:
        return self.send(proto.MsgType.IMU_BATCH, proto.encode_imu_batch(samples))

    def send_gesture(self, name: str, hand: int, confidence: float, position, extra: float = 0.0) -> bool:
        return self.send(proto.MsgType.GESTURE,
                         proto.encode_gesture(name, hand, confidence, position, extra))

    def send_frame_header(self, width: int, height: int, codec, pts_ns: int,
                          keyframe: bool, meta=None, to_phone: bool = True) -> bool:
        mt = proto.MsgType.VR_FRAME_HEADER if to_phone else proto.MsgType.CAMERA_HEADER
        return self.send(mt, proto.encode_frame_header(width, height, codec, pts_ns, keyframe, meta))

    def send_frame_bytes(self, data: bytes, keyframe: bool = False, to_phone: bool = True) -> bool:
        mt = proto.MsgType.VR_FRAME if to_phone else proto.MsgType.CAMERA_FRAME
        flags = proto.FLAG_KEYFRAME if keyframe else 0
        return self.send(mt, data, flags)

    def send_frame(self, data: bytes, *, width: int, height: int, codec,
                   pts_ns: int, keyframe: bool = False, to_phone: bool = True,
                   max_chunk: Optional[int] = None, copies: int = 1) -> int:
        """Send one frame, split across as many datagrams as it needs.

        Returns the number of datagrams used. A single-datagram sender looks
        correct until the payload exceeds one datagram, at which point
        ``sendto`` raises EMSGSIZE, the send fails and the phone shows nothing
        because a raw 1280x720 composite is ~2.7 MB. The chunk size is
        ``SAFE_DATAGRAM`` (9216), not the 65507-byte UDP/IPv4 maximum: macOS
        rejects anything larger than ``net.inet.udp.maxdgram`` (measured), so
        fragmenting at the theoretical limit is unsendable on the very machine
        that sends our frames. Fragment metadata travels in the frame header's
        reserved slots, so nothing about the layout moves.
        """
        # Leave room for the sealing overhead, or a fragment sized exactly at the
        # datagram limit becomes unsendable the moment encryption is switched on.
        overhead = 0
        if (self.handshake and self.handshake.can_seal
                and self.handshake.channel and self.handshake.channel.enabled):
            overhead = security.SEAL_OVERHEAD
        ceiling = min(proto.MAX_DATAGRAM_PAYLOAD, proto.SAFE_DATAGRAM_PAYLOAD)
        limit = int(max_chunk or (ceiling - overhead))
        count = proto.fragment_count(len(data), limit)
        # A serial per frame lets the receiver tell two same-sized frames apart
        # even if fragments arrive out of order.
        self._frame_serial = (self._frame_serial + 1) & 0xFFFFFF
        # Optional redundancy for the display stream: every fragment is sent
        # ``copies`` times. The phone already keys parts by index, so a
        # duplicate is harmless, while the chance of losing a whole frame
        # falls from p to p**copies. Loss is bursty, so the copies are sent as
        # two passes (spaced by the rest of the frame) rather than back to
        # back. Without this, ~10% datagram loss discarded most 720p frames and
        # the phone presented ~3 of the Mac's 13 fps.
        copies = max(1, min(4, int(copies)))
        for _ in range(copies):
            for index in range(count):
                chunk = data[index * limit:(index + 1) * limit]
                meta = proto.fragment_meta(index, count, len(data), self._frame_serial)
                self.send_frame_header(width, height, codec, pts_ns, keyframe, meta,
                                       to_phone=to_phone)
                self.send_frame_bytes(chunk, keyframe, to_phone=to_phone)
        return count * copies

    def send_ping(self) -> bool:
        seq = self._next_seq()
        self._pending_pings[seq] = time.monotonic()
        data = proto.encode(proto.MsgType.PING, b"", sequence=seq,
                            timestamp_ns=time.time_ns(), session_id=self.session.session_id)
        return self.send_raw(data)

    def send_heartbeat(self) -> bool:
        return self.send(proto.MsgType.HEARTBEAT)

    def send_control(self, command: str, **kwargs) -> bool:
        import json

        body = json.dumps({"command": command, **kwargs}).encode("utf-8")
        return self.send(proto.MsgType.CONTROL, body)

    def send_error(self, message: str) -> bool:
        return self.send(proto.MsgType.ERROR, message.encode("utf-8")[:256])

    # -- receiving ------------------------------------------------------ #
    def poll(self, max_packets: int = 512) -> int:
        handled = 0
        for _ in range(max_packets):
            item = self.transport.recv()
            if item is None:
                break
            data, addr = item
            try:
                self._handle(data, addr)
                handled += 1
            except SecurityError as exc:
                log.warning("rejected datagram from %s: %s", addr, exc)
                if self.cb.on_error:
                    self.cb.on_error(f"security: {exc}")
            except proto.ProtocolError as exc:
                log.debug("malformed datagram from %s: %s", addr, exc)
                if self.cb.on_error:
                    self.cb.on_error(f"protocol: {exc}")
        return handled

    def _handle(self, data: bytes, addr: tuple) -> None:
        # Unseal first once we hold the keys (authenticated, even before we are
        # allowed to seal our own traffic).
        pkt = None
        if self.handshake and self.handshake.authenticated and self.handshake.channel:
            try:
                data = self.handshake.channel.open(data)
            except SecurityError:
                # A restarted peer can reuse its old 5-tuple and announce itself
                # with a plaintext HELLO before it has keys. That single control
                # packet is how re-pairing starts; nothing else may be plaintext.
                pkt = proto.decode(data)
                if pkt.type != proto.MsgType.HELLO:
                    raise
        if pkt is None:
            pkt = proto.decode(data)
        self._learn_clock_offset(pkt.header.timestamp_ns)
        now = time.monotonic()
        is_control = pkt.type in (proto.MsgType.HELLO, proto.MsgType.AUTH,
                                  proto.MsgType.HEARTBEAT, proto.MsgType.PING,
                                  proto.MsgType.PONG, proto.MsgType.AUTH_RESULT)
        self.session.peer = addr
        self.session.touch(now)
        if not self._was_alive:
            self._was_alive = True
            if self.cb.on_connected:
                self.cb.on_connected(addr)
        if not is_control:
            self.session.stats.on_packet(pkt.header.sequence, len(data), now)
            self.session.mark_streaming(now)

        handler = {
            proto.MsgType.POSE: self._on_pose,
            proto.MsgType.IMU_BATCH: self._on_imu,
            proto.MsgType.CAMERA_HEADER: self._on_camera_header,
            proto.MsgType.CAMERA_FRAME: self._on_camera_frame,
            proto.MsgType.GESTURE: self._on_gesture,
            proto.MsgType.HAND_LANDMARKS: self._on_hand_landmarks,
            proto.MsgType.CONTROL: self._on_control,
            proto.MsgType.VR_FRAME: self._on_vr_frame,
            proto.MsgType.VR_FRAME_HEADER: self._on_vr_frame_header,
            proto.MsgType.STATS: self._on_stats,
            proto.MsgType.PING: self._on_ping,
            proto.MsgType.PONG: self._on_pong,
            proto.MsgType.HEARTBEAT: lambda p, a: None,
            proto.MsgType.AUTH: self._on_auth,
            proto.MsgType.AUTH_RESULT: self._on_auth_result,
            proto.MsgType.HELLO: self._on_hello,
            proto.MsgType.ERROR: self._on_error,
        }.get(pkt.type)
        if handler:
            handler(pkt, addr)

    # -- clock domain --------------------------------------------------- #
    def _learn_clock_offset(self, capture_ns: int) -> None:
        """Relate the peer's monotonic clock to ours from packet arrivals.

        The one-way delay is unknown but never negative, so the *smallest*
        observed ``arrival - capture`` is the best available offset estimate:
        it is the least-delayed packet seen so far. Values are in the Mac's
        wall-clock domain because that is what the frame pipeline compares
        against.
        """
        if capture_ns <= 0:
            return
        candidate = time.time_ns() - capture_ns
        offset = self._clock_offset_ns
        # A rebooted phone restarts its monotonic clock near zero; the capture
        # time jumps backwards by far more than any network delay could explain.
        rebooted = bool(self._last_capture_ns) and (
            capture_ns + 60_000_000_000 < self._last_capture_ns)
        if offset is None or rebooted or candidate < offset:
            self._clock_offset_ns = candidate
        self._last_capture_ns = capture_ns

    def _to_local_ns(self, capture_ns: int) -> int:
        """Translate a peer capture timestamp into the local wall clock."""
        if capture_ns <= 0 or self._clock_offset_ns is None:
            return capture_ns
        return capture_ns + self._clock_offset_ns

    # -- individual handlers ------------------------------------------- #
    def _on_pose(self, pkt, addr):
        payload = proto.decode_pose(pkt.payload)
        # Propagate the sender's capture timestamp so end-to-end latency can be
        # measured (and so pose prediction knows the real frame age). The
        # timestamp is translated into our clock domain first: the wire value is
        # the phone's boot-relative monotonic clock.
        payload["timestamp_ns"] = self._to_local_ns(pkt.header.timestamp_ns)
        if self.cb.on_pose:
            self.cb.on_pose(payload, addr)

    def _on_imu(self, pkt, addr):
        samples = proto.decode_imu_batch(pkt.payload)
        # Same clock-domain translation as poses. A constant shift preserves
        # the sample intervals the integrator uses for dt.
        for sample in samples:
            sample["t_ns"] = self._to_local_ns(int(sample["t_ns"]))
        if self.cb.on_imu:
            self.cb.on_imu(samples, addr)

    def _on_camera_header(self, pkt, addr):
        header = proto.decode_frame_header(pkt.payload)
        self._frame_headers[proto.MsgType.CAMERA_FRAME] = header
        if self.cb.on_camera_header:
            self.cb.on_camera_header(header, addr)

    def _on_camera_frame(self, pkt, addr):
        if not self.cb.on_camera_frame:
            return
        full = self._assemblers[proto.MsgType.CAMERA_FRAME].add(
            self._frame_headers[proto.MsgType.CAMERA_FRAME], pkt.payload)
        if full is not None:
            self.cb.on_camera_frame(full, addr)

    def _on_gesture(self, pkt, addr):
        if self.cb.on_gesture:
            self.cb.on_gesture(proto.decode_gesture(pkt.payload), addr)

    def _on_hand_landmarks(self, pkt, addr):
        if self.cb.on_hand_landmarks:
            self.cb.on_hand_landmarks(pkt.payload, addr)

    def _on_control(self, pkt, addr):
        import json

        try:
            payload = json.loads(pkt.payload.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            payload = {"command": "invalid"}
        handler = self.control_handlers.get(payload.get("command", ""))
        if handler:
            handler(payload)
        elif self.cb.on_control:
            self.cb.on_control(payload, addr)

    def _on_vr_frame(self, pkt, addr):
        if not self.cb.on_vr_frame:
            return
        full = self._assemblers[proto.MsgType.VR_FRAME].add(
            self._frame_headers[proto.MsgType.VR_FRAME], pkt.payload)
        if full is not None:
            self.cb.on_vr_frame(full, addr)

    def _on_vr_frame_header(self, pkt, addr):
        header = proto.decode_frame_header(pkt.payload)
        self._frame_headers[proto.MsgType.VR_FRAME] = header
        if not self.cb.on_vr_frame_header:
            return
        # A fragmented frame repeats its header before every datagram. Consumers
        # only care about the frame, so announce it once, on the first fragment.
        index, count, _total, _serial = proto.parse_fragment_meta(header.get("meta"))
        if index == 0 or count <= 1:
            self.cb.on_vr_frame_header(header, addr)

    def _on_stats(self, pkt, addr):
        if self.cb.on_stats:
            self.cb.on_stats({"raw": pkt.payload}, addr)

    def _on_ping(self, pkt, addr):
        # Reply immediately, mirroring the sender's sequence for RTT pairing.
        data = proto.encode(proto.MsgType.PONG, b"", sequence=pkt.header.sequence,
                            timestamp_ns=pkt.header.timestamp_ns, session_id=self.session.session_id)
        self.send_raw(data)

    def _on_pong(self, pkt, addr):
        sent = self._pending_pings.pop(pkt.header.sequence, None)
        if sent is not None:
            self.session.stats.on_rtt((time.monotonic() - sent) * 1000.0)

    def _on_hello(self, pkt, addr):
        info = proto.decode_hello(pkt.payload)
        log.info("HELLO from %s: %s (caps=%d)", addr, info["device_name"], info["capabilities"])
        if self.role == "mac" and self.handshake:
            # HELLO always starts a handshake. A restarted phone can reuse its
            # previous UDP port, and ignoring its HELLO because the *old*
            # session was still authenticated left it unable to pair while the
            # Mac streamed sealed frames it could not open.
            if self.handshake.authenticated or self.handshake.can_seal:
                self.handshake.reset()
                log.info("peer restarted; re-pairing from %s", addr)
            # status 0 = challenge: "here is my nonce, now send your AUTH".
            self.send(proto.MsgType.AUTH_RESULT, self._auth_result_body(0))
            log.info("requested pairing code from the phone")

    def _on_auth(self, pkt, addr):
        if self.role != "mac" or not self.handshake:
            return
        try:
            self.handshake.verify_auth_payload(pkt.payload)
        except SecurityError as exc:
            log.warning("auth failed from %s: %s", addr, exc)
            self.send(proto.MsgType.AUTH_RESULT, self._auth_result_body(2), seal=False)
            if self.cb.on_error:
                self.cb.on_error(f"auth failed: {exc}")
            return
        log.info("pairing accepted; channel established (encryption=%s)",
                 self.handshake.encryption_enabled)
        # Sent through the normal path, i.e. sealed when encryption is on. The
        # phone can read it because the challenge already handed over the Mac
        # nonce, which is all the key derivation needs -- so this doubles as
        # proof that the channel is actually working.
        self.send(proto.MsgType.AUTH_RESULT, self._auth_result_body(1))
        if self.cb.on_connected:
            self.cb.on_connected(addr)

    def _on_auth_result(self, pkt, addr):
        if self.role != "phone" or not self.handshake:
            return
        try:
            self.handshake.accept_mac_nonce(pkt.payload)
        except SecurityError as exc:
            log.warning("pairing rejected: %s", exc)
            if self.cb.on_error:
                self.cb.on_error(str(exc))

    def _on_error(self, pkt, addr):
        msg = pkt.payload.decode("utf-8", "replace")
        log.warning("peer error from %s: %s", addr, msg)
        if self.cb.on_error:
            self.cb.on_error(msg)

    # -- periodic ------------------------------------------------------- #
    def tick(self) -> None:
        """Call ~10 Hz: heartbeats, timeout detection, ping sampling."""
        now = time.monotonic()
        timed_out = self.session.check_timeout(now)
        if timed_out:
            self._was_alive = False
            if self.cb.on_timeout:
                self.cb.on_timeout()
        if self.session.is_alive():
            if self.session.should_send_heartbeat(now):
                self.send_heartbeat()
            if not self._pending_pings or (now - max(self._pending_pings.values())) > 1.0:
                self.send_ping()

    def stats_snapshot(self) -> Dict[str, float]:
        s = self.session.stats
        return {
            "state": self.session.state.value,
            "rtt_ms": round(s.rtt_ms, 3),
            "jitter_ms": round(s.jitter_ms, 3),
            "loss_ratio": round(s.loss_ratio, 4),
            "packets_received": s.packets_received,
            "packets_lost": s.packets_lost,
            "duplicates": s.duplicate_packets,
            "bytes_received": s.bytes_received,
        }
