"""Wire protocol for the phone <-> Mac link.

Design goals, in priority order: (1) low latency, (2) small packets, (3)
unambiguous parsing. The format is a fixed 32-byte little-endian header
followed by a type-specific body. It is deliberately simple so the Android
side can build it with a ``ByteBuffer`` and no third-party library.

Header layout (little endian)::

    offset  size  field
    0       4     magic  = b'VRLK'
    4       1     version
    5       1     msg_type
    6       1     flags
    7       1     reserved
    8       4     sequence number (uint32)
    12      8     capture timestamp (int64 nanoseconds, monotonic)
    20      4     payload length (uint32)
    24      8     sender session id (uint64)
    ---- 32 bytes total ----

A datagram is exactly ``header + payload``; there is never a length-prefix
beyond the header itself. This keeps a UDP read a single ``recv`` plus a
single parse.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, List, Optional, Tuple

import numpy as np

MAGIC = b"VRLK"
VERSION = 1
HEADER = struct.Struct("<4sBBBBIQIQ")  # see _check_layout
HEADER_SIZE = 32

# Sanity bounds so a malformed/ malicious packet cannot allocate wildly.
MAX_PAYLOAD = 4 * 1024 * 1024

#: Largest whole datagram we will put on the wire. 65507 is the theoretical
#: UDP/IPv4 maximum (65535 minus the IP and UDP headers); staying under it keeps
#: every send a single syscall with no IP-level reassembly surprises.
MAX_DATAGRAM = 65507

#: Largest frame payload that fits in one datagram, header included.
MAX_DATAGRAM_PAYLOAD = MAX_DATAGRAM - HEADER_SIZE

#: Largest datagram the platforms we actually run on will *send*.
#: UDP/IPv4 permits 65507 bytes, but macOS refuses anything above
#: ``net.inet.udp.maxdgram`` (9216 on this Mac) with ``EMSGSIZE``/errno 40.
#: Measured: 9216 sends, 9500 and 65475 both fail. Fragmenting at the
#: theoretical limit therefore produced frames that never left the Mac.
SAFE_DATAGRAM = 9216

#: ``SAFE_DATAGRAM`` minus the protocol header: the default chunk size
#: ``VrLink.send_frame`` uses when no explicit one is given.
SAFE_DATAGRAM_PAYLOAD = SAFE_DATAGRAM - HEADER_SIZE


class MsgType(IntEnum):
    # --- handshake / control -------------------------------------------
    HELLO = 1
    HELLO_ACK = 2
    AUTH = 3
    AUTH_RESULT = 4
    PING = 5
    PONG = 6
    HEARTBEAT = 7
    CONTROL = 8          # calibrate / reset-origin / set-mode / shutdown
    ERROR = 9
    DISCONNECT = 10
    # --- phone -> Mac ---------------------------------------------------
    IMU_BATCH = 20       # batched inertial samples
    POSE = 21            # on-device 6DoF (ARCore backend)
    CAMERA_HEADER = 22   # metadata for an encoded camera frame
    CAMERA_FRAME = 23    # encoded camera bytes (H.264/JPEG)
    HAND_LANDMARKS = 24  # raw landmarks when phone-side CV is used
    GESTURE = 25
    # --- Mac -> phone ---------------------------------------------------
    VR_FRAME_HEADER = 40
    VR_FRAME = 41        # encoded stereo frame bytes
    UI_STATE = 42
    STATS = 43


FLAG_KEYFRAME = 0x01
FLAG_KEYPOINTS = 0x02
FLAG_COMPRESSED = 0x04


def _check_layout() -> None:
    assert HEADER.size == HEADER_SIZE, HEADER.size


_check_layout()


@dataclass
class Header:
    msg_type: MsgType
    sequence: int = 0
    timestamp_ns: int = 0
    payload_len: int = 0
    session_id: int = 0
    flags: int = 0

    def pack(self) -> bytes:
        return HEADER.pack(
            MAGIC,
            VERSION,
            int(self.msg_type),
            self.flags & 0xFF,
            0,
            self.sequence & 0xFFFFFFFF,
            int(self.timestamp_ns) & 0x7FFFFFFFFFFFFFFF,
            self.payload_len & 0xFFFFFFFF,
            self.session_id & 0xFFFFFFFFFFFFFFFF,
        )

    @staticmethod
    def unpack(buf: bytes) -> "Header":
        if len(buf) < HEADER_SIZE:
            raise ProtocolError(f"header truncated: {len(buf)} < {HEADER_SIZE}")
        magic, ver, mtype, flags, _res, seq, ts, plen, sid = HEADER.unpack_from(buf, 0)
        if magic != MAGIC:
            raise ProtocolError(f"bad magic {magic!r}")
        if ver != VERSION:
            raise ProtocolError(f"unsupported version {ver}")
        if plen > MAX_PAYLOAD:
            raise ProtocolError(f"payload too large: {plen}")
        try:
            mt = MsgType(mtype)
        except ValueError as exc:
            raise ProtocolError(f"unknown message type {mtype}") from exc
        return Header(mt, seq, ts, plen, sid, flags)


class ProtocolError(ValueError):
    """Raised when a datagram cannot be parsed safely."""


class Packet:
    """A parsed datagram: header + raw payload slice (zero-copy view)."""

    __slots__ = ("header", "payload")

    def __init__(self, header: Header, payload: bytes):
        self.header = header
        self.payload = payload

    @property
    def type(self) -> MsgType:
        return self.header.msg_type

    def __len__(self) -> int:
        return HEADER_SIZE + len(self.payload)


# --------------------------------------------------------------------------- #
# Encoders / decoders
# --------------------------------------------------------------------------- #
def encode(msg_type: MsgType, payload: bytes = b"", *, sequence: int = 0,
           timestamp_ns: int = 0, session_id: int = 0, flags: int = 0) -> bytes:
    if len(payload) > MAX_PAYLOAD:
        raise ProtocolError("payload too large to encode")
    hdr = Header(msg_type, sequence, timestamp_ns, len(payload), session_id, flags)
    return hdr.pack() + payload


def decode(datagram: bytes) -> Packet:
    hdr = Header.unpack(datagram)
    body = datagram[HEADER_SIZE:]
    if len(body) != hdr.payload_len:
        raise ProtocolError(
            f"payload length mismatch: header says {hdr.payload_len}, got {len(body)}"
        )
    return Packet(hdr, body)


# -- POSE (21) --------------------------------------------------------------- #
_POSE_STRUCT = struct.Struct("<3f4fB3f")  # pos, quat(wxyz), tracking_state, vel


class TrackingState(IntEnum):
    INITIALIZING = 0
    TRACKING = 1
    PAUSED = 2
    LOST = 3
    RELOCALIZING = 4


def encode_pose(position: np.ndarray, quaternion_wxyz: np.ndarray, *,
                state: TrackingState = TrackingState.TRACKING,
                velocity: Optional[np.ndarray] = None) -> bytes:
    pos = np.asarray(position, dtype=np.float32).reshape(3)
    q = np.asarray(quaternion_wxyz, dtype=np.float32).reshape(4)
    vel = np.zeros(3, dtype=np.float32) if velocity is None else np.asarray(velocity, np.float32).reshape(3)
    return _POSE_STRUCT.pack(*pos, *q, int(state), *vel)


def decode_pose(body: bytes) -> Dict[str, object]:
    pos = _POSE_STRUCT.unpack_from(body, 0)
    return {
        "position": np.array(pos[0:3], dtype=float),
        "quaternion_wxyz": np.array(pos[3:7], dtype=float),
        "state": TrackingState(pos[7]),
        "velocity": np.array(pos[8:11], dtype=float),
    }


# -- IMU_BATCH (20) ---------------------------------------------------------- #
_IMU_STRUCT = struct.Struct("<Q6fB")  # t_ns, ax..az, gx..gz, (pad/accuracy)


def encode_imu_batch(samples: List[Tuple[int, float, float, float, float, float, float]]) -> bytes:
    """``samples`` = list of ``(t_ns, ax, ay, az, gx, gy, gz)``.

    A batch packs many 100-200 Hz samples into one datagram, which is what
    keeps per-packet overhead off the critical path.
    """
    out = bytearray()
    out += struct.pack("<H", len(samples))
    for s in samples:
        out += _IMU_STRUCT.pack(int(s[0]), *(float(x) for x in s[1:7]), 3)
    return bytes(out)


def decode_imu_batch(body: bytes) -> List[Dict[str, float]]:
    (count,) = struct.unpack_from("<H", body, 0)
    off = 2
    step = _IMU_STRUCT.size
    if len(body) < off + count * step:
        raise ProtocolError("IMU batch truncated")
    samples = []
    for _ in range(count):
        t, ax, ay, az, gx, gy, gz, acc = _IMU_STRUCT.unpack_from(body, off)
        off += step
        samples.append(
            {"t_ns": t, "accel": (ax, ay, az), "gyro": (gx, gy, gz), "accuracy": acc}
        )
    return samples


# -- CAMERA / VR FRAME headers ---------------------------------------------- #
_FRAME_HDR = struct.Struct("<IIIQI4f")  # w, h, codec, pts_ns, keyframe, 4 floats meta


class Codec(IntEnum):
    H264 = 1
    H265 = 2
    JPEG = 3
    RAW_RGB = 4
    YUV420 = 5


def encode_frame_header(width: int, height: int, codec: Codec, pts_ns: int,
                        keyframe: bool, meta: Optional[np.ndarray] = None) -> bytes:
    m = np.zeros(4, dtype=np.float32) if meta is None else np.asarray(meta, np.float32).reshape(4)
    return _FRAME_HDR.pack(int(width), int(height), int(codec), int(pts_ns),
                           1 if keyframe else 0, *m)


def decode_frame_header(body: bytes) -> Dict[str, object]:
    w, h, codec, pts, kf, *meta = _FRAME_HDR.unpack_from(body, 0)
    try:
        c = Codec(codec)
    except ValueError as exc:
        raise ProtocolError(f"unknown codec {codec}") from exc
    return {"width": w, "height": h, "codec": c, "pts_ns": pts,
            "keyframe": bool(kf), "meta": np.array(meta, dtype=float)}


# --------------------------------------------------------------------------- #
# Frame fragmentation
# --------------------------------------------------------------------------- #
# A 1280x720 raw RGB composite is ~2.7 MB: about 42 times the largest datagram
# UDP will carry. Sending it as one `sendto` fails with EMSGSIZE and the phone
# displays nothing, so frame payloads are split across datagrams. The fragment
# bookkeeping rides in the frame header's four reserved float slots, which keeps
# the 40-byte wire layout -- and therefore both implementations -- unchanged.
# float32 represents these integers exactly (all are far below 2**24).

def fragment_meta(index: int, count: int, total_len: int,
                  serial: int = 0) -> np.ndarray:
    """Bookkeeping for fragment ``index`` of ``count``, total ``total_len`` bytes.

    ``serial`` identifies the frame. It must be there: fragments can arrive out
    of order, so the receiving side cannot assume the first fragment it sees is
    index 0, and two consecutive frames of identical size are otherwise
    indistinguishable.
    """
    return np.array([index, count, total_len, serial], dtype=np.float32)


def parse_fragment_meta(meta) -> Tuple[int, int, int, int]:
    """``(index, count, total_len, serial)``; a whole single-part frame if absent."""
    if meta is None or len(meta) < 3:
        return 0, 1, 0, 0
    index, count, total = int(meta[0]), int(meta[1]), int(meta[2])
    serial = int(meta[3]) if len(meta) > 3 else 0
    return index, max(1, count), total, serial


def fragment_count(total_len: int, limit: int = MAX_DATAGRAM_PAYLOAD) -> int:
    """How many datagrams ``total_len`` bytes needs (at least one)."""
    if total_len <= 0:
        return 1
    return -(-total_len // max(1, limit))


class FrameAssembler:
    """Reassembles one frame payload that arrived as several datagrams.

    Out-of-order arrival is fine: fragments are stored by index. A *lost*
    fragment means the frame is dropped instead of displayed half-formed, and
    the next frame's index-0 fragment resets the buffer, so a partial frame can
    never be mistaken for a complete one.
    """

    def __init__(self, max_parts: int = 8192, max_bytes: int = MAX_PAYLOAD):
        self.max_parts = max_parts
        self.max_bytes = max_bytes
        self.completed = 0
        self.dropped = 0
        self._parts: Dict[int, bytes] = {}
        self._count = 1
        self._total = 0
        self._serial: Optional[int] = None

    def reset(self) -> None:
        self._parts.clear()
        self._count = 1
        self._total = 0
        self._serial = None

    def add(self, header: Optional[Dict[str, object]], payload: bytes):
        """Feed one datagram; returns the whole payload once it is complete."""
        index, count, total, serial = parse_fragment_meta((header or {}).get("meta"))
        if count <= 1:
            self.completed += 1
            return payload
        if count > self.max_parts or total > self.max_bytes:
            self.dropped += 1
            self.reset()
            return None
        if serial != self._serial:
            # A different frame: whatever was buffered was never completed, so
            # this is a clean start regardless of the order fragments arrive in.
            if self._parts:
                self.dropped += 1
            self.reset()
            self._serial = serial
            self._count = count
            self._total = total
        self._parts[index] = payload
        if len(self._parts) < self._count:
            return None
        if any(i not in self._parts for i in range(self._count)):
            return None
        out = b"".join(self._parts[i] for i in range(self._count))
        expected = self._total
        self.reset()
        if expected and len(out) != expected:
            self.dropped += 1
            return None
        self.completed += 1
        return out


# -- HELLO / AUTH ------------------------------------------------------------ #
def encode_hello(device_name: str, capabilities: int) -> bytes:
    name = device_name.encode("utf-8")[:63]
    return struct.pack("<BH", capabilities, len(name)) + name


def decode_hello(body: bytes) -> Dict[str, object]:
    # Header is 1 byte capabilities + 2 bytes name length = 3 bytes, then the
    # name. (An off-by-one here silently eats the first character.)
    caps, n = struct.unpack_from("<BH", body, 0)
    return {"capabilities": caps, "device_name": body[3:3 + n].decode("utf-8", "replace")}


def encode_auth(nonce: bytes, tag: bytes) -> bytes:
    if not (len(nonce) == 16 and len(tag) == 32):
        raise ProtocolError("auth nonce must be 16B and tag 32B")
    return bytes(nonce) + bytes(tag)


def decode_auth(body: bytes) -> Dict[str, bytes]:
    if len(body) < 48:
        raise ProtocolError("auth payload truncated")
    return {"nonce": body[:16], "tag": body[16:48]}


def encode_gesture(name: str, hand: int, confidence: float,
                   position: np.ndarray, extra: float = 0.0) -> bytes:
    p = np.asarray(position, dtype=np.float32).reshape(3)
    nm = name.encode("ascii")[:15]
    return struct.pack("<B15sBff3f", len(nm), nm, hand, confidence, extra, *p)


def decode_gesture(body: bytes) -> Dict[str, object]:
    n, nm, hand, conf, extra, *p = struct.unpack_from("<B15sBff3f", body, 0)
    return {"name": nm[:n].decode("ascii", "replace"), "hand": hand,
            "confidence": conf, "extra": extra, "position": np.array(p, dtype=float)}
