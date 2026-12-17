"""Phone simulator + end-to-end harness.

The simulator is the phone-side application's software twin: it speaks the real
wire protocol over a real (or loopback) transport, sends the same pose / IMU /
gesture messages the Android app sends, and consumes the VR frames the Mac
produces. That makes the *entire* pipeline -- protocol, auth, tracking, render,
send, receive -- testable with no phone attached.

It is not a mock of the pipeline: it drives the same ``VrLink`` and
``MacApplication`` classes the hardware path uses.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..app.mac_server import MacApplication
from ..networking.link import Callbacks, VrLink
from ..networking.security import Handshake, PairingCode
from ..networking.session import Session
from ..networking.transport import LoopbackNetwork, SocketTransport, Transport
from ..shared import protocol as proto
from ..shared.config import AppConfig, load as load_config
from ..shared.logging_setup import configure, get_logger
from ..tracking.backends import SimulatedBackend

log = get_logger("tools.simulator")


@dataclass
class PhoneSimStats:
    poses_sent: int = 0
    imu_sent: int = 0
    gestures_sent: int = 0
    frames_received: int = 0
    frames_missed: int = 0
    bytes_received: int = 0
    e2e_ms: List[float] = field(default_factory=list)
    decode_ms: List[float] = field(default_factory=list)

    def summary(self) -> Dict[str, float]:
        def pct(vals, p):
            if not vals:
                return 0.0
            s = sorted(vals)
            return s[min(len(s) - 1, int(round(p / 100.0 * (len(s) - 1))))]

        return {
            "poses_sent": self.poses_sent,
            "imu_sent": self.imu_sent,
            "gestures_sent": self.gestures_sent,
            "frames_received": self.frames_received,
            "frames_missed": self.frames_missed,
            "megabytes_received": round(self.bytes_received / 1e6, 3),
            "e2e_ms_p50": round(pct(self.e2e_ms, 50), 2),
            "e2e_ms_p95": round(pct(self.e2e_ms, 95), 2),
            "e2e_ms_mean": round(statistics.fmean(self.e2e_ms), 2) if self.e2e_ms else 0.0,
            "decode_ms_mean": round(statistics.fmean(self.decode_ms), 2) if self.decode_ms else 0.0,
        }


class PhoneSimulator:
    """The phone side of the link, driven by a synthetic 6DoF trajectory."""

    def __init__(self, transport: Transport, *, tracking: Optional[SimulatedBackend] = None,
                 handshake: Optional[Handshake] = None, name: str = "simulated-M06",
                 fps: int = 60, imu_hz: int = 200):
        self.transport = transport
        self.link = VrLink(transport, role="phone", handshake=handshake,
                           session=Session())
        self.link.cb = Callbacks(on_vr_frame=self._on_vr_frame,
                                 on_vr_frame_header=self._on_vr_frame_header)
        self.tracker = tracking or SimulatedBackend(relocalize_every_s=0.0)
        self.name = name
        self.fps = fps
        self.imu_hz = imu_hz
        self.stats = PhoneSimStats()
        self._header: Optional[Dict] = None
        self._pending_pose_ts: int = 0

    # -- lifecycle ------------------------------------------------------ #
    def connect(self) -> None:
        self.link.send_hello(self.name, capabilities=0x01)   # 0x01 = pose stream

    def authenticate(self, code: Optional[PairingCode] = None) -> None:
        """Send AUTH. Must be called *after* the Mac's challenge is received,
        so the tag is bound to the Mac's nonce, and while ``can_seal`` is still
        False so the message leaves in the clear."""
        if self.link.handshake is None:
            if code is None:
                raise ValueError("no handshake and no pairing code supplied")
            self.link.handshake = Handshake(code, local_is_mac=False)
        self.link.send_auth()

    # -- outgoing ------------------------------------------------------- #
    def send_pose(self, now_ns: int) -> None:
        pose = self.tracker.update(now_ns=now_ns)
        self._pending_pose_ts = pose.timestamp_ns
        self.link.send_pose(pose.position.v, pose.orientation.to_array())
        self.stats.poses_sent += 1

    def send_imu(self, now_ns: int, count: int = 4) -> None:
        """Emit synthetic inertial samples at ``imu_hz``, batched.

        The Galaxy M06 reports gravity along body +Y when held level, which is
        what the Mac-side filter expects (see ``tracking/imu.py``).
        """
        samples = []
        for i in range(count):
            dt_ns = int((i - count) * 1e9 / self.imu_hz)
            samples.append((now_ns + dt_ns, 0.0, 9.80665, 0.0, 0.0, 0.0, 0.0))
        self.link.send_imu_batch(samples)
        self.stats.imu_sent += count

    def send_gesture(self, name: str, hand: int = 0, conf: float = 0.9,
                     position=(0.5, 0.5, 0.0)) -> None:
        self.link.send_gesture(name, hand, conf, position)
        self.stats.gestures_sent += 1

    # -- incoming ------------------------------------------------------- #
    def _on_vr_frame_header(self, header: Dict, addr) -> None:
        self._header = header

    def _on_vr_frame(self, payload: bytes, addr) -> None:
        t0 = time.perf_counter()
        header = self._header
        if header is None:
            return
        self.stats.frames_received += 1
        self.stats.bytes_received += len(payload)
        # Simulated decode: the phone would hand this to MediaCodec. Only the raw
        # path has a predictable payload size; an H.264 access unit is whatever
        # the encoder decided, so "shorter than w*h*3" does not mean loss there.
        if header.get("codec") == proto.Codec.RAW_RGB:
            expected = int(header.get("width", 0)) * int(header.get("height", 0)) * 3
            if len(payload) < expected:
                self.stats.frames_missed += 1
        self.stats.decode_ms.append((time.perf_counter() - t0) * 1000.0)
        # pts_ns is the pose capture time the Mac rendered this frame from.
        pose_ts = int(header.get("pts_ns", 0) or 0)
        if pose_ts > 0:
            self.stats.e2e_ms.append((time.time_ns() - pose_ts) / 1e6)

    def poll(self) -> int:
        return self.link.poll()


# --------------------------------------------------------------------------- #
# End-to-end harness
# --------------------------------------------------------------------------- #
def run_end_to_end(*, frames: int = 60, render_size: Optional[int] = None,
                   use_auth: bool = True, drop_rate: float = 0.0,
                   renderer: str = "software", fps: Optional[int] = None,
                   real_socket: bool = False,
                   encrypt: bool = False, codec: str = "raw") -> Dict:
    """Drive Mac + simulated phone through the real protocol and measure.

    Set ``real_socket=True`` to use actual UDP on localhost instead of the
    in-memory transport -- slower, but it exercises the OS network stack.
    Set ``encrypt=True`` to run the whole thing over the sealed channel.
    """
    cfg = AppConfig()
    if render_size:
        cfg.render.eye_width = render_size
        cfg.render.eye_height = render_size
        cfg.display.per_eye_width_px = render_size
        cfg.display.per_eye_height_px = render_size
    if fps:
        cfg.display.target_fps = fps
    cfg.network.video_codec = codec
    cfg.validate()

    code = PairingCode("424242") if use_auth else None
    if real_socket:
        mac_t = SocketTransport("127.0.0.1", 47990)
        phone_t = SocketTransport("127.0.0.1", 47991, peer=("127.0.0.1", 47990))
    else:
        mac_t, phone_t = LoopbackNetwork.pair(drop_rate=drop_rate)

    mac_handshake = Handshake(code, local_is_mac=True, encrypt=encrypt) if use_auth else None
    phone_handshake = Handshake(code, local_is_mac=False, encrypt=encrypt) if use_auth else None

    mac_link = VrLink(mac_t, role="mac", handshake=mac_handshake, session=Session(),
                      encrypt=encrypt)
    # ARCore removed: use simulated backend which generates its own trajectory
    app = MacApplication(cfg, renderer=renderer, tracking="simulated", link=mac_link,
                         physics_enabled=True)
    phone = PhoneSimulator(phone_t, handshake=phone_handshake, fps=cfg.display.target_fps)
    if use_auth:
        # Establish the Mac nonce, then let the phone compute the tag.
        phone.connect()
        time.sleep(0.01)
        mac_link.poll()
        time.sleep(0.01)
        phone.poll()                     # receives AUTH_RESULT (mac nonce)
        phone.authenticate(code)
        time.sleep(0.01)
        mac_link.poll()
        time.sleep(0.01)
        phone.poll()                     # AUTH_RESULT accepted -> channel ready
    else:
        phone.connect()
        time.sleep(0.01)
        mac_link.poll()

    # Send a burst of IMU so the Mac's fusion has data.
    now = time.time_ns()
    for i in range(40):
        phone.send_imu(now, count=4)
    mac_link.poll()

    t_start = time.monotonic()
    for i in range(frames):
        now = time.time_ns()
        if i % 10 == 0:
            phone.send_gesture("open_palm", 0, 0.9, (0.5, 0.5, 0.0))
        mac_link.poll()
        app.step()
        phone.poll()
    wall = time.monotonic() - t_start

    report = {
        "frames_requested": frames,
        "wall_seconds": round(wall, 3),
        "effective_fps": round(frames / max(1e-9, wall), 2),
        "auth": use_auth,
        "encryption": bool(encrypt and use_auth),
        "real_socket": real_socket,
        "drop_rate": drop_rate,
        "video_codec": cfg.network.video_codec,
        "mac": app.report(),
        "phone": phone.stats.summary(),
        "authoritative": not real_socket,
    }
    mac_t.close()
    phone_t.close()
    return report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="vrlink-sim",
                                description="Simulated phone + end-to-end harness")
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--render-size", type=int, default=None)
    p.add_argument("--no-auth", action="store_true")
    p.add_argument("--drop-rate", type=float, default=0.0)
    p.add_argument("--renderer", default="software",
                   choices=["software", "blender", "null"])
    p.add_argument("--real-socket", action="store_true")
    p.add_argument("--encrypt", action="store_true",
                   help="run the whole session over the sealed channel")
    p.add_argument("--fps", type=int, default=None)
    p.add_argument("--codec", default="raw", choices=["raw", "h264"],
                   help="display-stream payload: raw RGB, or H.264 (needs 'vrlink[video]')")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("--out", default=None, help="write the report JSON here")
    args = p.parse_args(argv)

    configure("INFO")
    report = run_end_to_end(frames=args.frames, render_size=args.render_size,
                            use_auth=not args.no_auth, drop_rate=args.drop_rate,
                            renderer=args.renderer, fps=args.fps,
                            real_socket=args.real_socket, encrypt=args.encrypt,
                            codec=args.codec)
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        ph, mac = report["phone"], report["mac"]
        print("=" * 68)
        print("VR LINK - end-to-end simulation")
        print("=" * 68)
        print(f"frames rendered      : {report['frames_requested']}")
        print(f"wall time            : {report['wall_seconds']} s "
              f"({report['effective_fps']} fps effective)")
        print(f"auth                 : {report['auth']}")
        print(f"encryption           : {report['encryption']}")
        print(f"transport            : {'real UDP' if args.real_socket else 'loopback'}")
        print(f"display codec        : {report['video_codec']} "
              f"({mac['frames_encoded']} frames encoded, "
              f"{mac['encode_ms']} ms to encode the last one)")
        print(f"phone frames received: {ph['frames_received']} "
              f"(missed {ph['frames_missed']})")
        print(f"e2e latency          : p50 {ph['e2e_ms_p50']} ms, "
              f"p95 {ph['e2e_ms_p95']} ms, mean {ph['e2e_ms_mean']} ms")
        print(f"bandwidth            : {ph['megabytes_received']} MB received")
        print(f"mac pipeline         : {mac['pipeline_ms']}")
        print(f"renderer             : {mac['renderer']['backend']}")
        print(f"tracking             : {mac['tracking']['backend']} "
              f"({mac['tracking']['status']})")
        print(f"gesture events       : {mac['gesture_events']}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)
        print(f"report written to {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
