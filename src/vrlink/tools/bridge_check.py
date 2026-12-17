"""Verify that the running Blender bridge renders *fresh* frames in stereo.

    vrlink-bridge-check                    # 127.0.0.1:47790
    vrlink-bridge-check --port 49000 --json

"Blender answered" and "Blender rendered what I asked for" are different
questions, and only the first one is answered by a successful TCP round trip.
This tool asks the second: it connects with the same Mac-side client the app
uses (:class:`~vrlink.renderer.blender_bridge.BlenderRenderer`), uploads the
demo scene, then renders several distinct head poses and checks, per frame:

* **freshness** -- two different camera poses must not return byte-identical
  pixels. Rendering the same pose twice *is* bit-identical in Blender (measured:
  0.0/255 mean absolute difference), which is what makes this a reliable test
  rather than a heuristic.
* **stereo disparity** -- the left and right eyes must disagree on real pixels.
  A rig that lost its interpupillary offset, or that rendered both eyes from one
  pose, comes back with the two images identical.
* **content** -- a flat image means the camera is pointing at empty sky (the
  classic symptom of a camera that missed the Y-up -> Z-up basis change; see
  ``docs/COORDINATES.md``).

The last pose is a repeat of the first: the same pose must produce the *same*
pixels, so a bridge that simply reruns the last request is caught too.

Before rendering anything it sends a ``ping``, because a TCP connect alone
proves only that a socket is open: a bridge whose main-thread timer was removed
(Blender deletes non-persistent ``bpy.app.timers`` callbacks when a ``.blend``
is loaded) accepts connections and answers nothing. That case is reported in
seconds, with the repair, instead of hanging in the scene upload.

Exit status is 0 when every check passes, 1 when a frame is wrong, 2 when the
bridge could not be reached, accepted the connection without dispatching, or
rejected the scene upload.
"""
from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..app.scene_builder import build_demo_scene
from ..renderer.base import RenderRequest, Renderer
from ..renderer.blender_bridge import ADDON_LOG_HINT, BlenderRenderer
from ..shared.config import AppConfig
from ..shared.logging_setup import get_logger
from ..shared.mathx import quat_from_ypr
from ..shared.pose import Pose
from ..vr.stereo import StereoRig

log = get_logger("tools.bridge_check")

#: A pixel counts as "different between the eyes" past this many 8-bit levels,
#: which is well above the quantisation noise of two independent renders.
DISPARITY_LEVELS = 8
#: ...and the eyes must differ on at least this percentage of pixels. Renders
#: with real stereo content score 0.6%-6.5% in the demo scene; a rig with no
#: baseline scores 0.00%.
MIN_CHANGED_PCT = 0.2
#: A frame flatter than this is empty sky, not a scene.
MIN_STD = 1.0
#: How long a ping may take. A ping crosses no render -- the add-on answers it
#: on its main-thread timer -- so this only measures "can Blender dispatch?".
PING_TIMEOUT_S = 5.0


class _NoFallback(Renderer):
    """A fallback that refuses to render.

    :class:`BlenderRenderer` silently switches to the software renderer when the
    socket drops, which would make this check pass on pixels Blender never
    produced. A check must fail loudly instead.
    """

    name = "unreachable"

    def render_eye(self, request: RenderRequest) -> np.ndarray:  # pragma: no cover
        raise RuntimeError("the bridge stopped answering mid-check "
                           "(no software fallback in a check)")


@dataclass
class FrameReport:
    """What one rendered stereo pair looks like."""

    pose_index: int
    checksum_left: int
    checksum_right: int
    mean_abs_diff: float
    changed_pct: float
    std_left: float
    ms_left: float = 0.0
    ms_right: float = 0.0

    def as_dict(self) -> dict:
        return {
            "pose": self.pose_index,
            "checksum_left": self.checksum_left,
            "checksum_right": self.checksum_right,
            "mean_abs_diff_eyes": round(self.mean_abs_diff, 3),
            "changed_pct_eyes": round(self.changed_pct, 3),
            "std_left": round(self.std_left, 2),
            "ms_left": round(self.ms_left, 1),
            "ms_right": round(self.ms_right, 1),
        }


def frame_report(pose_index: int, left: np.ndarray, right: np.ndarray,
                 ms_left: float = 0.0, ms_right: float = 0.0) -> FrameReport:
    """Measure one stereo pair: checksums, inter-eye differences, flatness."""
    diff = np.abs(left.astype(np.int16) - right.astype(np.int16))
    return FrameReport(
        pose_index=pose_index,
        checksum_left=int(left.astype(np.int64).sum()),
        checksum_right=int(right.astype(np.int64).sum()),
        mean_abs_diff=float(diff.mean()),
        changed_pct=float((diff > DISPARITY_LEVELS).mean() * 100.0),
        std_left=float(left.std()),
        ms_left=ms_left,
        ms_right=ms_right,
    )


def evaluate(reports: Sequence[FrameReport],
             repeats: Dict[int, int]) -> List[str]:
    """Return one message per problem found across ``reports``.

    ``repeats`` maps a pose index to the earlier pose index it re-renders.
    """
    problems: List[str] = []
    seen: Dict[Tuple[str, int], int] = {}
    for report in reports:
        i = report.pose_index
        if report.changed_pct < MIN_CHANGED_PCT:
            problems.append(
                f"pose {i}: left and right eyes agree on "
                f"{100.0 - report.changed_pct:.2f}% of pixels "
                f"(mean |L-R| {report.mean_abs_diff:.2f}) - the stereo rig has "
                "no usable disparity")
        if report.std_left < MIN_STD:
            problems.append(
                f"pose {i}: the left eye is a flat image (std "
                f"{report.std_left:.2f}) - the camera is probably pointing at "
                "empty sky")
        for eye, checksum in (("left", report.checksum_left),
                              ("right", report.checksum_right)):
            if i in repeats:
                source = next((r for r in reports
                               if r.pose_index == repeats[i]), None)
                if source is not None:
                    expected = (source.checksum_left if eye == "left"
                                else source.checksum_right)
                    if checksum != expected:
                        problems.append(
                            f"pose {i} {eye}: re-renders pose {repeats[i]} but "
                            f"the pixels differ ({checksum:,} vs {expected:,}) "
                            "- renders are not reproducible")
                continue
            if (eye, checksum) in seen:
                problems.append(
                    f"pose {i} {eye}: byte-identical to pose "
                    f"{seen[(eye, checksum)]} at a different camera pose - the "
                    "bridge is handing back a stale frame")
            seen[(eye, checksum)] = i
    return problems


def default_poses() -> List[Tuple[Pose, Optional[int]]]:
    """Head poses to render: varied, all with the demo scene in view.

    The last entry repeats the first, as a reproducibility control. Poses that
    look away from the scene are deliberately absent: an empty view is flat for
    boring reasons and would say nothing about the rig.
    """
    def pose(x: float, y: float, z: float, yaw: float) -> Pose:
        return Pose(np.array([x, y, z], dtype=float),
                    quat_from_ypr(yaw, 0.0, 0.0))

    return [
        (pose(0.0, 1.6, 0.0, 0.0), None),
        (pose(0.4, 1.6, 0.0, 0.0), None),
        (pose(-0.4, 1.7, -0.5, 0.0), None),
        (pose(0.0, 1.6, 0.0, 20.0), None),
        (pose(0.25, 1.8, -0.3, -15.0), None),
        (pose(0.0, 1.6, 0.0, 0.0), 0),
    ]


def run_check(renderer: BlenderRenderer, cfg: AppConfig,
              poses: Optional[Sequence[Tuple[Pose, Optional[int]]]] = None
              ) -> Tuple[List[FrameReport], List[str]]:
    """Drive ``renderer`` through ``poses``; return ``(reports, problems)``.

    Raises ``RuntimeError`` if the scene upload is rejected -- nothing after
    that is meaningful.
    """
    scene, _physics, _targets = build_demo_scene(with_physics=True)
    rig = rig_for(cfg)
    t0 = time.perf_counter()
    if not renderer.upload_scene(scene):
        raise RuntimeError(f"scene upload failed: {renderer.status.last_error}")
    upload_ms = (time.perf_counter() - t0) * 1000.0
    log.info("scene uploaded in %.0f ms", upload_ms)

    reports: List[FrameReport] = []
    repeats: Dict[int, int] = {}
    for index, (head, repeat_of) in enumerate(poses or default_poses()):
        left_view, right_view = rig.views(head)
        stamps = []
        for view in (left_view, right_view):
            t = time.perf_counter()
            image = renderer.render_eye(
                RenderRequest(scene, view, cfg.render.background, index, 0))
            stamps.append((image, (time.perf_counter() - t) * 1000.0))
        reports.append(frame_report(index, stamps[0][0], stamps[1][0],
                                    stamps[0][1], stamps[1][1]))
        if repeat_of is not None:
            repeats[index] = repeat_of
    return reports, evaluate(reports, repeats)


def reachable(host: str, port: int, timeout_s: float = 2.0) -> bool:
    """Is anything accepting connections on ``host:port``?

    Checked before a :class:`BlenderRenderer` is built so an unreachable bridge
    says so once, instead of logging the client's software-fallback warning.
    """
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _recv_exact(sock, n: int) -> bytes:
    """Read exactly ``n`` bytes; b"" when the peer hung up first."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            break
        buf += chunk
    return bytes(buf)


def ping(host: str, port: int, timeout_s: float = PING_TIMEOUT_S
         ) -> Optional[str]:
    """Round-trip one ``ping``; ``None`` when the bridge dispatched it.

    A bare TCP connect is not enough. A bridge whose main-thread timer has been
    removed still *accepts* connections, queues every request and answers none:
    ``reachable`` says yes and the next real request waits out a timeout. This
    asks the question that matters, early and bounded.
    """
    try:
        with socket.create_connection((host, port), timeout=timeout_s) as sock:
            sock.settimeout(timeout_s)
            body = json.dumps({"op": "ping"}).encode("utf-8")
            sock.sendall(b"RENDER\n" + struct.pack(">I", len(body)) + body)
            head = _recv_exact(sock, 4)
            if len(head) < 4:
                return "the bridge closed the connection without answering"
            (length,) = struct.unpack(">I", head)
            blob = _recv_exact(sock, length)
            meta = json.loads(blob.split(b"\x00", 1)[0].decode("utf-8"))
            if not meta.get("ok"):
                return f"the bridge rejected a ping: {meta.get('error')}"
            return None
    except socket.timeout:
        return ("it accepted the connection but did not answer a ping within "
                f"{timeout_s:.0f} s: it is listening, but its main-thread "
                "render timer is not running. Blender removes non-persistent "
                "bpy.app.timers callbacks when a .blend file is loaded. Press "
                "'Start server' in the VR Link panel and run this check "
                "again.")
    except (OSError, ValueError) as exc:
        return f"the ping failed: {exc}"


def rig_for(cfg: AppConfig) -> StereoRig:
    """The stereo rig the pipeline would use for this config."""
    rig = StereoRig(cfg.display, near=cfg.render.near_clip,
                    far=cfg.render.far_clip)
    rig.validate()
    return rig


def _print_table(reports: Sequence[FrameReport]) -> None:
    print(f"{'pose':>4} {'left sum':>13} {'right sum':>13} "
          f"{'|L-R|':>6} {'changed':>8} {'std':>6} {'ms/eye':>8}")
    for r in reports:
        print(f"{r.pose_index:>4} {r.checksum_left:>13,} {r.checksum_right:>13,} "
              f"{r.mean_abs_diff:>6.2f} {r.changed_pct:>7.2f}% "
              f"{r.std_left:>6.1f} {(r.ms_left + r.ms_right) / 2.0:>8.0f}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vrlink-bridge-check",
        description="Check the running Blender bridge renders fresh stereo "
                    "frames (not just that it answers)")
    parser.add_argument("--host", default=None, help="bridge host")
    parser.add_argument("--port", type=int, default=None, help="bridge port")
    parser.add_argument("--config", default=None,
                        help="app config to read the bridge address from")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    cfg = AppConfig.load(args.config)
    cfg.validate()
    host = args.host or cfg.render.blender_host
    port = args.port or cfg.render.blender_port

    if not reachable(host, port):
        print(f"bridge unreachable at {host}:{port}: nothing is listening "
              "(start the add-on server from the VR Link panel, or the "
              "background worker; see docs/RUNBOOK.md B4)")
        return 2

    unanswered = ping(host, port)
    if unanswered is not None:
        print(f"bridge at {host}:{port} is not dispatching: {unanswered}")
        print(f"add-on log: {ADDON_LOG_HINT}")
        return 2

    # Use the quality settings the app will actually run, so the check measures
    # the production path rather than the add-on's legacy defaults.
    renderer = BlenderRenderer(host=host, port=port, timeout_s=60.0,
                               fallback=_NoFallback(),
                               samples=cfg.render.blender_samples,
                               shadows=cfg.render.blender_shadows,
                               engine=cfg.render.blender_engine,
                               antialias=cfg.render.blender_antialias,
                               compress=cfg.render.blender_compress)
    if not renderer.connect():
        print(f"bridge unreachable at {host}:{port}: "
              f"{renderer.status.last_error}")
        return 2
    try:
        reports, problems = run_check(renderer, cfg)
    except RuntimeError as exc:
        print(f"check could not run: {exc}")
        return 2
    finally:
        renderer.close()

    if args.json:
        print(json.dumps({"bridge": {"host": host, "port": port},
                          "frames": [r.as_dict() for r in reports],
                          "problems": problems}, indent=2))
    else:
        _print_table(reports)
        print()
    if problems:
        if not args.json:
            print("FAIL:")
            for problem in problems:
                print(f" - {problem}")
        return 1
    if not args.json:
        print(f"PASS: {len(reports)} poses rendered fresh, with stereo "
              f"disparity on >= {MIN_CHANGED_PCT}% of pixels, and the repeated "
              "pose reproduced byte-for-byte")
    return 0


if __name__ == "__main__":
    sys.exit(main())
