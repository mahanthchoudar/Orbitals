"""The bridge check: does Blender render what it was asked for?

The tool exists because "the bridge answered" and "the frame is right" are
different questions, and the failure it guards against (a stale frame handed
back for a new camera pose) is invisible to every other test: the payload is
the right size, the right format and a perfectly valid image.

Blender is not a test dependency here. ``run_check`` is driven with fakes that
produce pose-dependent pixels, which is enough to pin the logic down; the real
bridge is exercised by ``vrlink-bridge-check`` against a live Blender.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pytest

from vrlink.app.scene_builder import build_demo_scene
from vrlink.shared.config import AppConfig
from vrlink.tools.bridge_check import (
    FrameReport,
    default_poses,
    evaluate,
    frame_report,
    main,
    rig_for,
    run_check,
)


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
def _image(seed: int, width: int = 64, height: int = 48) -> np.ndarray:
    """A textured image that depends on ``seed`` the way a real render does."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)


class _FakeStatus:
    last_error = ""


class _FakeBridge:
    """Renders differently per eye pose, or repeats one image if ``stale``."""

    def __init__(self, *, stale: bool = False, no_disparity: bool = False,
                 flat: bool = False):
        self.stale = stale
        self.no_disparity = no_disparity
        self.flat = flat
        self.status = _FakeStatus()
        self.uploads = 0
        self.requests = 0
        self._images: Dict[str, np.ndarray] = {}

    def upload_scene(self, scene) -> bool:
        self.uploads += 1
        return True

    def render_eye(self, request):
        self.requests += 1
        h, w = request.eye.height, request.eye.width
        if self.flat:
            return np.full((h, w, 3), 200, dtype=np.uint8)
        if self.stale:
            return _image(0, w, h)
        # The view matrix encodes the camera pose, so hashing it makes the
        # pixels a function of the pose -- and of the eye, unless told not to
        # differ between eyes.
        seed = 0 if self.no_disparity else abs(hash(request.eye.view_matrix.tobytes()))
        seed += 0 if self.no_disparity else (1 if request.eye.name == "left" else 2)
        key = f"{seed}:{w}x{h}"
        if key not in self._images:
            self._images[key] = _image(seed % (2 ** 32), w, h)
        return self._images[key]


@pytest.fixture()
def small_cfg() -> AppConfig:
    cfg = AppConfig()
    cfg.render.eye_width = 96
    cfg.render.eye_height = 96
    cfg.display.per_eye_width_px = 96
    cfg.display.per_eye_height_px = 96
    cfg.validate()
    return cfg


# --------------------------------------------------------------------------- #
# Measuring one frame
# --------------------------------------------------------------------------- #
class TestFrameReport:
    def test_identical_eyes_have_no_disparity(self):
        left = _image(1)
        report = frame_report(0, left, left.copy())
        assert report.changed_pct == 0.0
        assert report.mean_abs_diff == 0.0
        assert report.checksum_left == report.checksum_right

    def test_different_eyes_report_disparity(self):
        report = frame_report(0, _image(1), _image(2))
        assert report.changed_pct > 50.0
        assert report.mean_abs_diff > 1.0
        assert report.checksum_left != report.checksum_right

    def test_checksum_identifies_the_image(self):
        a, b = _image(3), _image(4)
        assert frame_report(0, a, b).checksum_left == _image(3).astype(np.int64).sum()
        assert frame_report(0, a, b).checksum_left != frame_report(0, b, a).checksum_left

    def test_as_dict_is_json_safe(self):
        import json

        payload = frame_report(2, _image(1), _image(2), 12.5, 13.5).as_dict()
        assert payload["pose"] == 2
        assert payload["ms_left"] == 12.5
        json.dumps(payload)  # would raise on numpy scalars


# --------------------------------------------------------------------------- #
# Judging a run
# --------------------------------------------------------------------------- #
class TestEvaluate:
    def _report(self, i, checksum, *, changed=3.0, std=40.0):
        return FrameReport(i, checksum, checksum + 7, 4.0, changed, std)

    def test_a_clean_run_has_no_problems(self):
        reports = [self._report(i, 1000 + i) for i in range(4)]
        assert evaluate(reports, {}) == []

    def test_stale_frames_are_caught(self):
        """Two different poses returning identical pixels is the classic bug."""
        reports = [self._report(0, 1000), self._report(1, 1000)]
        problems = evaluate(reports, {})
        # Once per eye: both eyes of pose 1 repeated pose 0's pixels.
        assert len(problems) == 2
        assert all("stale frame" in p and "pose 1" in p for p in problems)

    def test_a_repeat_pose_must_reproduce_exactly(self):
        reports = [self._report(0, 1000), self._report(1, 2000),
                   self._report(2, 2000)]
        problems = evaluate(reports, {2: 0})
        assert len(problems) == 2  # one per eye
        assert all("not reproducible" in p for p in problems)

    def test_a_repeat_pose_that_matches_is_accepted(self):
        reports = [self._report(0, 1000), self._report(1, 2000),
                   self._report(2, 1000)]
        assert evaluate(reports, {2: 0}) == []

    def test_no_disparity_is_caught(self):
        reports = [self._report(0, 1000, changed=0.0)]
        problems = evaluate(reports, {})
        assert len(problems) == 1
        assert "no usable disparity" in problems[0]

    def test_a_flat_frame_is_caught(self):
        """Flat greyscale means the camera is looking at empty sky."""
        reports = [self._report(0, 1000, std=0.0)]
        problems = evaluate(reports, {})
        assert len(problems) == 1
        assert "flat image" in problems[0]

    def test_one_bad_frame_reports_every_problem(self):
        reports = [self._report(0, 1000, changed=0.0, std=0.0)]
        assert len(evaluate(reports, {})) == 2


# --------------------------------------------------------------------------- #
# Driving a bridge
# --------------------------------------------------------------------------- #
class TestRunCheck:
    def test_healthy_bridge_passes(self, small_cfg):
        bridge = _FakeBridge()
        reports, problems = run_check(bridge, small_cfg)
        assert problems == []
        assert len(reports) == len(default_poses())
        assert bridge.uploads == 1
        assert bridge.requests == 2 * len(default_poses())

    def test_uploads_the_scene_once(self, small_cfg):
        """A stale-scene check is worthless; the scene must be the demo scene."""
        bridge = _FakeBridge()
        run_check(bridge, small_cfg)
        assert bridge.uploads == 1

    def test_stale_bridge_fails(self, small_cfg):
        _, problems = run_check(_FakeBridge(stale=True), small_cfg)
        assert any("stale frame" in p for p in problems)
        # ...and every frame also has identical eyes, so nothing is believable.
        assert any("no usable disparity" in p for p in problems)

    def test_bridge_without_disparity_fails(self, small_cfg):
        _, problems = run_check(_FakeBridge(no_disparity=True), small_cfg)
        assert any("no usable disparity" in p for p in problems)

    def test_empty_view_fails(self, small_cfg):
        _, problems = run_check(_FakeBridge(flat=True), small_cfg)
        assert any("flat image" in p for p in problems)

    def test_rejected_scene_upload_aborts(self, small_cfg):
        class Rejecting(_FakeBridge):
            def upload_scene(self, scene):
                self.status.last_error = "no such op"
                return False

        with pytest.raises(RuntimeError) as excinfo:
            run_check(Rejecting(), small_cfg)
        assert "scene upload failed" in str(excinfo.value)


class TestDefaultPoses:
    def test_the_last_pose_repeats_the_first(self):
        poses = default_poses()
        assert poses[-1][1] == 0
        first, last = poses[0][0], poses[-1][0]
        assert np.allclose(first.position.v, last.position.v)
        assert first.orientation.w == pytest.approx(last.orientation.w)

    def test_poses_are_distinct(self, small_cfg):
        """Identical views would make the freshness test vacuous.

        Two poses may share a position and differ in orientation (that is a
        real head turn); what matters is that every *camera* is different.
        """
        rig = rig_for(small_cfg)
        keys = set()
        for pose, _ in default_poses():
            left, _right = rig.views(pose)
            keys.add(tuple(np.round(left.view_matrix.ravel(), 6)))
        assert len(keys) == len(default_poses()) - 1, "only the repeat may match"

    def test_pose_variety_includes_a_head_turn(self):
        """A pure translation sweep can miss a rig that ignores rotation."""
        orientations = {(round(p.orientation.w, 6), round(p.orientation.y, 6))
                        for p, _ in default_poses()}
        assert len(orientations) > 1


class TestRig:
    def test_eyes_are_offset_by_the_ipd(self, small_cfg):
        rig = rig_for(small_cfg)
        poses = [p for p, _ in default_poses()]
        left, right = rig.views(poses[0])
        separation = float(np.linalg.norm(left.pose.position.v
                                          - right.pose.position.v))
        assert separation == pytest.approx(rig.ipd_m, rel=1e-3)
        assert not np.allclose(left.view_matrix, right.view_matrix)
        assert left.width == small_cfg.render.eye_width
        assert left.height == small_cfg.render.eye_height


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
class TestCli:
    def test_unreachable_bridge_exits_2(self, monkeypatch, capsys):
        """A closed port must fail before any client is built, with advice."""
        from vrlink.tools import bridge_check

        built = []

        class Exploding:
            def __init__(self, *a, **k):
                built.append(1)
                raise AssertionError("renderer built for a dead port")

        monkeypatch.setattr(bridge_check, "BlenderRenderer", Exploding)
        code = main(["--port", "1"])  # port 1 is closed on any sane machine
        assert code == 2
        out = capsys.readouterr().out
        assert "unreachable at 127.0.0.1:1" in out
        assert "nothing is listening" in out
        assert built == [], "no point connecting when nothing listens"

    def test_reachable_finds_a_listening_socket(self):
        import socket

        from vrlink.tools.bridge_check import reachable

        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        try:
            assert reachable("127.0.0.1", server.getsockname()[1])
            assert not reachable("127.0.0.1", 1)
        finally:
            server.close()

    def test_healthy_bridge_exits_0_with_json(self, monkeypatch, capsys,
                                              small_cfg):
        from vrlink.tools import bridge_check

        class Alive(_FakeBridge):
            def __init__(self, *a, **k):
                super().__init__()

            def connect(self):
                return True

            def close(self):
                pass

        monkeypatch.setattr(bridge_check, "reachable", lambda *a, **k: True)
        monkeypatch.setattr(bridge_check, "ping", lambda *a, **k: None)
        monkeypatch.setattr(bridge_check, "BlenderRenderer", Alive)
        monkeypatch.setattr(bridge_check, "rig_for", lambda cfg: rig_for(small_cfg))
        code = main(["--json"])
        assert code == 0
        out = capsys.readouterr().out
        assert '"problems": []' in out.replace("\\n", "")

    def test_broken_bridge_exits_1(self, monkeypatch, capsys, small_cfg):
        from vrlink.tools import bridge_check

        class Stale(_FakeBridge):
            def __init__(self, *a, **k):
                super().__init__(stale=True)

            def connect(self):
                return True

            def close(self):
                pass

        monkeypatch.setattr(bridge_check, "reachable", lambda *a, **k: True)
        monkeypatch.setattr(bridge_check, "ping", lambda *a, **k: None)
        monkeypatch.setattr(bridge_check, "BlenderRenderer", Stale)
        monkeypatch.setattr(bridge_check, "rig_for", lambda cfg: rig_for(small_cfg))
        code = main([])
        assert code == 1
        assert "FAIL" in capsys.readouterr().out

    def test_a_listening_bridge_that_cannot_dispatch_exits_2(self, monkeypatch,
                                                             capsys):
        """The reported failure at the CLI level: sockets open, timer gone.

        It used to show up as a hang inside the scene upload, with nothing to
        act on. It is now a two-second exit with the log path and the button.
        """
        from vrlink.tools import bridge_check

        built = []

        class NeverBuilt:
            def __init__(self, *a, **k):
                built.append(1)
                raise AssertionError("no renderer for a bridge that cannot dispatch")

        monkeypatch.setattr(bridge_check, "reachable", lambda *a, **k: True)
        monkeypatch.setattr(
            bridge_check, "ping",
            lambda *a, **k: "it accepted the connection but did not answer a ping")
        monkeypatch.setattr(bridge_check, "BlenderRenderer", NeverBuilt)

        code = main([])
        out = capsys.readouterr().out
        assert code == 2
        assert "is not dispatching" in out
        assert "addon.log" in out
        assert built == [], "the scene upload must not even be attempted"


class _AnsweringBridge:
    """A one-shot stand-in for the add-on: read one request, write one reply."""

    def __init__(self, reply: dict):
        import socket
        import threading

        self.server = socket.socket()
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(("127.0.0.1", 0))
        self.server.listen(1)
        self.port = self.server.getsockname()[1]
        self.reply = reply
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        import json
        import socket
        import struct

        try:
            conn, _ = self.server.accept()
        except OSError:
            return
        with conn:
            head = b""
            while len(head) < 11:
                chunk = conn.recv(11 - len(head))
                if not chunk:
                    return
                head += chunk
            (length,) = struct.unpack(">I", head[7:11])
            body = b""
            while len(body) < length:
                body += conn.recv(length - len(body))
            assert json.loads(body)["op"] == "ping"
            blob = json.dumps(self.reply).encode() + b"\x00"
            conn.sendall(struct.pack(">I", len(blob)) + blob)

    def close(self):
        self.server.close()


class TestPing:
    """A TCP connect says a socket is open, not that Blender is dispatching."""

    def test_a_silent_bridge_is_reported_quickly(self):
        import socket
        import threading
        import time

        from vrlink.tools.bridge_check import ping

        server = socket.socket()
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]

        def hold_open():
            try:
                conn, _ = server.accept()
            except OSError:
                return
            with conn:
                conn.recv(65536)
                time.sleep(1.0)

        threading.Thread(target=hold_open, daemon=True).start()
        try:
            t0 = time.perf_counter()
            problem = ping("127.0.0.1", port, timeout_s=0.3)
            elapsed = time.perf_counter() - t0
        finally:
            server.close()

        assert problem is not None
        assert "did not answer a ping" in problem
        assert "Start server" in problem
        assert elapsed < 0.9, f"ping waited {elapsed:.1f}s"

    def test_an_answering_bridge_pings_clean(self):
        from vrlink.tools.bridge_check import ping

        bridge = _AnsweringBridge({"ok": True, "pong": 3})
        try:
            assert ping("127.0.0.1", bridge.port) is None
        finally:
            bridge.close()

    def test_a_rejected_ping_is_an_error(self):
        from vrlink.tools.bridge_check import ping

        bridge = _AnsweringBridge({"ok": False, "error": "unknown op 'ping'"})
        try:
            problem = ping("127.0.0.1", bridge.port)
        finally:
            bridge.close()

        assert problem is not None and "rejected a ping" in problem


class TestFallback:
    def test_the_check_refuses_a_software_fallback(self):
        """Otherwise dead Blender pixels would pass as a healthy bridge."""
        from vrlink.tools.bridge_check import _NoFallback

        with pytest.raises(RuntimeError):
            _NoFallback().render_eye(None)
