"""What the Mac puts on the wire, and when it decides to send it.

Two defects are pinned here, both reproduced against a live Blender 5.1 GUI
before they were fixed:

* A scene's object sizes never left the Mac. Only ``kind`` was sent, so the
  add-on built a unit cube/sphere/plane and the 0.28 m demo cubes rendered as
  1 m blocks.
* Scene uploads were cached by revision number alone. Every ``Scene`` starts at
  revision 0, so a second scene at the same revision was silently never sent and
  the bridge kept rendering the first one.
"""
from __future__ import annotations

import socket
import threading
import time

import numpy as np

from vrlink.renderer.base import RenderRequest
from vrlink.renderer.blender_bridge import BlenderRenderer
from vrlink.shared.mathx import Quaternion, Vec3
from vrlink.shared.pose import Pose
from vrlink.spatial.scene import BoxGeometry, Material, Node, PlaneGeometry, Scene, SphereGeometry
from vrlink.vr.stereo import EyeView


def _eye() -> EyeView:
    pose = Pose()
    return EyeView("left", pose, pose.view_matrix(), np.eye(4), 160, 160, 0)


def _node(geometry, **kw):
    return Node("n", geometry=geometry, material=Material(), **kw)


class _Recorder:
    """Stands in for the socket: records headers, answers ok."""

    def __init__(self):
        self.headers = []

    def send(self, header, payload):
        self.headers.append(header)

    def recv(self):
        return {"ok": True}, b""


def _renderer():
    r = BlenderRenderer()
    r.status.connected = True          # skip the real connect()
    rec = _Recorder()
    r._send = rec.send
    r._recv = rec.recv
    return r, rec


class TestExtentsOnTheWire:
    def test_box_sends_its_size(self):
        payload = BlenderRenderer._node_json(_node(BoxGeometry((0.28, 0.28, 0.28))))
        assert payload["kind"] == "BoxGeometry"
        assert np.allclose(payload["extents"], [0.28, 0.28, 0.28])

    def test_sphere_sends_its_diameter(self):
        payload = BlenderRenderer._node_json(_node(SphereGeometry(0.16)))
        assert np.allclose(payload["extents"], [0.32, 0.32, 0.32])

    def test_plane_sends_width_and_depth(self):
        payload = BlenderRenderer._node_json(_node(PlaneGeometry((8.0, 3.0))))
        # Mac planes lie in XZ: 8 wide, no thickness, 3 deep.
        assert np.allclose(payload["extents"], [8.0, 0.0, 3.0])

    def test_node_without_geometry_still_has_usable_extents(self):
        payload = BlenderRenderer._node_json(Node("empty"))
        assert payload["extents"] == [0.2, 0.2, 0.2]
        assert payload["kind"] == "empty"

    def test_node_scale_is_still_sent_separately(self):
        """Extents are local; the node's own scale stays the add-on's job."""
        node = _node(BoxGeometry((1.0, 1.0, 1.0)))
        node.scale = np.array([2.0, 1.0, 1.0])
        payload = BlenderRenderer._node_json(node)
        assert payload["scale"] == [2.0, 1.0, 1.0]
        assert np.allclose(payload["extents"], [1.0, 1.0, 1.0])


class TestSceneUploadCaching:
    def test_an_unchanged_scene_is_not_re_uploaded(self):
        r, rec = _renderer()
        scene = Scene("s")
        scene.add(Node("a"))
        assert r.upload_scene(scene) is True
        assert r.upload_scene(scene) is True
        assert len(rec.headers) == 1

    def test_a_bumped_revision_is_re_uploaded(self):
        r, rec = _renderer()
        scene = Scene("s")
        scene.add(Node("a"))
        r.upload_scene(scene)
        scene.add(Node("b"))
        r.upload_scene(scene)
        assert len(rec.headers) == 2

    def test_a_different_scene_at_the_same_revision_is_uploaded(self):
        r, rec = _renderer()
        first = Scene("first")
        first.add(Node("a"))
        second = Scene("second")
        second.add(Node("b"))
        assert first.revision == second.revision, "precondition: the collision"

        r.upload_scene(first)
        r.upload_scene(second)
        assert len(rec.headers) == 2
        assert rec.headers[1]["revision"] == second.revision
        assert [n["name"] for n in rec.headers[1]["nodes"]][-1] == "b"

    def test_reconnecting_forgets_the_cached_scene(self, monkeypatch):
        """A restarted Blender has an empty scene, so the next render re-sends."""
        r, rec = _renderer()
        scene = Scene("s")
        scene.add(Node("a"))
        r.upload_scene(scene)

        def fake_connect():
            r.status.connected = True
            r.scene_revision_sent = -1
            r._scene_sent = None
            return True

        monkeypatch.setattr(r, "connect", fake_connect)
        r.status.connected = False
        r.upload_scene(scene)
        assert len(rec.headers) == 2

    def test_a_move_right_after_an_upload_is_still_sent(self):
        """The upload records the transforms it delivered; a later move counts."""
        r, rec = _renderer()
        scene = Scene("s")
        cube = scene.add(Node("cube", geometry=BoxGeometry((0.3, 0.3, 0.3))))
        r.upload_scene(scene)
        sent_after_upload = len(rec.headers)

        cube.position = np.array([0.6, 0.0, -3.0])
        assert r.sync_transforms(scene) is True

        assert len(rec.headers) == sent_after_upload + 1
        assert rec.headers[-1]["op"] == "transforms"
        (payload,) = [n for n in rec.headers[-1]["nodes"] if n["name"] == "cube"]
        assert payload["position"] == [0.6, 0.0, -3.0]

    def test_a_failed_upload_is_not_cached(self):
        r, rec = _renderer()
        scene = Scene("s")
        scene.add(Node("a"))
        r._recv = lambda: ({"ok": False, "error": "boom"}, b"")
        assert r.upload_scene(scene) is False
        r._recv = rec.recv
        assert r.upload_scene(scene) is True
        assert len(rec.headers) == 2

    def test_the_sent_payload_carries_the_node_geometry(self):
        r, rec = _renderer()
        scene = Scene("s")
        scene.add(Node("cube", geometry=BoxGeometry((0.28, 0.28, 0.28))))
        r.upload_scene(scene)
        (cube,) = [n for n in rec.headers[0]["nodes"] if n["name"] == "cube"]
        assert np.allclose(cube["extents"], [0.28, 0.28, 0.28])


class TestSceneUploadDoesNotHang:
    """A scene upload to a bridge that accepts but never answers.

    This is the reported failure: the add-on's main-thread timer had been
    removed by a ``.blend`` load, so the socket kept accepting and the request
    was queued (``job 146: op=ping queued`` was the last log line) while nothing
    ever executed it. The Mac sat in ``recv`` until its timeout. The upload now
    has its own short deadline and says what to press.
    """

    def _silent_bridge(self):
        """A listener that reads one request and never replies."""
        server = socket.socket()
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 0))
        server.listen(1)

        def hold_open():
            try:
                conn, _ = server.accept()
            except OSError:      # the test closed the listener first
                return
            with conn:
                conn.recv(65536)  # the whole scene request arrives...
                time.sleep(1.0)   # ...and no reply ever does

        threading.Thread(target=hold_open, daemon=True).start()
        return server, server.getsockname()[1]

    def test_a_silent_bridge_fails_fast_with_the_repair(self):
        server, port = self._silent_bridge()
        scene = Scene("s")
        scene.add(Node("a"))
        try:
            renderer = BlenderRenderer(host="127.0.0.1", port=port,
                                       scene_timeout_s=0.3)
            assert renderer.connect() is True
            t0 = time.perf_counter()
            sent = renderer.upload_scene(scene)
            elapsed = time.perf_counter() - t0
        finally:
            server.close()

        assert sent is False
        assert elapsed < 0.9, f"upload waited {elapsed:.1f}s for a dead bridge"
        assert renderer.status.connected is False
        assert "Start server" in renderer.status.last_error
        assert "addon.log" in renderer.status.last_error
        assert renderer.sock is None, "the dead connection is dropped"

    def test_a_timed_out_reply_is_reported_not_swallowed(self):
        r, _rec = _renderer()
        scene = Scene("s")
        scene.add(Node("a"))

        def timing_out():
            raise socket.timeout("timed out")

        r._recv = timing_out
        assert r.upload_scene(scene) is False
        assert "timer" in r.status.last_error
        assert r.status.connected is False

    def test_the_scene_deadline_does_not_leak_into_rendering(self):
        r, _rec = _renderer()
        ours, theirs = socket.socketpair()
        ours.settimeout(r.timeout_s)
        r.sock = ours
        try:
            assert r.upload_scene(Scene("s")) is True
            assert r.sock.gettimeout() == r.timeout_s
        finally:
            ours.close()
            theirs.close()

    def test_a_timed_out_upload_is_retried_afterwards(self):
        """A timeout must not be remembered as "scene already sent"."""
        r, rec = _renderer()
        scene = Scene("s")
        scene.add(Node("a"))
        attempts = []

        def flaky():
            attempts.append(1)
            if len(attempts) == 1:
                raise socket.timeout("timed out")
            return {"ok": True}, b""

        r._recv = flaky
        assert r.upload_scene(scene) is False
        r.status.connected = True      # as a fresh connect() would leave it
        assert r.upload_scene(scene) is True
        assert len(rec.headers) == 2


class TestQualityKnobs:
    """The Mac owns the quality/rate trade-off, so it must reach the add-on.

    Measured on Blender 5.1 at 640x720: 8 samples with shadows 106 ms per eye,
    2 samples without shadows 37 ms, Workbench 12 ms. Those numbers are only
    reachable if the request actually carries the settings.
    """

    def test_the_render_header_carries_the_quality_settings(self):
        r = BlenderRenderer(samples=2, shadows=False, engine="workbench",
                            antialias=False)
        r.status.connected = True
        rec = _Recorder()
        r._send, r._recv = rec.send, rec.recv
        scene = Scene("s")
        scene.add(Node("a", geometry=BoxGeometry((0.3, 0.3, 0.3))))
        r.upload_scene(scene)
        rec.headers.clear()

        r.render_eye(RenderRequest(scene=scene, eye=_eye()))

        (header,) = [h for h in rec.headers if h["op"] == "render"]
        assert header["samples"] == 2
        assert header["shadows"] is False
        assert header["engine"] == "workbench"
        assert header["antialias"] is False

    def test_defaults_stay_on_the_quality_path(self):
        r = BlenderRenderer()
        assert r.samples == 8 and r.shadows is True
        assert r.engine == "auto" and r.antialias is True

    def test_the_factory_passes_the_config_through(self):
        from vrlink.renderer import make_renderer
        from vrlink.shared.config import AppConfig

        cfg = AppConfig().render
        cfg.blender_engine = "workbench"
        cfg.blender_samples = 3
        cfg.blender_shadows = False
        renderer = make_renderer("blender", cfg=cfg, allow_loopback=False)
        assert isinstance(renderer, BlenderRenderer)
        assert (renderer.engine, renderer.samples, renderer.shadows) == (
            "workbench", 3, False)


class TestTransformSync:
    """A moved or animated node must reach Blender without a scene rebuild.

    Measured before the fix: advancing the demo scene by 2 s (the spinner) and
    rendering again produced a byte-identical frame, so every animated and
    grabbed object was frozen in Blender while the Mac's scene carried on.
    """

    def _scene(self):
        scene = Scene("s")
        scene.add(Node("cube", geometry=BoxGeometry((0.3, 0.3, 0.3))))
        scene.add(Node("ball", geometry=SphereGeometry(0.1)))
        return scene

    def test_nothing_is_sent_for_an_unchanged_scene(self):
        r, rec = _renderer()
        scene = self._scene()
        r.upload_scene(scene)
        before = len(rec.headers)
        assert r.sync_transforms(scene) is True
        assert len(rec.headers) == before, "an unchanged scene costs no traffic"

    def test_a_moved_node_is_sent_once(self):
        r, rec = _renderer()
        scene = self._scene()
        r.upload_scene(scene)
        cube = scene.find("cube")
        cube.position = np.array([1.0, 2.0, -3.0])
        assert r.sync_transforms(scene) is True
        assert rec.headers[-1]["op"] == "transforms"
        sent = {n["name"]: n for n in rec.headers[-1]["nodes"]}
        assert sent["cube"]["position"] == [1.0, 2.0, -3.0]
        count = len(rec.headers)
        r.sync_transforms(scene)
        assert len(rec.headers) == count

    def test_a_rotation_change_is_sent(self):
        r, rec = _renderer()
        scene = self._scene()
        r.upload_scene(scene)
        scene.find("cube").rotate_by(Quaternion.from_axis_angle(Vec3(0, 1, 0), 0.5))
        r.sync_transforms(scene)
        assert rec.headers[-1]["op"] == "transforms"

    def test_a_visibility_change_is_sent(self):
        r, rec = _renderer()
        scene = self._scene()
        r.upload_scene(scene)
        scene.find("cube").visible = False
        r.sync_transforms(scene)
        (cube,) = [n for n in rec.headers[-1]["nodes"] if n["name"] == "cube"]
        assert cube["visible"] is False

    def test_nodes_without_geometry_are_not_sent(self):
        r, rec = _renderer()
        scene = self._scene()
        scene.add(Node("marker"))          # an empty placeholder
        r.upload_scene(scene)
        names = [n["name"] for n in BlenderRenderer._transforms_payload(scene)]
        assert "marker" not in names
        assert set(names) == {"cube", "ball"}

        # Moving only an empty changes nothing the add-on can draw, so it must
        # not cost a round trip either.
        scene.find("marker").position = np.array([0.0, 1.0, 0.0])
        count = len(rec.headers)
        r.sync_transforms(scene)
        assert len(rec.headers) == count

    def test_an_older_addon_is_not_retried_every_frame(self):
        r, rec = _renderer()
        scene = self._scene()
        r.upload_scene(scene)
        r._recv = lambda: ({"ok": False, "error": "unknown op 'transforms'"}, b"")
        scene.find("cube").position = np.array([1.0, 0.0, 0.0])
        assert r.sync_transforms(scene) is False
        assert r._transforms_supported is False
        after = len(rec.headers)
        scene.find("cube").position = np.array([2.0, 0.0, 0.0])
        assert r.sync_transforms(scene) is False
        assert len(rec.headers) == after, "no round trip once the op is unsupported"

    def test_each_animation_step_sends_a_new_payload(self):
        """Animation must not freeze between uploads (measured on the live GUI:
        every step changed the frame, and returning to t=0 restored it exactly).
        """
        r, rec = _renderer()
        scene = Scene("s")
        node = scene.add(Node("spinner", geometry=BoxGeometry((0.5, 0.06, 0.06))))
        node.animation = lambda n, t: setattr(
            n, "rotation", Quaternion.from_axis_angle(Vec3(0, 1, 0), t * 1.1))
        r.upload_scene(scene)

        positions = []
        for _ in range(3):
            scene.update(0.5)
            assert r.sync_transforms(scene) is True
            (sent,) = [n for n in rec.headers[-1]["nodes"]
                       if n["name"] == "spinner"]
            positions.append(tuple(sent["rotation_wxyz"]))

        assert rec.headers[-1]["op"] == "transforms"
        assert len(set(positions)) == 3, "every step must reach the wire"
        assert positions[-1][0] < positions[0][0], "the yaw keeps advancing"

    def test_render_eye_syncs_before_rendering(self):
        r, rec = _renderer()
        scene = self._scene()
        r.upload_scene(scene)
        scene.find("cube").position = np.array([0.5, 0.0, -2.0])
        eye = _eye()
        r.render_eye(RenderRequest(scene=scene, eye=eye))
        ops = [h["op"] for h in rec.headers]
        assert "transforms" in ops
        assert ops[-1] == "render"
        assert ops.index("transforms") < ops.index("render")
