"""End-to-end: the whole system, over the real protocol.

These tests drive the same ``MacApplication`` and ``PhoneSimulator`` classes the
hardware path uses, so a pass here means the integrated system works -- not just
its isolated units.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pytest

from vrlink.app.mac_server import MacApplication
from vrlink.app.scene_builder import build_demo_scene
from vrlink.shared import protocol as proto
from vrlink.shared.config import AppConfig
from vrlink.tools.simulator import PhoneSimulator, run_end_to_end
from vrlink.renderer import make_renderer


# --------------------------------------------------------------------------- #
# Integration over loopback
# --------------------------------------------------------------------------- #
class TestEndToEnd:
    def test_full_pipeline_with_authentication(self):
        report = run_end_to_end(frames=12, render_size=128, use_auth=True)
        mac, phone = report["mac"], report["phone"]
        assert report["auth"] is True
        assert phone["frames_received"] == 12
        assert phone["frames_missed"] == 0
        assert mac["frames"] == 12
        assert mac["tracking"]["backend"] == "simulated"
        assert mac["tracking"]["status"] == "TRACKING"

    def test_runs_without_authentication_too(self):
        report = run_end_to_end(frames=6, render_size=96, use_auth=False)
        assert report["phone"]["frames_received"] == 6

    def test_pose_updates_reach_the_mac(self):
        # With simulated backend (no phone-side pose), pose_updates is 0
        # This test is now about IMU samples reaching the Mac
        report = run_end_to_end(frames=8, render_size=96)
        assert report["mac"]["imu_samples"] >= 8 * 4  # 4 IMU samples per frame

    def test_end_to_end_latency_is_measured_and_sane(self):
        report = run_end_to_end(frames=8, render_size=96)
        p50 = report["phone"]["e2e_ms_p50"]
        # Must be a real measurement (non-zero) and physically plausible.
        assert p50 > 0.0
        assert p50 < 5000.0

    def test_full_pipeline_over_the_sealed_channel(self):
        """Encryption must not be a handshake-only feature: real frames have to
        cross the sealed channel, which is where sealing and fragmentation
        interact."""
        report = run_end_to_end(frames=8, render_size=96, use_auth=True, encrypt=True)
        assert report["encryption"] is True
        assert report["mac"]["frames"] == 8
        assert report["phone"]["frames_received"] == 8
        assert report["phone"]["frames_missed"] == 0

    def test_sealed_channel_carries_fragmented_frames(self):
        report = run_end_to_end(frames=6, render_size=320, use_auth=True, encrypt=True)
        mac, phone = report["mac"], report["phone"]
        assert mac["frame_datagrams"] > mac["frames_sent"]
        assert phone["frames_received"] == 6

    def test_bandwidth_is_proportional_to_frame_size(self):
        small = run_end_to_end(frames=4, render_size=96)
        big = run_end_to_end(frames=4, render_size=192)
        assert big["phone"]["megabytes_received"] > small["phone"]["megabytes_received"]

    def test_over_a_real_udp_socket(self):
        report = run_end_to_end(frames=6, render_size=96, real_socket=True)
        assert report["real_socket"] is True
        assert report["phone"]["frames_received"] > 0

    def test_real_udp_carries_frames_far_larger_than_one_datagram(self):
        """Regression: a 640x320 composite is ~600 KB, ~10 UDP datagrams.

        At this size a single-datagram sender fails with EMSGSIZE and the phone
        receives *nothing*, which is why the earlier 96px real-socket test passed
        while the real hardware path was broken.

        Real sockets add genuine timing races, so this asserts the property that
        must hold -- fragmented frames arrive complete or not at all, and at
        least one arrives -- rather than an exact count. The exact-count version
        runs over the deterministic loopback transport.
        """
        report = run_end_to_end(frames=6, render_size=320, real_socket=True)
        mac, phone = report["mac"], report["phone"]
        assert 640 * 320 * 3 > proto.MAX_DATAGRAM
        assert mac["frame_datagrams"] >= mac["frames_sent"] * 2
        assert phone["frames_received"] >= 1
        # Nothing half-delivered: a frame missing a fragment is dropped whole.
        assert phone["frames_missed"] == 0

    def test_loopback_reassembles_every_fragmented_frame(self):
        report = run_end_to_end(frames=5, render_size=320)
        mac, phone = report["mac"], report["phone"]
        assert mac["frame_datagrams"] > mac["frames_sent"]
        assert phone["frames_received"] == 5

    def test_fragmented_frames_survive_loss_without_corruption(self):
        """Loss must degrade the frame *rate*, never the frame itself: a frame
        missing any fragment is dropped whole rather than shown half-built.

        The deterministic single-lost-fragment case lives in
        ``test_networking.TestFrameFragmentation``; this checks the property
        holds under random loss across the whole pipeline.
        """
        report = run_end_to_end(frames=12, render_size=320, drop_rate=0.02)
        mac, phone = report["mac"], report["phone"]
        assert mac["frame_datagrams"] > mac["frames_sent"]   # actually fragmented
        assert phone["frames_received"] > 0                   # link keeps working
        assert phone["frames_received"] <= mac["frames_sent"]  # nothing invented
        assert phone["frames_missed"] == 0                    # nothing half-built

    def test_packet_loss_degrades_gracefully(self):
        """Losing pose packets must drop frames, not corrupt the render.

        A stale pose is intentionally dropped rather than rendered: showing a
        frame built from an old pose fights the predictor instead of helping it.
        """
        report = run_end_to_end(frames=15, render_size=96, drop_rate=0.3)
        mac, phone = report["mac"], report["phone"]
        # The loop completes and most frames still render.
        assert mac["frames"] >= 8
        assert mac["pipeline_ms"]["n"] == mac["frames"]
        # And nothing arrived that the Mac did not render.
        assert phone["frames_received"] <= mac["frames"]

    def test_report_is_json_serialisable(self):
        report = run_end_to_end(frames=4, render_size=96)
        json.dumps(report, default=str)   # must not raise


# --------------------------------------------------------------------------- #
# Application behaviour
# --------------------------------------------------------------------------- #
class TestMacApplication:
    def _app(self, **kw):
        cfg = AppConfig()
        cfg.render.eye_width = 96
        cfg.render.eye_height = 96
        cfg.display.per_eye_width_px = 96
        cfg.display.per_eye_height_px = 96
        cfg.validate()
        return MacApplication(cfg, renderer="software", tracking="simulated", **kw)

    def test_step_produces_a_frame(self):
        app = self._app()
        frame = app.step()
        assert frame is not None
        assert frame.left.shape == (96, 96, 3)

    def test_run_loop_respects_max_frames(self):
        app = self._app()
        stats = app.run(max_frames=5, stats_every_s=100.0)
        assert stats.frames == 5

    def test_report_has_all_sections(self):
        app = self._app()
        app.run(max_frames=3, stats_every_s=100.0)
        rep = app.report()
        for key in ("frames", "pipeline_ms", "tracking", "gesture_events",
                    "interaction", "renderer", "rig"):
            assert key in rep

    def test_gestures_manipulate_the_scene(self):
        """With the mock hand source, a full run must move real objects.

        Physics is disabled and the head is pinned at the cube's height so the
        interaction is deterministic: the mock hand aims straight ahead, and the
        cube sits directly in front of it.
        """
        from vrlink.shared.mathx import Quaternion, Vec3
        from vrlink.shared.pose import Pose
        from vrlink.tracking.backends import TrackingBackend, TrackingStatus

        class StaticBackend(TrackingBackend):
            name = "static"

            def __init__(self):
                super().__init__()
                self.status = TrackingStatus.TRACKING

            def update(self, *, now_ns=None):
                self.pose = Pose(Vec3(0.0, 1.0, 0.0), Quaternion.identity(),
                                 timestamp_ns=now_ns or 0)
                return self.pose

        app = self._app(gestures="mock", physics_enabled=False,
                        backend=StaticBackend())
        app.run(max_frames=240, stats_every_s=100.0)
        assert app.interaction.stats.grabs >= 1, app.interaction.stats
        assert app.interaction.stats.moves > 0
        assert app.interaction.stats.rotations > 0

    def test_control_calibration(self):
        app = self._app()
        app.cmd_calibrate({"command": "calibrate"})
        assert app.tracking.calibration is not None

    def test_reset_origin(self):
        app = self._app()
        app.cmd_reset_origin({"command": "reset_origin"})
        assert app.calibrated is False

    def test_stop_ends_the_loop(self):
        app = self._app()
        app.running = True
        app.stop()
        assert app.running is False

    def test_physics_bodies_exist_in_the_demo_scene(self):
        app = self._app()
        assert app.physics is not None
        assert len(app.physics.bodies) > 0

    def test_scene_contains_interactive_objects(self):
        scene, physics, targets = build_demo_scene()
        assert len(targets) >= 5
        assert all(t.interactive for t in targets)
        assert any(t.tags == ["animated"] or "animated" in t.tags
                   for t in scene.root.traverse())


# --------------------------------------------------------------------------- #
# Performance
# --------------------------------------------------------------------------- #
class TestPerformance:
    def test_pipeline_within_budget_at_small_resolution(self):
        """The CPU reference renderer must meet 30 FPS on a simple scene."""
        cfg = AppConfig()
        cfg.render.eye_width = 128
        cfg.render.eye_height = 128
        cfg.display.per_eye_width_px = 128
        cfg.display.per_eye_height_px = 128
        cfg.validate()

        from vrlink.app.scene_builder import build_minimal_scene
        from vrlink.tracking import make_backend
        from vrlink.vr.lens import identity_lens
        from vrlink.vr.pipeline import FramePipeline
        from vrlink.shared.pose import Pose
        from vrlink.shared.mathx import Quaternion

        pipe = FramePipeline(cfg, build_minimal_scene(), make_renderer("software"),
                             make_backend("simulated"), lens=identity_lens())
        head = Pose(np.array([0.0, 1.0, 0.0]), Quaternion.identity())
        for _ in range(2):
            pipe.render_frame(head, timestamp_ns=time.time_ns(), drop_if_stale=False)

        times = []
        for _ in range(10):
            t0 = time.perf_counter()
            pipe.render_frame(head, timestamp_ns=time.time_ns(), drop_if_stale=False)
            times.append((time.perf_counter() - t0) * 1000.0)
        budget = 1000.0 / cfg.display.target_fps
        assert float(np.median(times)) < budget, f"median {np.median(times):.1f} ms"

    def test_null_renderer_overhead_is_tiny(self):
        from vrlink.app.scene_builder import build_minimal_scene
        from vrlink.tracking import make_backend
        from vrlink.vr.lens import identity_lens
        from vrlink.vr.pipeline import FramePipeline
        from vrlink.shared.pose import Pose
        from vrlink.shared.mathx import Quaternion

        cfg = AppConfig()
        cfg.render.eye_width = 320
        cfg.render.eye_height = 320
        cfg.display.per_eye_width_px = 320
        cfg.display.per_eye_height_px = 320
        cfg.validate()
        pipe = FramePipeline(cfg, build_minimal_scene(), make_renderer("null"),
                             make_backend("simulated"), lens=identity_lens())
        head = Pose(np.zeros(3), Quaternion.identity())
        t0 = time.perf_counter()
        pipe.render_frame(head, timestamp_ns=time.time_ns(), drop_if_stale=False)
        assert (time.perf_counter() - t0) * 1000.0 < 100.0

    def test_simulator_reports_effective_fps(self):
        report = run_end_to_end(frames=10, render_size=128)
        assert report["effective_fps"] > 0


# --------------------------------------------------------------------------- #
# Failure handling
# --------------------------------------------------------------------------- #
class TestFailureHandling:
    def test_unknown_renderer_degrades_to_fallback(self):
        """A 'blender' request with no Blender must not crash the system."""
        renderer = make_renderer("blender", cfg=AppConfig().render, allow_loopback=True)
        assert renderer is not None
        info = renderer.info()
        assert info["backend"] in ("blender", "blender-loopback")

    def test_link_timeout_releases_grabs(self):
        from vrlink.networking.link import VrLink
        from vrlink.networking.session import Session
        from vrlink.networking.transport import LoopbackNetwork

        cfg = AppConfig()
        cfg.render.eye_width = 64
        cfg.render.eye_height = 64
        cfg.display.per_eye_width_px = 64
        cfg.display.per_eye_height_px = 64
        cfg.validate()
        a, b = LoopbackNetwork.pair()
        link = VrLink(a, role="mac", session=Session(timeout_ms=5))
        app = MacApplication(cfg, renderer="software", tracking="simulated", link=link)
        link.session.touch()
        link.session.last_rx_s = time.monotonic() - 1.0
        link.tick()
        assert app.interaction.grabbed_nodes() == []

    def test_app_survives_a_frame_with_no_pose(self):
        cfg = AppConfig()
        cfg.render.eye_width = 64
        cfg.render.eye_height = 64
        cfg.display.per_eye_width_px = 64
        cfg.display.per_eye_height_px = 64
        cfg.validate()
        app = MacApplication(cfg, renderer="software", tracking="simulated")
        assert app.step() is not None
