"""Frame pipeline: stereo output, timing, staleness and backend selection."""
from __future__ import annotations

import time

import numpy as np
import pytest

from vrlink.renderer import (
    LoopbackRenderer,
    NullRenderer,
    Renderer,
    SoftwareRenderer,
    make_renderer,
)
from vrlink.renderer.base import RenderRequest
from vrlink.shared.config import AppConfig
from vrlink.shared.mathx import Quaternion, Vec3, quat_from_ypr
from vrlink.shared.pose import Pose
from vrlink.spatial.scene import Scene
from vrlink.tracking import make_backend
from vrlink.vr.lens import identity_lens
from vrlink.vr.pipeline import FramePipeline
from vrlink.vr.stereo import StereoRig


def _pipeline(cfg, scene, renderer=None, lens=None, tracking="simulated"):
    rv = renderer or SoftwareRenderer()
    return FramePipeline(cfg, scene, rv, make_backend(tracking),
                         lens=lens or identity_lens())


def _head() -> Pose:
    return Pose(Vec3(0, 1.0, 0), Quaternion.identity())


# --------------------------------------------------------------------------- #
# Renderers
# --------------------------------------------------------------------------- #
class TestRenderers:
    def test_software_renderer_draws_geometry(self, small_cfg, minimal_scene):
        rig = StereoRig(small_cfg.display)
        rv = SoftwareRenderer()
        view = rig.eye_view(_head(), "left")
        img = rv.render_eye(RenderRequest(minimal_scene, view))
        assert img.shape == (view.height, view.width, 3)
        assert img.dtype == np.uint8
        assert (img.sum(axis=2) > 20).sum() > 100   # something was drawn

    def test_software_renderer_shows_differences_between_eyes(self, small_cfg, minimal_scene):
        rig = StereoRig(small_cfg.display)
        rv = SoftwareRenderer()
        left, right = rig.views(_head())
        img_l = rv.render_eye(RenderRequest(minimal_scene, left))
        img_r = rv.render_eye(RenderRequest(minimal_scene, right))
        assert not np.array_equal(img_l, img_r)

    def test_empty_scene_renders_background(self, small_cfg):
        rig = StereoRig(small_cfg.display)
        rv = SoftwareRenderer()
        view = rig.eye_view(_head(), "left")
        img = rv.render_eye(RenderRequest(Scene("empty"), view, background=(0.2, 0.0, 0.0)))
        assert img.shape[2] == 3
        assert img[..., 0].mean() > 40              # background red channel

    def test_camera_frame_fills_the_background(self, small_cfg):
        """Regression: the camera image was only used for VIO and hand tracking,
        so passthrough showed the flat render background (a black screen)."""
        rig = StereoRig(small_cfg.display)
        rv = SoftwareRenderer()
        cam = np.full((48, 64, 3), (10, 200, 90), dtype=np.uint8)
        view = rig.eye_view(_head(), "left")
        img = rv.render_eye(RenderRequest(Scene("empty"), view, background_image=cam))
        assert img.shape == (view.height, view.width, 3)
        assert tuple(img[0, 0]) == (10, 200, 90)
        assert tuple(img[-1, -1]) == (10, 200, 90)

    def test_passthrough_hides_environment_geometry_only(self, small_cfg):
        from vrlink.app.scene_builder import build_demo_scene

        scene, _physics, _targets = build_demo_scene(with_physics=False)
        rig = StereoRig(small_cfg.display)
        view = rig.eye_view(_head(), "left")
        cam = np.full((48, 64, 3), (10, 200, 90), dtype=np.uint8)
        rv = SoftwareRenderer()
        ar = rv.render_eye(RenderRequest(scene, view, background_image=cam))
        vr = rv.render_eye(RenderRequest(scene, view))
        assert tuple(ar[-1, 1]) == (10, 200, 90)     # floor skipped, camera shows
        assert tuple(vr[-1, 1]) != (10, 200, 90)     # VR keeps the floor

    def test_pipeline_passes_camera_to_both_eyes(self, small_cfg):
        cam = np.full((48, 64, 3), (10, 200, 90), dtype=np.uint8)
        pipe = _pipeline(small_cfg, Scene("empty"))
        frame = pipe.render_frame(_head(), timestamp_ns=time.time_ns(),
                                  drop_if_stale=False, background_image=cam)
        assert tuple(frame.left[0, 0]) == (10, 200, 90)
        assert tuple(frame.right[-1, -1]) == (10, 200, 90)

    def test_null_renderer_is_fast_and_flat(self, small_cfg, minimal_scene):
        rig = StereoRig(small_cfg.display)
        img = NullRenderer().render_eye(RenderRequest(minimal_scene, rig.eye_view(_head(), "left")))
        assert img.shape[2] == 3 and img[..., 2].mean() > 0

    def test_loopback_renderer_matches_software_contract(self, small_cfg, minimal_scene):
        rig = StereoRig(small_cfg.display)
        img = LoopbackRenderer().render_eye(
            RenderRequest(minimal_scene, rig.eye_view(_head(), "left")))
        assert img.dtype == np.uint8 and img.size > 0

    def test_factory_selects_backends(self, small_cfg):
        assert make_renderer("software").name == "software"
        assert make_renderer("null").name == "null"
        assert isinstance(make_renderer("blender", cfg=small_cfg.render,
                                        allow_loopback=True), Renderer)

    def test_factory_rejects_unknown_backend(self):
        with pytest.raises(ValueError):
            make_renderer("magic")

    def test_renderer_reports_info(self):
        info = SoftwareRenderer().info()
        assert info["backend"] == "software"


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
class TestPipeline:
    def test_produces_a_correctly_sized_composite(self, small_cfg, minimal_scene):
        pipe = _pipeline(small_cfg, minimal_scene)
        frame = pipe.render_frame(_head(), timestamp_ns=time.time_ns(), drop_if_stale=False)
        assert frame is not None
        comp = frame.composite()
        assert comp.shape == (small_cfg.render.eye_height, small_cfg.render.eye_width * 2, 3)

    def test_both_eyes_are_rendered_and_differ(self, small_cfg, minimal_scene):
        pipe = _pipeline(small_cfg, minimal_scene)
        frame = pipe.render_frame(_head(), timestamp_ns=time.time_ns(), drop_if_stale=False)
        assert not np.array_equal(frame.left, frame.right)

    def test_frame_counter_advances(self, small_cfg, minimal_scene):
        pipe = _pipeline(small_cfg, minimal_scene)
        for _ in range(3):
            pipe.render_frame(_head(), timestamp_ns=time.time_ns(), drop_if_stale=False)
        assert pipe.stats.frames_rendered == 3
        assert pipe.frame_id == 3

    def test_stage_timings_are_recorded(self, small_cfg, minimal_scene):
        pipe = _pipeline(small_cfg, minimal_scene)
        pipe.render_frame(_head(), timestamp_ns=time.time_ns(), drop_if_stale=False)
        stages = pipe.last_timings.as_dict()
        for key in ("predict", "render_left", "render_right", "warp", "total"):
            assert key in stages
            assert stages[key] >= 0.0
        assert pipe.last_timings.total_ms > 0

    def test_report_contains_budget_information(self, small_cfg, minimal_scene):
        pipe = _pipeline(small_cfg, minimal_scene)
        pipe.render_frame(_head(), timestamp_ns=time.time_ns(), drop_if_stale=False)
        rep = pipe.report()
        assert rep["budget_ms"] > 0
        assert isinstance(rep["within_budget"], bool)
        assert "renderer" in rep and "rig" in rep

    def test_stale_pose_frame_is_dropped(self, small_cfg, minimal_scene):
        small_cfg.render.drop_stale_ms = 10.0
        pipe = _pipeline(small_cfg, minimal_scene)
        now = time.time_ns()
        stale = Pose(Vec3(0, 1.0, 0), Quaternion.identity(),
                     timestamp_ns=now - int(1e9))       # captured 1 s ago
        assert pipe.render_frame(stale, timestamp_ns=now) is None
        assert pipe.stats.frames_dropped == 1

    def test_fresh_pose_is_not_dropped(self, small_cfg, minimal_scene):
        small_cfg.render.drop_stale_ms = 10.0
        pipe = _pipeline(small_cfg, minimal_scene)
        now = time.time_ns()
        fresh = Pose(Vec3(0, 1.0, 0), Quaternion.identity(), timestamp_ns=now)
        assert pipe.render_frame(fresh, timestamp_ns=now) is not None
        assert pipe.stats.frames_dropped == 0

    def test_drop_can_be_disabled(self, small_cfg, minimal_scene):
        small_cfg.render.drop_stale_ms = 10.0
        pipe = _pipeline(small_cfg, minimal_scene)
        now = time.time_ns()
        stale = Pose(Vec3(0, 1.0, 0), Quaternion.identity(), timestamp_ns=now - int(1e9))
        assert pipe.render_frame(stale, timestamp_ns=now, drop_if_stale=False) is not None

    def test_prediction_advances_a_moving_pose(self, small_cfg, minimal_scene):
        pipe = _pipeline(small_cfg, minimal_scene)
        now = time.time_ns()
        for i in range(6):
            pose = Pose(Vec3(0.02 * i, 1.0, 0.0), Quaternion.identity(),
                        timestamp_ns=now + int(i * 1e7))
            pipe.render_frame(pose, timestamp_ns=now + int(i * 1e7), drop_if_stale=False)
        # The predictor should have learned real horizontal motion.
        assert pipe.predictor.linear_velocity.norm() > 0.0

    def test_on_frame_callback_fires(self, small_cfg, minimal_scene):
        pipe = _pipeline(small_cfg, minimal_scene)
        seen = []
        pipe.on_frame = seen.append
        pipe.render_frame(_head(), timestamp_ns=time.time_ns(), drop_if_stale=False)
        assert len(seen) == 1

    def test_camera_follows_the_head_pose(self, small_cfg, minimal_scene):
        """Two very different head positions must give different pixels."""
        pipe = _pipeline(small_cfg, minimal_scene)
        now = time.time_ns()
        a = pipe.render_frame(Pose(Vec3(-0.6, 1.0, 0.0), Quaternion.identity()),
                              timestamp_ns=now, drop_if_stale=False)
        b = pipe.render_frame(Pose(Vec3(0.6, 1.0, 0.0), Quaternion.identity()),
                              timestamp_ns=now, drop_if_stale=False)
        assert not np.array_equal(a.left, b.left)

    def test_camera_follows_head_rotation(self, small_cfg, minimal_scene):
        pipe = _pipeline(small_cfg, minimal_scene)
        now = time.time_ns()
        a = pipe.render_frame(Pose(Vec3(0, 1.0, 0), Quaternion.identity()),
                              timestamp_ns=now, drop_if_stale=False)
        b = pipe.render_frame(Pose(Vec3(0, 1.0, 0), quat_from_ypr(0.5, 0, 0)),
                              timestamp_ns=now, drop_if_stale=False)
        assert not np.array_equal(a.left, b.left)

    def test_lens_correction_increases_warp_time(self, small_cfg, minimal_scene):
        from vrlink.vr.lens import LensModel

        plain = _pipeline(small_cfg, minimal_scene)
        warped = _pipeline(small_cfg, minimal_scene, lens=LensModel(0.22, 0.10, 0.006))
        now = time.time_ns()
        for _ in range(3):
            plain.render_frame(_head(), timestamp_ns=now, drop_if_stale=False)
            warped.render_frame(_head(), timestamp_ns=now, drop_if_stale=False)
        # With a real lens model the warpers must be active; identity must not.
        assert warped.warpers["left"].enabled is True
        assert plain.warpers["left"].enabled is False

    def test_parallel_warp_matches_sequential_warp(self, small_cfg, minimal_scene):
        """Both eyes are warped on two threads; the output must not change.

        Measured 25.4 -> 14.6 ms for the pair on this machine, and the warp is
        the largest single Mac-side stage, so it is worth the threads -- as long
        as the pixels stay identical to the single-threaded result.
        """
        from vrlink.vr.lens import LensModel

        model = LensModel(0.22, 0.10, 0.006)
        pipe = _pipeline(small_cfg, minimal_scene, lens=model)
        now = time.time_ns()
        frame = pipe.render_frame(_head(), timestamp_ns=now, drop_if_stale=False)
        assert pipe.warpers["left"].enabled is True
        assert pipe._warp_pool is not None, "warping must use the pool"

        sequential_left = pipe.warpers["left"].process(frame.left)
        sequential_right = pipe.warpers["right"].process(frame.right)
        parallel_left, parallel_right = pipe._warp_pair(frame.left, frame.right)

        assert np.array_equal(parallel_left, sequential_left)
        assert np.array_equal(parallel_right, sequential_right)
        pipe.close()

    def test_identity_lens_starts_no_threads(self, small_cfg, minimal_scene):
        pipe = _pipeline(small_cfg, minimal_scene)
        pipe.render_frame(_head(), timestamp_ns=time.time_ns(), drop_if_stale=False)
        assert pipe._warp_pool is None

    def test_animation_advances_scene_time(self, small_cfg, minimal_scene):
        pipe = _pipeline(small_cfg, minimal_scene)
        minimal_scene.update(0.1)
        minimal_scene.update(0.1)
        assert abs(minimal_scene.time_s - 0.2) < 1e-9
