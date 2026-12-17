"""The frame pipeline: pose in, stereo frame out, latency measured at every hop.

This is the module the whole project exists to make work. The order of
operations is chosen for latency, not elegance:

1. **Predict** the head pose to the *display* time, not the sample time. This
   removes the sensor->display delay from the perceived motion.
2. **Render** both eyes (backend-agnostic).
3. **Warp** for the lens (barrel + chromatic), cached per eye size.
4. **Lay out** side-by-side for the phone.
5. **Record** a per-stage timing so "where did the milliseconds go" has an
   answer instead of a guess.

Stale frames are dropped rather than queued: in VR a late frame is worse than a
missing one, because it fights the prediction instead of confirming it.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from ..renderer.base import RenderRequest, Renderer
from ..shared.config import AppConfig
from ..shared.logging_setup import LatencyHistogram, get_logger
from ..shared.pose import Pose
from ..spatial.scene import Scene
from ..tracking.predictor import PosePredictor
from ..tracking.backends import TrackingBackend
from .lens import LensModel, StereoWarper
from .stereo import StereoFrame, StereoRig

log = get_logger("vr.pipeline")


@dataclass
class StageTimings:
    """Milliseconds per stage for the most recent frame."""

    predict_ms: float = 0.0
    render_left_ms: float = 0.0
    render_right_ms: float = 0.0
    warp_ms: float = 0.0
    composite_ms: float = 0.0
    total_ms: float = 0.0
    pose_age_ms: float = 0.0
    prediction_horizon_ms: float = 0.0
    renderer: str = "software"

    def as_dict(self) -> Dict[str, float]:
        return {
            "predict": round(self.predict_ms, 3),
            "render_left": round(self.render_left_ms, 3),
            "render_right": round(self.render_right_ms, 3),
            "warp": round(self.warp_ms, 3),
            "composite": round(self.composite_ms, 3),
            "total": round(self.total_ms, 3),
            "pose_age": round(self.pose_age_ms, 3),
            "horizon": round(self.prediction_horizon_ms, 3),
        }


@dataclass
class PipelineStats:
    frames_rendered: int = 0
    frames_dropped: int = 0
    last_frame_ms: float = 0.0
    frame_time: LatencyHistogram = field(default_factory=LatencyHistogram)
    stage_total: LatencyHistogram = field(default_factory=LatencyHistogram)

    def report(self) -> dict:
        return {
            "frames_rendered": self.frames_rendered,
            "frames_dropped": self.frames_dropped,
            "frame_ms": self.frame_time.stats(),
            "pipeline_ms": self.stage_total.stats(),
        }


class FramePipeline:
    """Ties tracking + scene + renderer + stereo optics into one frame loop."""

    def __init__(self, cfg: AppConfig, scene: Scene, renderer: Renderer,
                 tracking: TrackingBackend,
                 lens: Optional[LensModel] = None,
                 predictor: Optional[PosePredictor] = None):
        self.cfg = cfg
        self.scene = scene
        self.renderer = renderer
        self.tracking = tracking
        self.rig = StereoRig(cfg.display, near=cfg.render.near_clip, far=cfg.render.far_clip)
        self.rig.validate()
        model = lens or LensModel(cfg.display.lens_distortion_k[0],
                                  cfg.display.lens_distortion_k[1],
                                  cfg.display.chromatic_aberration)
        self.warpers = {
            "left": StereoWarper(cfg.render.eye_width, cfg.render.eye_height, model),
            "right": StereoWarper(cfg.render.eye_width, cfg.render.eye_height, model),
        }
        self.predictor = predictor or PosePredictor(cfg.tracking.prediction_horizon_ms)
        #: Two warps, two cores. The lens warp is pure numpy, which releases the
        #: GIL, so warping the eyes concurrently is worth ~1.75x on this machine
        #: (measured 25.4 -> 14.6 ms). Created only when warping is enabled, so a
        #: pipeline with an identity lens never starts a thread.
        self._warp_pool: Optional[ThreadPoolExecutor] = None
        self.stats = PipelineStats()
        self.last_timings = StageTimings()
        self.frame_id = 0
        self.last_head_pose = Pose()
        self.on_frame: Optional[Callable[[StereoFrame], None]] = None

    # -- helpers -------------------------------------------------------- #
    def _warp_pair(self, left: np.ndarray, right: np.ndarray):
        """Warp both eyes, concurrently when correction is actually enabled."""
        left_warper, right_warper = self.warpers["left"], self.warpers["right"]
        if not (left_warper.enabled and right_warper.enabled):
            return left_warper.process(left), right_warper.process(right)
        if self._warp_pool is None:
            self._warp_pool = ThreadPoolExecutor(max_workers=2,
                                                 thread_name_prefix="vrlink-warp")
        left_future = self._warp_pool.submit(left_warper.process, left)
        right_future = self._warp_pool.submit(right_warper.process, right)
        return left_future.result(), right_future.result()

    def close(self) -> None:
        """Release the warp threads (safe to call more than once)."""
        if self._warp_pool is not None:
            self._warp_pool.shutdown(wait=True)
            self._warp_pool = None

    def _target_time_ns(self, now_ns: int) -> int:
        """When this frame must appear on the panel.

        One display period of prediction is added on top of the render time, so
        the pose we render matches when the pixels are actually lit.
        """
        period_ns = int(1e9 / max(1, self.cfg.display.target_fps))
        return now_ns + period_ns

    def update_head_pose(self, pose: Pose) -> None:
        self.last_head_pose = pose

    # -- main loop ------------------------------------------------------ #
    def render_frame(self, pose: Pose, *, timestamp_ns: Optional[int] = None,
                     drop_if_stale: bool = True,
                     background_image=None) -> Optional[StereoFrame]:
        now_ns = time.time_ns() if timestamp_ns is None else timestamp_ns
        t_start = time.perf_counter()

        # --- 1. predict -------------------------------------------------
        pose_age_ms = 0.0
        if pose.timestamp_ns:
            pose_age_ms = (now_ns - pose.timestamp_ns) / 1e6
            if drop_if_stale and pose_age_ms > self.cfg.render.drop_stale_ms:
                self.stats.frames_dropped += 1
                log.debug("dropping stale frame (pose age %.1f ms)", pose_age_ms)
                return None
        t0 = time.perf_counter()
        target_ns = self._target_time_ns(now_ns)
        self.predictor.update(pose)
        predicted = self.predictor.predict(target_ns) or pose
        timings = StageTimings(
            predict_ms=(time.perf_counter() - t0) * 1000.0,
            pose_age_ms=pose_age_ms,
            prediction_horizon_ms=max(0.0, (target_ns - pose.timestamp_ns) / 1e6)
            if pose.timestamp_ns else 0.0,
            renderer=self.renderer.name,
        )
        self.update_head_pose(pose)

        # --- 2. render both eyes ---------------------------------------
        self.renderer.begin_frame(self.frame_id)
        left_view, right_view = self.rig.views(predicted)

        t0 = time.perf_counter()
        left = self.renderer.render_eye(RenderRequest(
            self.scene, left_view, self.cfg.render.background, self.frame_id, now_ns,
            background_image=background_image))
        timings.render_left_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        right = self.renderer.render_eye(RenderRequest(
            self.scene, right_view, self.cfg.render.background, self.frame_id, now_ns,
            background_image=background_image))
        timings.render_right_ms = (time.perf_counter() - t0) * 1000.0
        self.renderer.end_frame()

        # --- 3. lens warp ----------------------------------------------
        t0 = time.perf_counter()
        left, right = self._warp_pair(left, right)
        timings.warp_ms = (time.perf_counter() - t0) * 1000.0

        # --- 4. compose ------------------------------------------------
        t0 = time.perf_counter()
        frame = StereoFrame(left, right, now_ns, self.rig.layout,
                            self.cfg.display.panel_width_px,
                            self.cfg.display.panel_height_px)
        timings.composite_ms = (time.perf_counter() - t0) * 1000.0

        timings.total_ms = (time.perf_counter() - t_start) * 1000.0
        self.last_timings = timings
        self.stats.frames_rendered += 1
        self.stats.last_frame_ms = timings.total_ms
        self.stats.frame_time.add(timings.total_ms)
        self.stats.stage_total.add(timings.total_ms)

        if self.on_frame is not None:
            self.on_frame(frame)
        self.frame_id += 1
        return frame

    # -- diagnostics ---------------------------------------------------- #
    def report(self) -> dict:
        r = self.stats.report()
        r["last_stages"] = self.last_timings.as_dict()
        r["renderer"] = self.renderer.info()
        r["rig"] = self.rig.describe()
        r["budget_ms"] = round(1000.0 / max(1, self.cfg.display.target_fps), 2)
        r["within_budget"] = self.last_timings.total_ms <= (1000.0 / self.cfg.display.target_fps)
        return r
