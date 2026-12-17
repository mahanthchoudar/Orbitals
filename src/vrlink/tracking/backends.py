"""Tracking backends: interchangeable 6DoF sources behind one interface.

The rest of the system never knows *how* the pose was produced, which is what
lets Mac-side VIO and the simulator be swapped at runtime and lets
AR/VFX reuse the same pipeline later.

* :class:`MacVIOBackend`   - camera + IMU streamed to the Mac; VIO runs here.
* :class:`SimulatedBackend`- synthetic ground-truth trajectory + noise, so the
  whole system is testable with no phone at all.

Note: ARCore backend has been removed. 6DoF tracking is now exclusively
Mac-side via visual-inertial odometry (VIO).
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

import numpy as np

from ..shared.mathx import Quaternion, Vec3, quat_from_ypr
from ..shared.pose import Pose
from .calibration import Calibration
from .imu import ImuIntegrator, ImuSample
from .vio import MonocularVO
from .tracking_config import get_config
from .image_preprocessing import ImagePreprocessor, ImagePreprocessingConfig


class TrackingStatus(IntEnum):
    INITIALIZING = 0
    TRACKING = 1
    PAUSED = 2
    LOST = 3
    RELOCALIZING = 4


@dataclass
class TrackingStats:
    frames: int = 0
    lost_frames: int = 0
    relocalizations: int = 0
    position_jumps: int = 0
    last_update_ns: int = 0
    update_rate_hz: float = 0.0
    source: str = "none"


class TrackingBackend(ABC):
    """Common contract for every 6DoF source."""

    name = "base"

    def __init__(self):
        self.pose = Pose()
        self.status = TrackingStatus.INITIALIZING
        self.stats = TrackingStats(source=self.name)
        self.calibration = Calibration()

    # -- inputs (only the relevant ones are called per source) --------- #
    def on_imu(self, sample: ImuSample) -> None:  # pragma: no cover - default no-op
        pass

    def on_camera(self, image: np.ndarray, dt: float, header: Optional[dict] = None) -> None:  # pragma: no cover
        pass

    def on_pose_packet(self, payload: dict) -> None:  # pragma: no cover
        pass

    # -- output --------------------------------------------------------- #
    @abstractmethod
    def update(self, *, now_ns: Optional[int] = None) -> Pose:
        """Return the current calibrated 6DoF pose."""

    def set_calibration(self, calib: Calibration) -> None:
        self.calibration = calib

    def reset(self) -> None:  # pragma: no cover - optional
        pass


# --------------------------------------------------------------------------- #
# Mac-side VIO backend
# --------------------------------------------------------------------------- #
class MacVIOBackend(TrackingBackend):
    """Fuses phone IMU + camera on the Mac.

    Loosely-coupled design: the IMU integrator provides a high-rate, smooth
    pose; every visual update anchors it and removes the accumulating drift by
    shifting the integrator's position onto the visual estimate. Orientation
    stays IMU-driven (fast, low-jitter) with gravity correction.

    Note: Pose prediction is handled by FramePipeline, not here.
    """

    name = "mac_vio"

    def __init__(self, K: np.ndarray, cfg=None, predictor: Optional[PosePredictor] = None,
                 preprocessing_config: Optional[ImagePreprocessingConfig] = None):
        super().__init__()
        cfg = cfg or _default_tracking_config()
        self.integrator = ImuIntegrator(
            kp=cfg.ahrs_kp,
            ki=cfg.ahrs_ki,
            sample_hz=cfg.imu_rate_hz,
            zero_velocity_update=cfg.zero_velocity_update,
            accel_reject_g=cfg.accel_reject_g,
            use_magnetometer=cfg.use_magnetometer,
            bias_kp=getattr(cfg, 'bias_kp', 0.001),
        )
        self.vo = MonocularVO(
            K,
            min_features=cfg.vio_min_features,
            ransac_iterations=cfg.vio_ransac_iterations,
            threshold_px=cfg.vio_ransac_threshold_px,
        )
        self._anchor_offset = np.zeros(3)
        self._imu_velocity = np.zeros(3)
        self._velocity_at_last_frame = np.zeros(3)
        self._last_t_ns: Optional[int] = None

        # Image preprocessing
        self._preprocessing_config = preprocessing_config or get_config().preprocessing
        self._preprocessor = ImagePreprocessor(self._preprocessing_config)
        self._preprocessing_enabled = True

    def on_imu(self, sample: ImuSample) -> None:
        q, pos, vel = self.integrator.update(sample)
        self._imu_velocity = vel
        self.pose = Pose(Vec3.from_array(pos - self._anchor_offset), q)
        self.pose.timestamp_ns = sample.t_ns
        self.stats.last_update_ns = sample.t_ns
        self.stats.frames += 1
        if self.status in (TrackingStatus.INITIALIZING, TrackingStatus.LOST):
            self.status = TrackingStatus.TRACKING

    def on_camera(self, image: np.ndarray, dt: float, header: Optional[dict] = None) -> None:
        # Derive intrinsics from actual image dimensions
        h, w = image.shape[:2]
        # Compute focal length from assumed FoV and actual width
        f = 0.5 * w / math.tan(math.radians(60.0) * 0.5)
        K = np.array([[f, 0.0, w / 2.0],
                      [0.0, f, h / 2.0],
                      [0.0, 0.0, 1.0]])

        # Update VO intrinsics if they differ from expected
        if not np.allclose(self.vo.K, K, rtol=0.01):
            self.vo.K = K

        # Apply image preprocessing for better feature detection
        if self._preprocessing_enabled and self._preprocessor is not None:
            image = self._preprocessor.process(image)

        # delta-v over the frame interval -> metric scale for the VO step
        delta_v = self._imu_velocity - self._velocity_at_last_frame
        self._velocity_at_last_frame = np.array(self._imu_velocity, dtype=float).copy()

        result = self.vo.process_frame(image, dt, imu_delta_v=delta_v)
        if result is None:
            self.stats.lost_frames += 1
            if self.vo.lost_frames >= 10:
                self.status = TrackingStatus.LOST
            return

        self.status = TrackingStatus.TRACKING
        # Anchor the dead-reckoned integrator onto the visual estimate.
        visual = self.vo.position
        imu_pos = self.integrator.position
        new_offset = imu_pos - visual
        # Slew the correction instead of snapping it (avoids visible jerks).
        self._anchor_offset = 0.25 * new_offset + 0.75 * self._anchor_offset
        self.pose = Pose(Vec3.from_array(imu_pos - self._anchor_offset),
                         self.integrator.ahrs.q)

    def update(self, *, now_ns: Optional[int] = None) -> Pose:
        # Prediction is done by FramePipeline.render_frame, not here.
        # Return the current calibrated pose.
        return self.calibration.apply(self.pose)

    def set_preprocessing_config(self, config: ImagePreprocessingConfig) -> None:
        """Update image preprocessing configuration at runtime."""
        self._preprocessing_config = config
        self._preprocessor.update_config(config)

    def enable_preprocessing(self, enabled: bool = True) -> None:
        """Enable or disable image preprocessing."""
        self._preprocessing_enabled = enabled

    def get_preprocessing_config(self) -> ImagePreprocessingConfig:
        """Get current preprocessing configuration."""
        return self._preprocessing_config


def _default_tracking_config():
    from ..shared.config import TrackingConfig

    return TrackingConfig()


# --------------------------------------------------------------------------- #
# Simulator backend
# --------------------------------------------------------------------------- #
class SimulatedBackend(TrackingBackend):
    """Ground-truth trajectory + realistic sensor noise, for tests and demos.

    Generates a smooth 6DoF path (position, rotation) and can inject drift,
    jitter, dropped tracking and sudden relocalisation jumps so every failure
    path in the rest of the system is exercised without hardware.
    """

    name = "simulated"

    def __init__(self, noise_pos_m: float = 0.004, noise_rot_deg: float = 0.15,
                 drift_m_per_s: float = 0.0, seed: int = 7,
                 relocalize_every_s: float = 0.0):
        super().__init__()
        self.noise_pos = noise_pos_m
        self.noise_rot = math.radians(noise_rot_deg)
        self.drift = drift_m_per_s
        self.rng = np.random.default_rng(seed)
        self.start_ns: Optional[int] = None
        self.relocalize_every_s = relocalize_every_s
        self._last_reloc = 0.0
        self.status = TrackingStatus.TRACKING

    def ground_truth(self, t: float) -> Pose:
        """A slow orbit + look-around so 6DoF is obvious when watching."""
        pos = np.array([
            0.35 * math.sin(0.6 * t),
            0.12 * math.sin(1.1 * t + 0.5),
            0.5 * math.cos(0.6 * t) - 0.5,
        ])
        yaw = math.sin(0.4 * t) * 0.6
        pitch = math.sin(0.9 * t) * 0.25
        roll = math.sin(0.7 * t + 1.0) * 0.15
        q = quat_from_ypr(yaw, pitch, roll)  # Y-up world: yaw about Y
        return Pose(Vec3.from_array(pos), q, "ground_truth")

    def update(self, *, now_ns: Optional[int] = None) -> Pose:
        if now_ns is None:
            now_ns = 0
        if self.start_ns is None:
            self.start_ns = now_ns
        t = (now_ns - self.start_ns) / 1e9
        gt = self.ground_truth(t)

        # Measurement noise
        p = gt.position.v + self.rng.normal(0, self.noise_pos, 3)
        p = p + np.array([0.0, 0.0, self.drift]) * t
        axis = self.rng.normal(0, 1, 3)
        axis = axis / (np.linalg.norm(axis) + 1e-9)
        dq = Quaternion.from_axis_angle(Vec3.from_array(axis), self.rng.normal(0, self.noise_rot))
        q = (gt.orientation * dq).normalized()

        self.pose = Pose(Vec3.from_array(p), q, "vr_world", int(now_ns),
                         confidence=0.9)
        self.stats.frames += 1
        self.stats.last_update_ns = int(now_ns)

        if self.relocalize_every_s > 0 and t - self._last_reloc > self.relocalize_every_s:
            self._last_reloc = t
            self.stats.relocalizations += 1
            self.calibration.origin = self.pose.copy()
        return self.calibration.apply(self.pose)


def make_backend(name: str, *, K: Optional[np.ndarray] = None, cfg=None,
                 simulator_kwargs: Optional[dict] = None) -> TrackingBackend:
    """Factory used by the app and the CLI ``--tracking`` flag.

    Note: 'arcore' option has been removed. 6DoF tracking is now exclusively
    Mac-side via VIO when a camera is available.
    """
    cfg = cfg or _default_tracking_config()
    name = (name or "auto").lower()
    if name in ("auto", "mac_vio", "vio", "arcore"):
        # arcore is mapped to mac_vio since ARCore is no longer used
        # K will be derived from actual camera dimensions at runtime
        k = K if K is not None else default_intrinsics(640, 480)
        return MacVIOBackend(k, cfg)
    if name == "phone_vio":
        # Phone-side lightweight VIO
        k = K if K is not None else default_intrinsics(640, 480)
        return PhoneVIOBackend(k, cfg)
    if name in ("sim", "simulated"):
        return SimulatedBackend(**(simulator_kwargs or {}))
    if name == "imu_only":
        # Explicitly *not* 6DoF; only for diagnostics, never the default.
        k = K if K is not None else default_intrinsics(640, 480)
        return MacVIOBackend(k, cfg)
    raise ValueError(f"unknown tracking backend {name!r}")


def default_intrinsics(width: int, height: int, fov_deg: float = 60.0) -> np.ndarray:
    """A reasonable pinhole ``K`` for the Galaxy M06 rear camera at ``width``."""
    f = 0.5 * width / math.tan(math.radians(fov_deg) * 0.5)
    return np.array([[f, 0.0, width / 2.0],
                     [0.0, f, height / 2.0],
                     [0.0, 0.0, 1.0]])
    """A reasonable pinhole ``K`` for the Galaxy M06 rear camera at ``width``."""
    f = 0.5 * width / math.tan(math.radians(fov_deg) * 0.5)
    return np.array([[f, 0.0, width / 2.0],
                     [0.0, f, height / 2.0],
                     [0.0, 0.0, 1.0]])


# --------------------------------------------------------------------------- #
# Phone-side lightweight VIO backend
# --------------------------------------------------------------------------- #
class PhoneVIOBackend(TrackingBackend):
    """Lightweight phone-side VIO using ORB features + LK optical flow + IMU fusion.

    The phone computes its own 6DoF pose using lightweight visual-inertial odometry.
    Only pose data (wXYZ quaternion + XYZ position) is transmitted to the Mac.
    This avoids sending heavy camera frames to the Mac for VIO processing.
    """

    name = "phone_vio"

    def __init__(self, K: np.ndarray, cfg=None, predictor: Optional[PosePredictor] = None,
                 preprocessing_config: Optional[ImagePreprocessingConfig] = None):
        super().__init__()
        cfg = cfg or _default_tracking_config()

        # IMU integrator with gyro bias estimation
        self.integrator = ImuIntegrator(
            kp=cfg.ahrs_kp,
            ki=cfg.ahrs_ki,
            sample_hz=cfg.imu_rate_hz,
            zero_velocity_update=cfg.zero_velocity_update,
            accel_reject_g=cfg.accel_reject_g,
            use_magnetometer=cfg.use_magnetometer,
            bias_kp=getattr(cfg, 'bias_kp', 0.001),
        )

        # Lightweight ORB feature tracker with LK optical flow
        self.tracker = OrbFeatureTracker(
            max_features=cfg.vio_min_features * 4,  # More features for phone-side
            min_features=cfg.vio_min_features,
            fast_threshold=20,
            ransac_threshold=cfg.vio_ransac_threshold_px,
        )

        # Visual odometry for metric scale
        self.vo = MonocularVO(
            K,
            min_features=cfg.vio_min_features,
            ransac_iterations=cfg.vio_ransac_iterations,
            threshold_px=cfg.vio_ransac_threshold_px,
        )

        self._anchor_offset = np.zeros(3)
        self._imu_velocity = np.zeros(3)
        self._velocity_at_last_frame = np.zeros(3)
        self._last_t_ns: Optional[int] = None
        self._last_image: Optional[np.ndarray] = None
        self._last_kpts: Optional[np.ndarray] = None
        self._last_descriptors: Optional[np.ndarray] = None

        # Image preprocessing
        self._preprocessing_config = preprocessing_config or get_config().preprocessing
        self._preprocessor = ImagePreprocessor(self._preprocessing_config)
        self._preprocessing_enabled = True

        # Pose state
        self._position = np.zeros(3)
        self._orientation = Quaternion.identity()
        self._velocity = np.zeros(3)
        self._angular_velocity = np.zeros(3)

    def on_imu(self, sample: ImuSample) -> None:
        """Process IMU sample for high-rate pose propagation."""
        q, pos, vel = self.integrator.update(sample)
        self._imu_velocity = vel
        self._orientation = q
        self._position = pos - self._anchor_offset
        self._velocity = vel

        # Update pose
        self.pose = Pose(Vec3.from_array(self._position), q)
        self.pose.timestamp_ns = sample.t_ns
        self.stats.last_update_ns = sample.t_ns
        self.stats.frames += 1

        if self.status in (TrackingStatus.INITIALIZING, TrackingStatus.LOST):
            self.status = TrackingStatus.TRACKING

    def on_camera(self, image: np.ndarray, dt: float, header: Optional[dict] = None) -> None:
        """Process camera frame for visual odometry."""
        # Derive intrinsics from actual image dimensions
        h, w = image.shape[:2]
        f = 0.5 * w / math.tan(math.radians(60.0) * 0.5)
        K = np.array([[f, 0.0, w / 2.0],
                      [0.0, f, h / 2.0],
                      [0.0, 0.0, 1.0]])

        # Update VO intrinsics if they differ from expected
        if not np.allclose(self.vo.K, K, rtol=0.01):
            self.vo.K = K
            self.tracker.orb.setMaxFeatures(500)

        # Apply image preprocessing for better feature detection
        if self._preprocessing_enabled and self._preprocessor is not None:
            image = self._preprocessor.process(image)

        # delta-v over the frame interval -> metric scale for the VO step
        delta_v = self._imu_velocity - self._velocity_at_last_frame
        self._velocity_at_last_frame = np.array(self._imu_velocity, dtype=float).copy()

        # Process frame with ORB + LK tracker
        result = self.tracker.process_frame(image, dt)
        self._last_image = image.copy() if image is not None else None

        # Also run MonocularVO for metric scale recovery
        vo_result = self.vo.process_frame(image, dt, imu_delta_v=delta_v)

        if result.matched_keypoints_1.shape[0] < 8 or vo_result is None:
            self.stats.lost_frames += 1
            if self.tracker.lost_frames >= 10:
                self.status = TrackingStatus.LOST
            return

        self.status = TrackingStatus.TRACKING

        # Fuse visual odometry with IMU
        if vo_result is not None:
            # Anchor the dead-reckoned integrator onto the visual estimate.
            visual = self.vo.position
            imu_pos = self.integrator.position
            new_offset = imu_pos - visual
            # Slew the correction instead of snapping it (avoids visible jerks).
            self._anchor_offset = 0.25 * new_offset + 0.75 * self._anchor_offset
            self._position = imu_pos - self._anchor_offset
            self._orientation = self.integrator.ahrs.q
        else:
            # No visual update, use IMU only
            q, pos, vel = self.integrator.update(ImuSample(
                int(time.time_ns()),
                np.array([0.0, 9.80665, 0.0]),
                np.zeros(3)
            ))
            self._orientation = q
            self._position = pos - self._anchor_offset

        self.pose = Pose(Vec3.from_array(self._position), self._orientation)
        self.pose.timestamp_ns = int(time.time_ns())

    def update(self, *, now_ns: Optional[int] = None) -> Pose:
        # Prediction is done by FramePipeline.render_frame, not here.
        # Return the current calibrated pose.
        return self.calibration.apply(self.pose)

    def set_preprocessing_config(self, config: ImagePreprocessingConfig) -> None:
        """Update image preprocessing configuration at runtime."""
        self._preprocessing_config = config
        self._preprocessor.update_config(config)

    def enable_preprocessing(self, enabled: bool = True) -> None:
        """Enable or disable image preprocessing."""
        self._preprocessing_enabled = enabled

    def get_preprocessing_config(self) -> ImagePreprocessingConfig:
        """Get current preprocessing configuration."""
        return self._preprocessing_config


def default_intrinsics(width: int, height: int, fov_deg: float = 60.0) -> np.ndarray:
    """A reasonable pinhole ``K`` for the Galaxy M06 rear camera at ``width``."""
    f = 0.5 * width / math.tan(math.radians(fov_deg) * 0.5)
    return np.array([[f, 0.0, width / 2.0],
                     [0.0, f, height / 2.0],
                     [0.0, 0.0, 1.0]])
