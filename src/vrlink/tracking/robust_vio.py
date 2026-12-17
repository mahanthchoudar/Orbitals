"""Unified robust VIO backend integrating all components.

Combines:
- ORB features + LK optical flow tracking
- EKF visual-inertial fusion
- IMU preintegration for keyframe constraints
- Keyframe SLAM with sliding window optimization
"""
from __future__ import annotations

import numpy as np
import cv2
from typing import Optional, List

from .tracking_config import get_config
from .image_preprocessing import ImagePreprocessor, ImagePreprocessingConfig
from .backends import TrackingBackend, TrackingStatus, TrackingStats, make_backend
from .imu import ImuIntegrator, ImuSample
from .vio import MonocularVO
from .ekf_vio import EKFVIO
from .keyframe_slam import SLAMVIOBackend
from .feature_tracking import OrbFeatureTracker, TrackingResult
from .imu_preintegration import ImuPreintegrator
from ..shared.mathx import Quaternion, Vec3, quat_from_ypr
from ..shared.pose import Pose
from ..shared.config import TrackingConfig
from .calibration import Calibration


class RobustVIOBackend(TrackingBackend):
    """Unified robust VIO backend with multiple tracking modes."""

    name = "robust_vio"

    def __init__(
        self,
        K: np.ndarray,
        cfg=None,
        predictor=None,
        mode: str = "ekf_slam",  # "ekf", "slam", "ekf_slam", "feature"
        preprocessing_config: Optional[ImagePreprocessingConfig] = None
    ):
        super().__init__()
        cfg = cfg or get_config()
        self.mode = mode
        self.config = cfg

        # Image preprocessing
        self._preprocessing_config = preprocessing_config or get_config().preprocessing
        self._preprocessor = ImagePreprocessor(self._preprocessing_config)
        self._preprocessing_enabled = True

        # Choose backend based on mode
        if mode == "slam":
            self.backend = SLAMVIOBackend(K, cfg)
        elif mode == "ekf":
            self.backend = EKFVIO(K, cfg)
        elif mode == "feature":
            self.tracker = OrbFeatureTracker()
            self.vo = MonocularVO(K, cfg=cfg)
            self.integrator = ImuIntegrator(
                kp=cfg.ahrs_kp,
                ki=cfg.ahrs_ki,
                sample_hz=cfg.imu_rate_hz,
                zero_velocity_update=cfg.zero_velocity_update,
                accel_reject_g=cfg.accel_reject_g,
                use_magnetometer=cfg.use_magnetometer,
            )
            self._anchor_offset = np.zeros(3)
            self._imu_velocity = np.zeros(3)
            self._velocity_at_last_frame = np.zeros(3)
            self._last_t_ns = None
        else:  # "ekf_slam" - default: EKF + SLAM
            self.backend = SLAMVIOBackend(K, cfg)

        self._imu_velocity = np.zeros(3)
        self._velocity_at_last_frame = np.zeros(3)
        self._last_t_ns = None

    def on_imu(self, sample: ImuSample) -> None:
        if self.mode in ("ekf", "slam", "ekf_slam"):
            self.backend.process_imu(sample)
        else:
            q, pos, vel = self.integrator.update(sample)
            self._imu_velocity = vel
            self.pose = Pose(Vec3.from_array(pos - self._anchor_offset), q)
            self.pose.timestamp_ns = sample.t_ns
            self.stats.last_update_ns = sample.t_ns
            self.stats.frames += 1
            if self.status in (TrackingStatus.INITIALIZING, TrackingStatus.LOST):
                self.status = TrackingStatus.TRACKING

    def on_camera(self, image: np.ndarray, dt: float, header: Optional[dict] = None) -> None:
        # Apply image preprocessing
        if self._preprocessing_enabled and self._preprocessor is not None:
            image = self._preprocessor.process(image)

        if self.mode in ("ekf", "slam", "ekf_slam"):
            # Extract IMU delta_v for scale
            delta_v = self._imu_velocity - self._velocity_at_last_frame
            self._velocity_at_last_frame = np.array(self._imu_velocity, dtype=float).copy()

            if self.mode == "slam":
                pose = self.backend.process_frame(image, dt, delta_v, timestamp_ns=0)
                if pose is not None:
                    self.pose = pose
                    self.status = TrackingStatus.TRACKING
            else:
                self.backend.update(image, dt, delta_v)
                self.pose = Pose(
                    self.backend.ekf.state.position,
                    self.backend.ekf.state.orientation,
                    timestamp_ns=0
                )
                if self.status in (TrackingStatus.INITIALIZING, TrackingStatus.LOST):
                    self.status = TrackingStatus.TRACKING
        else:
            # Feature-based tracking mode
            self._process_feature_mode(image, dt)

    def _process_feature_mode(self, image: np.ndarray, dt: float):
        """Legacy feature-based tracking mode."""
        # Derive intrinsics
        h, w = image.shape[:2]
        f = 0.5 * w / np.tan(np.radians(60.0) * 0.5)
        K = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])
        if not np.allclose(self.vo.K, K, rtol=0.01):
            self.vo.K = K

        delta_v = self._imu_velocity - self._velocity_at_last_frame
        self._velocity_at_last_frame = np.array(self._imu_velocity, dtype=float).copy()

        # Process with feature tracker
        gray = self._to_gray(image)
        result = self.tracker.process_frame(gray, self.vo.K)

        if result.matched_keypoints_1.shape[0] < 8:
            self.stats.lost_frames += 1
            if self.tracker.lost_frames >= 10:
                self.status = TrackingStatus.LOST
            return

        self.status = TrackingStatus.TRACKING

        # Recover pose from essential matrix
        if result.essential_matrix is not None and result.inlier_mask is not None:
            kpts_1 = result.matched_keypoints_1[result.inlier_mask.astype(bool)]
            kpts_2 = result.matched_keypoints_2[result.inlier_mask.astype(bool)]

            f = 0.5 * 640 / np.tan(np.radians(60.0) * 0.5)
            K = np.array([[f, 0.0, 320.0], [0.0, f, 240.0], [0.0, 0.0, 1.0]])

            _, R, t, _ = cv2.recoverPose(
                result.essential_matrix, kpts_2, kpts_1, K
            )

            # Scale from IMU
            scale = 0.0
            if self._imu_velocity is not None and dt > 1e-6:
                scale = float(np.linalg.norm(delta_v)) * dt
            if scale <= 1e-6:
                scale = 0.5 * dt

            t = t.flatten() * scale

            # Update pose
            self.orientation = self.orientation @ R.T
            self.position += self.orientation @ (-R.T @ t)

    def _to_gray(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return image

    def update(self, *, now_ns: Optional[int] = None) -> Pose:
        if self.mode in ("ekf", "slam", "ekf_slam"):
            return self.calibration.apply(self.backend.get_current_pose())
        else:
            return self.calibration.apply(self.pose)

    def set_calibration(self, calib: Calibration) -> None:
        self.calibration = calib

    def reset(self):
        super().reset()
        if self.mode in ("ekf", "slam", "ekf_slam"):
            self.backend.ekf.state = self.backend.ekf.state.__class__()
        else:
            self.tracker.reset()
            self.vo.reset()
            self.integrator.reset()

    def set_mode(self, mode: str):
        """Change tracking mode at runtime."""
        self.mode = mode

    def set_preprocessing_config(self, config: ImagePreprocessingConfig):
        self._preprocessing_config = config
        self._preprocessor.update_config(config)

    def enable_preprocessing(self, enabled: bool = True):
        self._preprocessing_enabled = enabled

    def get_preprocessing_config(self) -> ImagePreprocessingConfig:
        return self._preprocessing_config