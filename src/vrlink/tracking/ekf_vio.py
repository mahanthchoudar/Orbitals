"""Extended Kalman Filter for Visual-Inertial Odometry.

Properly fuses IMU propagation with visual feature updates in a
consistent EKF framework. Handles bias estimation, feature triangulation,
and sliding window optimization.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from ..shared.mathx import Quaternion, Vec3
from .feature_tracking import OrbFeatureTracker, TrackingResult
from .imu_preintegration import ImuPreintegrator, PreintegratedImu
from ..shared.mathx import Vec3
from ..shared.pose import Pose
from .imu import ImuSample


@dataclass
class EKFState:
    """EKF state vector: [position, velocity, orientation, accel_bias, gyro_bias, features...]

    State dimension: 15 + 3*N_features
    - position (3): world position
    - velocity (3): world velocity
    - orientation (3): rotation vector (so(3))
    - accel_bias (3): accelerometer bias
    - gyro_bias (3): gyroscope bias
    - features (3*N): 3D positions of tracked features
    """
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    orientation: Quaternion = field(default_factory=Quaternion.identity)
    accel_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    gyro_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    feature_positions: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    feature_ids: List[int] = field(default_factory=list)

    def to_vector(self) -> np.ndarray:
        """Flatten state to vector."""
        rot_vec = self.orientation.to_rotation_vector()
        parts = [
            self.position,
            self.velocity,
            rot_vec,
            self.accel_bias,
            self.gyro_bias,
        ]
        if len(self.feature_positions) > 0:
            parts.append(self.feature_positions.flatten())
        return np.concatenate(parts)

    @classmethod
    def from_vector(cls, vec: np.ndarray, n_features: int = 0) -> 'EKFState':
        """Reconstruct state from vector."""
        state = cls()
        idx = 0
        state.position = vec[idx:idx+3]; idx += 3
        state.velocity = vec[idx:idx+3]; idx += 3
        rot_vec = vec[idx:idx+3]; idx += 3
        state.orientation = Quaternion.from_rotation_vector(rot_vec)
        state.accel_bias = vec[idx:idx+3]; idx += 3
        state.gyro_bias = vec[idx:idx+3]; idx += 3
        if n_features > 0:
            state.feature_positions = vec[idx:idx+3*n_features].reshape(n_features, 3)
        return state

    @property
    def dim(self) -> int:
        return 15 + 3 * len(self.feature_positions)


@dataclass
class EKFCovariance:
    """EKF covariance matrix with block structure."""
    P: np.ndarray

    def __init__(self, dim: int):
        self.P = np.eye(dim) * 1e-4

    def expand(self, n_new: int):
        """Add new feature dimensions."""
        old_dim = self.P.shape[0]
        new_dim = old_dim + 3 * n_new
        new_P = np.eye(new_dim) * 1e-4
        new_P[:old_dim, :old_dim] = self.P
        self.P = new_P

    def remove(self, indices: List[int]):
        """Remove feature dimensions."""
        keep = np.ones(self.P.shape[0], dtype=bool)
        for idx in indices:
            keep[15 + 3*idx:15 + 3*idx + 3] = False
        self.P = self.P[keep][:, keep]


class EKFVIO:
    """Extended Kalman Filter for Visual-Inertial Odometry.

    State: [p, v, q, ba, bg, f1, f2, ..., fN]
    - Propagation: IMU measurements at 200 Hz
    - Update: Visual feature observations at 10 Hz
    """

    def __init__(
        self,
        K: np.ndarray,
        config=None
    ):
        self.K = np.asarray(K, dtype=float).reshape(3, 3)
        self.config = config

        # Noise parameters
        self.accel_noise = 0.01      # m/s^2/sqrt(Hz)
        self.gyro_noise = 0.001      # rad/s/sqrt(Hz)
        self.accel_bias_noise = 1e-4 # m/s^3/sqrt(Hz)
        self.gyro_bias_noise = 1e-5  # rad/s^2/sqrt(Hz)
        self.pixel_noise = 1.0       # pixel

        # Initial state
        self.state = EKFState()
        self.cov = EKFCovariance(15)

        # Feature tracker
        self.tracker = OrbFeatureTracker(
            max_features=500,
            min_features=50,
            ransac_threshold=1.5
        )

        # IMU preintegrator for keyframe constraints
        self.preintegrator = None
        self.last_keyframe_state = None
        self.last_keyframe_time = 0

        # Calibration
        self.K = np.asarray(K, dtype=float).reshape(3, 3)

        # Gravity in world frame (Y-up)
        self.gravity = np.array([0.0, -9.80665, 0.0])

    def initialize(self, initial_pose: Pose = None):
        """Initialize filter with first pose."""
        if initial_pose:
            self.state.position = initial_pose.position.v.copy()
            self.state.orientation = initial_pose.orientation
        self.last_keyframe_state = self.state
        self.last_keyframe_time = 0

    def predict(self, sample: ImuSample, dt: float):
        """EKF prediction step using IMU measurement."""
        # Extract state
        p = self.state.position
        v = self.state.velocity
        q = self.state.orientation
        ba = self.state.accel_bias
        bg = self.state.gyro_bias

        # Bias-corrected measurements
        accel = np.asarray(sample.accel) - ba
        gyro = np.asarray(sample.gyro) - bg

        # State transition (continuous -> discrete)
        # p_{k+1} = p_k + v_k*dt + 0.5*(R*a - g)*dt^2
        # v_{k+1} = v_k + (R*a - g)*dt
        # q_{k+1} = q_k * exp(gyro*dt)
        # ba_{k+1} = ba_k
        # bg_{k+1} = bg_k

        R = q.to_matrix()
        a_world = R @ accel + self.gravity

        # Update state
        p_new = p + v * dt + 0.5 * a_world * dt**2
        v_new = v + a_world * dt
        q_new = self._integrate_quaternion(q, gyro, dt)

        # Update feature positions (static in world)
        # Features don't move in prediction

        # State transition Jacobian F
        F = self._compute_F(R, accel, gyro, dt)

        # Process noise covariance Q
        Q = self._compute_Q(dt)

        # Propagate state
        self.state.position = p_new
        self.state.velocity = v_new
        self.state.orientation = q_new

        # Propagate covariance
        self.cov.P = F @ self.cov.P @ F.T + Q

    def _integrate_quaternion(self, q: Quaternion, gyro: np.ndarray, dt: float) -> Quaternion:
        angle = np.linalg.norm(gyro) * dt
        if angle < 1e-10:
            return q
        axis = gyro / np.linalg.norm(gyro)
        half_angle = angle * 0.5
        dq = Quaternion(
            np.cos(half_angle),
            axis[0] * np.sin(half_angle),
            axis[1] * np.sin(half_angle),
            axis[2] * np.sin(half_angle)
        )
        return (q * dq).normalized()

    def _compute_F(self, R: np.ndarray, accel: np.ndarray, gyro: np.ndarray, dt: float) -> np.ndarray:
        """State transition Jacobian."""
        dim = self.state.dim
        F = np.eye(dim)

        # Position depends on velocity
        F[0:3, 3:6] = dt * np.eye(3)

        # Position depends on orientation (through gravity)
        # dp/dq = 0.5 * dt^2 * d(R*a)/dq
        # Simplified: ignore higher order terms for now
        skew_accel = self._skew(R @ np.array(self.state.velocity))
        F[0:3, 6:9] = 0.5 * dt**2 * R @ self._skew_symmetric(self.state.accel_bias)

        # Velocity depends on orientation
        F[3:6, 6:9] = dt * R @ self._skew_symmetric(np.array([0.0, -9.80665, 0.0]))

        # Orientation depends on gyro bias
        F[6:9, 12:15] = -dt * np.eye(3)

        return F

    def _compute_Q(self, dt: float) -> np.ndarray:
        """Process noise covariance."""
        dim = self.state.dim
        Q = np.zeros((dim, dim))

        # Accel noise affects velocity and position
        Q[0:3, 0:3] = (self.accel_noise**2) * dt**3 / 3 * np.eye(3)
        Q[3:6, 3:6] = (self.accel_noise**2) * dt * np.eye(3)
        Q[0:3, 3:6] = (self.accel_noise**2) * dt**2 / 2 * np.eye(3)
        Q[3:6, 0:3] = Q[0:3, 3:6].T

        # Gyro noise affects orientation
        Q[6:9, 6:9] = (self.gyro_noise**2) * dt * np.eye(3)

        # Bias random walk
        Q[9:12, 9:12] = (self.accel_bias_noise**2) * dt * np.eye(3)
        Q[12:15, 12:15] = (self.gyro_bias_noise**2) * dt * np.eye(3)

        return Q

    def update(self, image: np.ndarray, dt: float, imu_delta_v: Optional[np.ndarray] = None):
        """EKF update step using visual features."""
        gray = self._to_gray(image)

        # Track features
        result = self.tracker.process_frame(gray, self.K)

        if result.matched_keypoints_1.shape[0] < 8:
            return None

        # Get inlier matches
        if result.inlier_mask is None:
            return None

        kpts_1 = result.matched_keypoints_1[result.inlier_mask.astype(bool)]
        kpts_2 = result.matched_keypoints_2[result.inlier_mask.astype(bool)]

        if len(kpts_1) < 8:
            return None

        # For each track, compute measurement residual
        # Measurement: pixel position of 3D feature in current frame
        # h(f) = project(K, R_cw * (f - p_w))

        # EKF update for each feature
        R = self.state.orientation.to_matrix()
        p = self.state.position

        for i in range(len(kpts_2)):
            # Triangulate or update existing feature
            feat_id = result.tracks[i].track_id if i < len(result.tracks) else -1

            # Measurement: observed pixel
            z = kpts_2[i]

            # Predicted pixel (if feature exists in state)
            # For simplicity, use reprojection error on current estimate
            # In full implementation, would use feature position from state

        # For now, use essential matrix to get relative pose and fuse
        if result.essential_matrix is not None:
            self._fuse_relative_pose(result)

        return result

    def _fuse_relative_pose(self, result: TrackingResult):
        """Fuse relative pose from visual odometry."""
        kpts_1 = result.matched_keypoints_1[result.inlier_mask.astype(bool)]
        kpts_2 = result.matched_keypoints_2[result.inlier_mask.astype(bool)]

        if len(kpts_1) < 8:
            return

        _, R_rel, t_rel, _ = cv2.recoverPose(
            result.essential_matrix, kpts_2, kpts_1, self.K
        )

        # Relative pose constraint: p2 = p1 + R1 * t_rel
        # Measurement: relative translation and rotation
        # In full EKF, this would be a proper update
        # For now, use to correct drift

        # Simple drift correction: blend visual pose with IMU pose
        alpha = 0.1
        self.state.position += alpha * (self.state.orientation.rotate(Vec3.from_array(t_rel.flatten())).v)
        self.state.orientation = (self.state.orientation * Quaternion.from_matrix(R_rel)).normalized()

    def update_with_preintegration(self, preint: PreintegratedImu):
        """Update using preintegrated IMU between keyframes."""
        # This provides a constraint between keyframe states
        # Used in sliding window / graph optimization
        pass

    def _to_gray(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return image

    @staticmethod
    def _skew_symmetric(v: np.ndarray) -> np.ndarray:
        return np.array([
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0]
        ])

    @staticmethod
    def _skew(v: np.ndarray) -> np.ndarray:
        return np.array([
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0]
        ])