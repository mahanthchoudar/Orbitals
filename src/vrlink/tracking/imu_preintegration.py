"""IMU Preintegration for visual-inertial odometry.

Preintegrates IMU measurements between keyframes to provide relative pose
constraints with proper uncertainty propagation. Essential for consistent
visual-inertial fusion in EKF/graph optimization.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional

from .imu import ImuSample
from ..shared.mathx import Quaternion, Vec3


@dataclass
class PreintegratedImu:
    """Preintegrated IMU measurements between two keyframes.

    Follows the formulation from Forster et al. "IMU Preintegration on
    Manifold for Efficient Visual-Inertial Maximum-a-Posteriori Estimation"
    """
    # Time interval
    dt: float = 0.0

    # Preintegrated measurements
    delta_p: np.ndarray = field(default_factory=lambda: np.zeros(3))  # Δp
    delta_v: np.ndarray = field(default_factory=lambda: np.zeros(3))  # Δv
    delta_q: Quaternion = field(default_factory=Quaternion.identity)  # Δq

    # Jacobians w.r.t. bias
    J_p_bg: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    J_v_bg: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    J_q_bg: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))

    # Covariance of preintegrated measurements
    covariance: np.ndarray = field(default_factory=lambda: np.eye(9) * 1e-6)

    # Bias at start of preintegration
    bias_accel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    bias_gyro: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def reset(self):
        self.dt = 0.0
        self.delta_p[:] = 0.0
        self.delta_v[:] = 0.0
        self.delta_q = Quaternion.identity()
        self.J_p_bg[:] = 0.0
        self.J_v_bg[:] = 0.0
        self.J_q_bg[:] = 0.0
        self.covariance[:] = np.eye(9) * 1e-6


class ImuPreintegrator:
    """Preintegrates IMU measurements between keyframes.

    Accumulates IMU measurements with proper uncertainty propagation
    and bias correction. Used to create relative pose constraints
    between keyframes for EKF/graph-based VIO.
    """

    # Noise parameters (tuned for typical phone IMU)
    ACCEL_NOISE = 0.01       # m/s^2 / sqrt(Hz)
    GYRO_NOISE = 0.001       # rad/s / sqrt(Hz)
    ACCEL_BIAS_NOISE = 0.0001  # m/s^3 / sqrt(Hz)
    GYRO_BIAS_NOISE = 0.00001  # rad/s^2 / sqrt(Hz)

    def __init__(self, bias_accel: np.ndarray = None, bias_gyro: np.ndarray = None):
        self.bias_accel = bias_accel if bias_accel is not None else np.zeros(3)
        self.bias_gyro = bias_gyro if bias_gyro is not None else np.zeros(3)

        self.preint = PreintegratedImu(
            bias_accel=self.bias_accel.copy(),
            bias_gyro=self.bias_gyro.copy()
        )

        self._last_sample: Optional[ImuSample] = None

    def add_sample(self, sample: ImuSample) -> None:
        """Add an IMU sample to the preintegration."""
        if self._last_sample is None:
            self._last_sample = sample
            return

        dt = (sample.t_ns - self._last_sample.t_ns) / 1e9
        if dt <= 0 or dt > 0.1:
            self._last_sample = sample
            return

        self.preint.dt += dt

        # Get measurements (bias-corrected)
        accel = np.asarray(sample.accel, dtype=float).reshape(3) - self.bias_accel
        gyro = np.asarray(sample.gyro, dtype=float).reshape(3) - self.bias_gyro

        # Integrate rotation first (quaternion)
        delta_q = self._integrate_rotation(gyro, dt)
        self.preint.delta_q = (self.preint.delta_q * delta_q).normalized()

        # Integrate velocity and position in world frame
        # Rotate accel to world frame using current orientation
        accel_world = self.preint.delta_q.rotate(Vec3.from_array(accel)).v

        self.preint.delta_v += accel_world * dt
        self.preint.delta_p += self.preint.delta_v * dt + 0.5 * accel_world * dt * dt

        # Update Jacobians w.r.t. bias (first-order approximation)
        # d(delta_q)/d(bias_g) ≈ -0.5 * dt * I
        # d(delta_v)/d(bias_a) ≈ dt * I
        # d(delta_v)/d(bias_g) ≈ -[R * accel]_x * dt * 0.5
        # d(delta_p)/d(bias_a) ≈ 0.5 * dt^2 * I
        # d(delta_p)/d(bias_g) ≈ -[R * accel]_x * dt^2 * 0.5

        R = self.preint.delta_q.to_matrix()
        accel_skew = self._skew_symmetric(accel)

        # Simplified Jacobian updates
        self.preint.J_q_bg -= 0.5 * dt * np.eye(3)
        self.preint.J_v_bg -= R @ accel_skew * dt * 0.5
        self.preint.J_v_bg += dt * np.eye(3)  # w.r.t. accel bias
        self.preint.J_p_bg += dt * self.preint.J_v_bg * dt * 0.5

        # Propagate covariance
        self._propagate_covariance(dt, accel, gyro)

        self._last_sample = sample

    def _integrate_rotation(self, gyro: np.ndarray, dt: float) -> Quaternion:
        """Integrate angular velocity to quaternion."""
        angle = np.linalg.norm(gyro) * dt
        if angle < 1e-10:
            return Quaternion.identity()
        axis = gyro / np.linalg.norm(gyro)
        half_angle = angle * 0.5
        return Quaternion(
            np.cos(half_angle),
            axis[0] * np.sin(half_angle),
            axis[1] * np.sin(half_angle),
            axis[2] * np.sin(half_angle)
        )

    def _skew_symmetric(self, v: np.ndarray) -> np.ndarray:
        return np.array([
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0]
        ])

    def _propagate_covariance(self, dt: float, accel: np.ndarray, gyro: np.ndarray):
        """Propagate covariance matrix using noise model."""
        # State: [delta_p, delta_v, delta_theta] (9D)
        # Process noise
        Q = np.eye(9)
        Q[0:3, 0:3] *= self.ACCEL_NOISE**2 * dt**3 / 3  # position noise
        Q[3:6, 3:6] *= self.ACCEL_NOISE**2 * dt        # velocity noise
        Q[6:9, 6:9] *= self.GYRO_NOISE**2 * dt         # rotation noise

        # State transition matrix (simplified)
        F = np.eye(9)
        F[0:3, 3:6] = dt * np.eye(3)  # dp/dv
        # d(dp)/d(theta) ≈ -[R*a]_x * dt^2/2
        R = self.preint.delta_q.to_matrix()
        F[0:3, 6:9] = -self._skew_symmetric(R @ (np.asarray(self._last_sample.accel) - self.bias_accel)) * dt**2 * 0.5
        # d(dv)/d(theta) ≈ -[R*a]_x * dt
        F[3:6, 6:9] = -R @ self._skew_symmetric(np.asarray(self._last_sample.accel) - self.bias_accel) * dt

        # Add bias noise
        F_bias = np.zeros((9, 6))
        F_bias[3:6, 0:3] = dt * np.eye(3)  # dv/da_bias
        F_bias[6:9, 3:6] = dt * np.eye(3)  # dtheta/dg_bias

        Q_bias = np.eye(6)
        Q_bias[0:3, 0:3] *= self.ACCEL_BIAS_NOISE**2 * dt
        Q_bias[3:6, 3:6] *= self.GYRO_BIAS_NOISE**2 * dt

        # Propagate
        self.preint.covariance = F @ self.preint.covariance @ F.T + Q + F_bias @ Q_bias @ F_bias.T

    def get_preintegrated(self) -> PreintegratedImu:
        """Get current preintegrated measurements."""
        return self.preint

    def reset(self, bias_accel: np.ndarray = None, bias_gyro: np.ndarray = None):
        """Reset for next preintegration interval."""
        if bias_accel is not None:
            self.bias_accel = bias_accel.copy()
        if bias_gyro is not None:
            self.bias_gyro = bias_gyro.copy()
        self.preint = PreintegratedImu(
            bias_accel=self.bias_accel.copy(),
            bias_gyro=self.bias_gyro.copy()
        )
        self._last_sample = None

    def predict_with_bias(self, bias_accel: np.ndarray, bias_gyro: np.ndarray) -> PreintegratedImu:
        """Predict preintegrated measurements with corrected biases.

        Uses first-order correction: Δp ≈ Δp₀ + J_p_bg * (b_a - b_a₀)
        """
        result = PreintegratedImu(
            dt=self.preint.dt,
            delta_p=self.preint.delta_p.copy(),
            delta_v=self.preint.delta_v.copy(),
            delta_q=self.preint.delta_q,
            J_p_bg=self.preint.J_p_bg.copy(),
            J_v_bg=self.preint.J_v_bg.copy(),
            J_q_bg=self.preint.J_q_bg.copy(),
            covariance=self.preint.covariance.copy(),
            bias_accel=bias_accel.copy(),
            bias_gyro=bias_gyro.copy()
        )

        db_a = bias_accel - self.preint.bias_accel
        db_g = bias_gyro - self.preint.bias_gyro

        result.delta_p += self.preint.J_p_bg[:3, :3] @ db_a + self.preint.J_p_bg[:3, 3:6] @ db_g
        result.delta_v += self.preint.J_v_bg[:3, :3] @ db_a + self.preint.J_v_bg[:3, 3:6] @ db_g

        # Update delta_q using small angle approximation
        dq_corr = self.preint.J_q_bg @ db_g
        angle = np.linalg.norm(dq_corr)
        if angle > 1e-10:
            axis = dq_corr / angle
            half_angle = angle * 0.5
            dq = Quaternion(
                np.cos(half_angle),
                axis[0] * np.sin(half_angle),
                axis[1] * np.sin(half_angle),
                axis[2] * np.sin(half_angle)
            )
            result.delta_q = (result.delta_q * dq).normalized()

        return result