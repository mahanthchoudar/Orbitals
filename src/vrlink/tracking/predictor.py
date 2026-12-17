"""Pose prediction: extrapolate the head pose to the moment a frame will be
*displayed*, not the moment it was measured.

Prediction removes the single largest avoidable chunk of perceived latency in
a streamed-VR system: the time from "sensor sampled" to "pixels lit". A
constant-velocity model in both position and orientation is used, with the
angular rate estimated from the quaternion logarithm rather than Euler angles
(no gimbal-lock surprises).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..shared.mathx import Quaternion, Vec3
from ..shared.pose import Pose


def angular_velocity(q_from: Quaternion, q_to: Quaternion, dt: float) -> Vec3:
    """World-frame angular velocity (rad/s) that took ``q_from`` to ``q_to``."""
    if dt <= 1e-9:
        return Vec3.zero()
    dq = q_to * q_from.inverse()
    if dq.w < 0.0:                      # shortest arc
        dq = Quaternion(-dq.w, -dq.x, -dq.y, -dq.z)
    dq = dq.normalized()
    v = np.array([dq.x, dq.y, dq.z])
    s = float(np.linalg.norm(v))
    if s < 1e-9:
        return Vec3.zero()
    angle = 2.0 * math.atan2(s, dq.w)
    axis = v / s
    return Vec3.from_array(axis * (angle / dt))


class PosePredictor:
    """Constant-velocity estimator for position and orientation.

    ``update`` feeds a measured pose; ``predict`` returns the pose extrapolated
    to ``timestamp_ns``. Damping (``weight`` in [0,1]) keeps high-frequency
    prediction noise from overshooting.
    """

    def __init__(self, max_horizon_ms: float = 100.0, weight: float = 1.0,
                 smoothing: float = 0.5):
        self.max_horizon_ns = int(max_horizon_ms * 1e6)
        self.weight = float(weight)
        self.smoothing = float(smoothing)
        self.last_pose: Optional[Pose] = None
        self.linear_velocity = Vec3.zero()
        self.angular_velocity = Vec3.zero()
        self.last_prediction_error_m = 0.0

    def reset(self) -> None:
        self.last_pose = None
        self.linear_velocity = Vec3.zero()
        self.angular_velocity = Vec3.zero()

    def update(self, pose: Pose) -> None:
        if self.last_pose is not None:
            dt = (pose.timestamp_ns - self.last_pose.timestamp_ns) / 1e9
            if 1e-4 < dt < 0.5:
                v = (pose.position - self.last_pose.position) * (1.0 / dt)
                w = angular_velocity(self.last_pose.orientation, pose.orientation, dt)
                a = self.smoothing
                self.linear_velocity = Vec3.from_array(
                    self.linear_velocity.v * (1 - a) + v.v * a
                )
                self.angular_velocity = Vec3.from_array(
                    self.angular_velocity.v * (1 - a) + w.v * a
                )
        self.last_pose = pose.copy()
        # Track how wrong the previous prediction was (for diagnostics).
        if self.last_pose is not None and self.linear_velocity.norm() > 1e-6:
            self.last_prediction_error_m = abs(
                (pose.position - self.last_pose.position).norm()
            )

    def predict(self, timestamp_ns: Optional[int] = None) -> Optional[Pose]:
        if self.last_pose is None:
            return None
        if timestamp_ns is None:
            return self.last_pose.copy()

        dt = (timestamp_ns - self.last_pose.timestamp_ns) / 1e9
        dt = max(0.0, min(dt, self.max_horizon_ns / 1e9))
        if dt <= 1e-9:
            return self.last_pose.copy()

        w = self.weight
        pos = self.last_pose.position + self.linear_velocity * (dt * w)
        ang = self.angular_velocity.norm() * dt * w
        if ang > 1e-9:
            axis = self.angular_velocity.normalized()
            dq = Quaternion.from_axis_angle(axis, ang)
            ori = (dq * self.last_pose.orientation).normalized()
        else:
            ori = self.last_pose.orientation
        return Pose(pos, ori, self.last_pose.frame,
                    int(timestamp_ns), self.last_pose.confidence)
