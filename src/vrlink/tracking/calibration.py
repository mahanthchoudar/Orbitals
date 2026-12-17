"""Calibration: pin the virtual world to the real one.

Four jobs, all centralised here so no other layer invents its own convention:

1. **World origin** - capture the phone's pose while the user looks straight
   ahead and stands still; that pose becomes ``(0, 0, 0)`` with identity yaw.
2. **Scale** - verify that 1 virtual metre equals 1 real metre by measuring a
   known baseline, and correct a global scale factor if needed.
3. **IMU bias** - average gyroscope output while stationary to remove bias
   before it integrates into yaw drift.
4. **Drift / quality** - report how far a "stationary" pose wanders, which is
   the number that tells you whether tracking is healthy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from ..shared.mathx import Quaternion, Vec3, quat_to_ypr
from ..shared.pose import Pose, euler_zyx_to_quat


@dataclass
class Calibration:
    origin: Pose = field(default_factory=Pose)
    scale: float = 1.0
    #: Deliberate extra rotation of the world about +Y. The calibration pose is
    #: mapped to identity by ``origin``; this then rotates the whole world so
    #: that, after ``apply``, the calibration pose reads yaw == yaw_offset_rad.
    #: It defaults to 0 precisely because ``origin`` already removes yaw --
    #: applying the measured yaw here as well would double-rotate the world.
    yaw_offset_rad: float = 0.0
    floor_height_m: float = 0.0
    valid: bool = False
    drift_m: float = 0.0
    notes: List[str] = field(default_factory=list)

    def apply(self, pose: Pose) -> Pose:
        """Map a raw tracking pose into the calibrated VR world."""
        p = pose.copy()
        p.frame = "vr_world"
        # Remove the calibration origin (position + orientation).
        p = self.origin.inverse().compose(p)
        # Optional deliberate world rotation about +Y.
        if abs(self.yaw_offset_rad) > 1e-9:
            q = Quaternion.from_axis_angle(Vec3(0, 1, 0), self.yaw_offset_rad)
            p = Pose(q.rotate(p.position), (q * p.orientation).normalized(),
                     "vr_world", p.timestamp_ns, p.confidence)
        # Scale + floor shift.
        p.position = Vec3.from_array(p.position.v * self.scale)
        p.position = Vec3(p.position.x, p.position.y - self.floor_height_m, p.position.z)
        return p


class Calibrator:
    """Collects samples and produces a :class:`Calibration`."""

    def __init__(self, static_samples: int = 30, motion_threshold_m: float = 0.02):
        self.needed = static_samples
        self.motion_threshold = motion_threshold_m
        self._poses: List[Pose] = []
        self._gyro: List[np.ndarray] = []

    def reset(self) -> None:
        self._poses.clear()
        self._gyro.clear()

    def add_pose(self, pose: Pose) -> bool:
        self._poses.append(pose.copy())
        return len(self._poses) >= self.needed

    def add_gyro(self, gyro) -> None:
        self._gyro.append(np.asarray(gyro, dtype=float).reshape(3))

    @property
    def progress(self) -> float:
        return min(1.0, len(self._poses) / float(self.needed))

    def finalize(self, *, yaw_reference: Optional[float] = None) -> Calibration:
        if not self._poses:
            return Calibration(notes=["no samples collected"])
        notes: List[str] = []
        positions = np.stack([p.position.v for p in self._poses])
        mean_pos = positions.mean(axis=0)
        drift = float(np.max(np.linalg.norm(positions - mean_pos, axis=1)))

        # Average orientation: normalize the summed quaternion (chordal mean).
        q_sum = np.zeros(4)
        ref = self._poses[0].orientation
        for p in self._poses:
            q = p.orientation
            if q.dot(ref) < 0:                       # hemisphere alignment
                q = Quaternion(-q.w, -q.x, -q.y, -q.z)
            q_sum += q.to_array()
        n = float(np.linalg.norm(q_sum))
        mean_q = Quaternion.from_array(q_sum / n) if n > 1e-9 else ref

        if drift > self.motion_threshold:
            notes.append(
                f"origin captured while moving (drift {drift:.3f} m); "
                "hold still and re-calibrate for best alignment"
            )
        else:
            notes.append(f"origin stable, drift {drift:.4f} m")

        # The origin pose carries the full orientation, so the calibration pose
        # already maps to identity. Only an explicitly requested reference yaw
        # adds a deliberate world rotation on top.
        yaw_offset = 0.0 if yaw_reference is None else float(yaw_reference)

        return Calibration(
            origin=Pose(Vec3.from_array(mean_pos), mean_q),
            scale=1.0,
            yaw_offset_rad=yaw_offset,
            floor_height_m=float(mean_pos[1]),
            valid=drift <= max(self.motion_threshold, 0.05),
            drift_m=drift,
            notes=notes,
        )

    def calibrate_scale(self, measured_world_positions: Sequence[np.ndarray],
                        measured_real_metres: float) -> float:
        """Global scale from a straight-line test move of known real length."""
        pts = np.stack([np.asarray(p, dtype=float).reshape(3) for p in measured_world_positions])
        if len(pts) < 2 or measured_real_metres <= 1e-6:
            return 1.0
        span = float(np.max(np.linalg.norm(pts - pts[0], axis=1)))
        return 1.0 if span < 1e-6 else float(measured_real_metres / span)


def estimate_gyro_bias(samples: Sequence[np.ndarray]) -> np.ndarray:
    if not samples:
        return np.zeros(3)
    return np.mean(np.stack([np.asarray(s, dtype=float).reshape(3) for s in samples]), axis=0)


def yaw_from_pose(pose: Pose) -> float:
    return quat_to_ypr(pose.orientation)[0]


def relative_yaw(a: Pose, b: Pose) -> float:
    """Signed yaw of ``b`` relative to ``a`` (radians, wrapped to [-pi, pi])."""
    d = a.orientation.inverse() * b.orientation
    return quat_to_ypr(d)[0]
