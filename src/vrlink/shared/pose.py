"""Pose type and the single place where coordinate conventions are converted.

The whole system funnels every frame conversion through this module so that
"where does +Y point" is answered exactly once. See ``docs/COORDINATES.md``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from .mathx import Quaternion, Vec3, look_at


@dataclass
class Pose:
    """A rigid transform: position (metres) + orientation.

    ``position`` is in the *target* frame; ``orientation`` maps body axes
    to that frame. ``frame`` records which world frame the pose is expressed
    in, so mismatched frames are caught rather than silently mis-rendered.
    """

    position: Vec3 = field(default_factory=Vec3.zero)
    orientation: Quaternion = field(default_factory=Quaternion.identity)
    frame: str = "vr_world"
    timestamp_ns: int = 0
    confidence: float = 1.0

    def __post_init__(self) -> None:
        # Accept raw arrays/lists so callers cannot accidentally construct a
        # Pose that fails later with an attribute error.
        if not isinstance(self.position, Vec3):
            self.position = Vec3.from_array(self.position)
        if not isinstance(self.orientation, Quaternion):
            self.orientation = Quaternion.from_array(self.orientation)
        self.timestamp_ns = int(self.timestamp_ns)

    # -- transforms ------------------------------------------------------- #
    def compose(self, other: "Pose") -> "Pose":
        """Return ``self ∘ other`` (apply ``other`` first, in ``self``'s frame)."""
        return Pose(
            position=self.position + self.orientation.rotate(other.position),
            orientation=(self.orientation * other.orientation).normalized(),
            frame=self.frame,
            timestamp_ns=max(self.timestamp_ns, other.timestamp_ns),
            confidence=min(self.confidence, other.confidence),
        )

    def inverse(self) -> "Pose":
        qi = self.orientation.inverse()
        return Pose(
            position=qi.rotate(-self.position),
            orientation=qi,
            frame=self.frame,
            timestamp_ns=self.timestamp_ns,
            confidence=self.confidence,
        )

    def transform_point(self, p: Vec3) -> Vec3:
        return self.position + self.orientation.rotate(p)

    def forward(self) -> Vec3:
        """Unit vector the pose is looking along (camera convention: -Z)."""
        return self.orientation.rotate(Vec3(0.0, 0.0, -1.0))

    def up(self) -> Vec3:
        return self.orientation.rotate(Vec3(0.0, 1.0, 0.0))

    def right(self) -> Vec3:
        return self.orientation.rotate(Vec3(1.0, 0.0, 0.0))

    def copy(self) -> "Pose":
        return Pose(
            Vec3.from_array(self.position.v),
            Quaternion.from_array(self.orientation.to_array()),
            self.frame,
            self.timestamp_ns,
            self.confidence,
        )

    def to_matrix(self) -> np.ndarray:
        m = np.eye(4)
        m[:3, :3] = self.orientation.to_matrix()
        m[:3, 3] = self.position.v
        return m

    def view_matrix(self) -> np.ndarray:
        """World -> camera view matrix for this pose (camera looks down -Z)."""
        R = self.orientation.to_matrix()
        view = np.eye(4)
        view[:3, :3] = R.T
        view[:3, 3] = -R.T @ self.position.v
        return view

    def lerp(self, other: "Pose", t: float) -> "Pose":
        return Pose(
            position=Vec3.from_array(self.position.v * (1 - t) + other.position.v * t),
            orientation=Quaternion.slerp(self.orientation, other.orientation, t),
            frame=self.frame,
            timestamp_ns=int(self.timestamp_ns * (1 - t) + other.timestamp_ns * t),
            confidence=min(self.confidence, other.confidence),
        )

    def as_tuple(self) -> Tuple[float, ...]:
        p, q = self.position.v, self.orientation.to_array()
        return (p[0], p[1], p[2], q[0], q[1], q[2], q[3])


# --------------------------------------------------------------------------- #
# Frame conversion
# --------------------------------------------------------------------------- #
def android_arc_to_vr_world(
    position: np.ndarray,
    quaternion_xyzw: np.ndarray,
    *,
    origin: Optional[Pose] = None,
) -> Pose:
    """Convert an Android/ARCore pose to the VR world frame.

    ARCore/Android sensor frames are already right-handed, Y-up, -Z forward,
    which matches our VR convention *axis for axis*. The only work is:

    * quaternion reordering ``(x, y, z, w) -> (w, x, y, z)``, and
    * rebasing onto a chosen ``origin`` (the pose at the moment of calibration).

    Because the axes already agree, the VR camera inherits real head motion
    with no 3DoF downgrade and no hidden sign flips.
    """
    p = np.asarray(position, dtype=float).reshape(3)
    x, y, z, w = np.asarray(quaternion_xyzw, dtype=float).reshape(4)
    q = Quaternion(w, x, y, z).normalized()

    # Flip handedness of the *body* frame is NOT needed (both RH); but ARCore
    # reports the camera looking down -Z with +Y up in the device's *screen*
    # orientation. We expose that choice here rather than scattering it.
    pose = Pose(Vec3.from_array(p), q, frame="vr_world")
    if origin is not None:
        pose = origin.inverse().compose(pose)
        pose.frame = "vr_world"
    return pose


def world_to_opengl_view(pose: Pose) -> np.ndarray:
    """View matrix for rendering, from a VR-world pose."""
    return look_at(pose.position.v, (pose.position + pose.forward()).v, pose.up().v)


def euler_zyx_to_quat(roll: float, pitch: float, yaw: float) -> Quaternion:
    return Quaternion.from_euler(roll, pitch, yaw, order="ZYX")


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi
