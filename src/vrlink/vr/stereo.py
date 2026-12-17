"""Stereoscopic rig: the geometry that turns one panel into two eyes.

The Galaxy M06 has a single 1600x720 LCD. In a DIY/cardboard headset the two
eyes see the left and right halves, each through a lens. This module computes:

* the two eye poses (a pure interpupillary offset from the head pose),
* per-eye projection from the lens field of view and the per-eye aspect,
* the side-by-side layout the phone decodes and displays, including the panel
  orientation (the 1600x720 panel is used as 720x1600 in portrait).

Keeping this geometry in one module means the phone and the Mac agree on it and
no layer has to guess "which way is up".
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from ..shared.config import DisplayConfig
from ..shared.mathx import Vec3, perspective
from ..shared.pose import Pose


@dataclass
class EyeView:
    name: str
    pose: Pose
    view_matrix: np.ndarray
    projection: np.ndarray
    width: int
    height: int
    #: horizontal offset of this eye's image within the panel, in pixels
    panel_offset_x: int = 0


@dataclass
class StereoFrame:
    """A rendered stereo pair plus the metadata needed to display it."""

    left: np.ndarray
    right: np.ndarray
    timestamp_ns: int = 0
    layout: str = "side_by_side"
    panel_width: int = 0
    panel_height: int = 0

    def composite(self) -> np.ndarray:
        """Assemble the single image the phone displays."""
        if self.layout == "side_by_side":
            return np.concatenate([self.left, self.right], axis=1)
        if self.layout == "top_bottom":
            return np.concatenate([self.left, self.right], axis=0)
        raise ValueError(f"unknown layout {self.layout!r}")


class StereoRig:
    """Computes eye poses, projections and layout for the configured display."""

    def __init__(self, display: DisplayConfig, layout: str = "side_by_side",
                 near: float = 0.05, far: float = 200.0,
                 convergence_m: float = 2.0):
        self.display = display
        self.layout = layout
        self.near = near
        self.far = far
        self.convergence_m = convergence_m
        self.ipd_m = display.ipd_mm / 1000.0
        self.eye_w = display.per_eye_width_px
        self.eye_h = display.per_eye_height_px

    # -- geometry ------------------------------------------------------- #
    @property
    def eye_aspect(self) -> float:
        return self.eye_w / float(self.eye_h)

    def vertical_fov_rad(self) -> float:
        return math.radians(self.display.lens_fov_deg)

    def projection(self, eye: str = "left") -> np.ndarray:
        """Symmetric perspective. ``fovy`` is the vertical field of view."""
        return perspective(self.vertical_fov_rad(), self.eye_aspect, self.near, self.far)

    def eye_pose(self, head: Pose, eye: str) -> Pose:
        """Offset the head pose laterally by half the IPD."""
        sign = -1.0 if eye == "left" else 1.0
        offset = head.orientation.rotate(Vec3(sign * 0.5 * self.ipd_m, 0.0, 0.0))
        return Pose(head.position + offset, head.orientation, head.frame,
                    head.timestamp_ns, head.confidence)

    def eye_view(self, head: Pose, eye: str, panel_offset_x: int = 0) -> EyeView:
        pose = self.eye_pose(head, eye)
        return EyeView(eye, pose, pose.view_matrix(), self.projection(eye),
                       self.eye_w, self.eye_h, panel_offset_x)

    def views(self, head: Pose) -> Tuple[EyeView, EyeView]:
        left = self.eye_view(head, "left", 0)
        # In side-by-side layout the right eye occupies the second half.
        off = self.eye_w if self.layout == "side_by_side" else 0
        right = self.eye_view(head, "right", off)
        return left, right

    # -- validation ----------------------------------------------------- #
    def validate(self) -> None:
        if self.layout == "side_by_side":
            needed_w = 2 * self.eye_w
            needed_h = self.eye_h
        else:
            needed_w = self.eye_w
            needed_h = 2 * self.eye_h
        if needed_w > self.display.panel_width_px or needed_h > self.display.panel_height_px:
            raise ValueError(
                f"stereo output {needed_w}x{needed_h} exceeds panel "
                f"{self.display.panel_width_px}x{self.display.panel_height_px}"
            )
        if self.ipd_m <= 0 or self.ipd_m > 0.09:
            raise ValueError("IPD out of plausible range")

    # -- diagnostics ---------------------------------------------------- #
    def describe(self) -> dict:
        fovy = self.vertical_fov_rad()
        fovx = 2.0 * math.atan(math.tan(fovy * 0.5) * self.eye_aspect)
        return {
            "layout": self.layout,
            "per_eye": f"{self.eye_w}x{self.eye_h}",
            "panel": f"{self.display.panel_width_px}x{self.display.panel_height_px}",
            "ipd_mm": self.display.ipd_mm,
            "lens_fov_deg": self.display.lens_fov_deg,
            "fov_h_deg": round(math.degrees(fovx), 1),
            "fov_v_deg": round(math.degrees(fovy), 1),
            "convergence_m": self.convergence_m,
        }
