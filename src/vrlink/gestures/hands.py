"""Hand model: 21 landmarks per hand, matching the MediaPipe topology.

Using the MediaPipe index layout even for the mock tracker means the mock, the
phone-side CV and the Mac-side CV all produce interchangeable observations --
so switching hand-tracking source is a config change, not a rewrite.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

# MediaPipe / canonical hand landmark indices.
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERTIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
PALM = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
NUM_LANDMARKS = 21

#: A canonical, open, right hand in the phone-camera normalized frame,
#: with realistic MediaPipe-like proportions.
#: (x = right, y = down per image convention, z = toward camera)
CANONICAL_OPEN_HAND = np.array([
    [0.50, 0.85, 0.00],                                                          # 0 wrist
    [0.42, 0.78, 0.00], [0.36, 0.72, 0.00], [0.31, 0.67, 0.00], [0.27, 0.63, 0.00],  # 1-4 thumb
    [0.44, 0.62, 0.00], [0.43, 0.52, 0.00], [0.43, 0.46, 0.00], [0.43, 0.42, 0.00],  # 5-8 index
    [0.50, 0.60, 0.00], [0.50, 0.49, 0.00], [0.50, 0.43, 0.00], [0.50, 0.39, 0.00],  # 9-12 middle
    [0.56, 0.62, 0.00], [0.57, 0.52, 0.00], [0.57, 0.47, 0.00], [0.57, 0.43, 0.00],  # 13-16 ring
    [0.62, 0.66, 0.00], [0.64, 0.58, 0.00], [0.65, 0.54, 0.00], [0.66, 0.51, 0.00],  # 17-20 pinky
], dtype=float)


@dataclass
class HandObservation:
    """One hand at one instant, in normalized camera coordinates."""

    landmarks: np.ndarray               # (21, 3)
    handedness: str = "right"           # "left" | "right"
    confidence: float = 1.0
    timestamp_ns: int = 0
    #: optional metric depth scale so gestures can be mapped into world space
    scale_m: float = 0.09               # approximate hand width in metres

    def __post_init__(self) -> None:
        self.landmarks = np.asarray(self.landmarks, dtype=float).reshape(NUM_LANDMARKS, 3)

    # -- geometry ------------------------------------------------------- #
    @property
    def palm_centre(self) -> np.ndarray:
        return self.landmarks[list(PALM)].mean(axis=0)

    @property
    def palm_length(self) -> float:
        """Wrist to middle-finger MCP, used as a size reference."""
        d = np.linalg.norm(self.landmarks[WRIST, :2] - self.landmarks[MIDDLE_MCP, :2])
        return float(max(d, 1e-4))

    @property
    def palm_width(self) -> float:
        """Index MCP to pinky MCP. This is the scale reference for pinch.

        It is far more stable than the wrist distance when fingers curl, which
        is exactly when a pinch is happening -- so thresholds stay meaningful.
        """
        d = np.linalg.norm(self.landmarks[INDEX_MCP, :2] - self.landmarks[PINKY_MCP, :2])
        return float(max(d, 1e-4))

    @property
    def hand_span(self) -> float:
        """Overall hand size (wrist to middle-finger MCP)."""
        return self.palm_length

    def pinch_distance(self, a: int = THUMB_TIP, b: int = INDEX_TIP) -> float:
        """Pinch separation normalized by palm width (0 = touching)."""
        return float(
            np.linalg.norm(self.landmarks[a, :2] - self.landmarks[b, :2]) / self.palm_width
        )

    def pinch_point(self) -> np.ndarray:
        return 0.5 * (self.landmarks[THUMB_TIP] + self.landmarks[INDEX_TIP])

    def finger_curl(self, tip: int, pip: int, mcp: int) -> float:
        """~0 for a straight finger, ~1 for a fully curled one."""
        v1 = self.landmarks[pip] - self.landmarks[mcp]
        v2 = self.landmarks[tip] - self.landmarks[pip]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            return 0.0
        cos_a = float(np.dot(v1, v2) / (n1 * n2))
        return float((1.0 - max(-1.0, min(1.0, cos_a))) * 0.5)

    def is_open_palm(self, curl_threshold: float = 0.35) -> bool:
        curls = [
            self.finger_curl(INDEX_TIP, INDEX_PIP, INDEX_MCP),
            self.finger_curl(MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP),
            self.finger_curl(RING_TIP, RING_PIP, RING_MCP),
            self.finger_curl(PINKY_TIP, PINKY_PIP, PINKY_MCP),
        ]
        return max(curls) < curl_threshold

    def is_pointing(self, curl_threshold: float = 0.5) -> bool:
        index_straight = self.finger_curl(INDEX_TIP, INDEX_PIP, INDEX_MCP) < 0.25
        others_curled = all(
            self.finger_curl(t, p, m) > curl_threshold
            for t, p, m in ((MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP),
                            (RING_TIP, RING_PIP, RING_MCP),
                            (PINKY_TIP, PINKY_PIP, PINKY_MCP))
        )
        return index_straight and others_curled

    def roll_angle(self) -> float:
        """In-plane angle of the palm axis, for rotate gestures."""
        v = self.landmarks[MIDDLE_MCP, :2] - self.landmarks[WRIST, :2]
        return math.atan2(float(v[1]), float(v[0]))

    # -- transforms ----------------------------------------------------- #
    def scaled(self, factor: float, origin: Optional[np.ndarray] = None) -> "HandObservation":
        o = self.palm_centre if origin is None else np.asarray(origin, float)
        lm = o + (self.landmarks - o) * factor
        return HandObservation(lm, self.handedness, self.confidence, self.timestamp_ns, self.scale_m)

    def translated(self, delta: Sequence[float]) -> "HandObservation":
        lm = self.landmarks + np.asarray(delta, dtype=float).reshape(3)
        return HandObservation(lm, self.handedness, self.confidence, self.timestamp_ns, self.scale_m)

    def to_metric(self) -> np.ndarray:
        """Rough metric landmarks, centred on the wrist, using ``scale_m``."""
        span = max(self.hand_span, 1e-6)
        return (self.landmarks - self.landmarks[WRIST]) * (self.scale_m / span)
