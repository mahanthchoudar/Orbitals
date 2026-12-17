"""Hand trackers: a source-agnostic interface with mock, MediaPipe and
phone-side implementations.

Decision (see ``docs/TECH_CHOICES.md``): **run hand tracking on the Mac** when
the camera stream is already crossing the link, because the Mac has the idle
GPU/CPU budget and the phone is already busy decoding VR frames. The phone-side
tracker exists as an option for the case where bandwidth matters more than
phone CPU headroom -- both plug into the same interface.
"""
from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np

from ..shared.logging_setup import get_logger
from .hands import CANONICAL_OPEN_HAND, HandObservation

log = get_logger("gestures.trackers")


class HandTracker(ABC):
    name = "base"

    @abstractmethod
    def detect(self, frame: Optional[np.ndarray] = None, timestamp_ns: int = 0) -> List[HandObservation]:
        """Return the hands visible this frame (possibly empty)."""

    def close(self) -> None:  # pragma: no cover - optional
        pass


class MockHandTracker(HandTracker):
    """Scriptable synthetic hands.

    Reproduces a full interaction cycle -- reach, pinch, translate, rotate,
    release -- so the gesture recogniser and the interaction manager can be
    tested and demoed with no camera. Deterministic for a given seed.
    """

    name = "mock"

    def __init__(self, script: Optional[str] = "cycle", seed: int = 3,
                 fps: float = 30.0, loop_s: float = 12.0, hands: int = 1,
                 target_norm=(0.5, 0.5)):
        self.script = script
        self.rng = np.random.default_rng(seed)
        self.fps = fps
        self.loop_s = loop_s
        self.hands = hands
        #: where the pinch point aims, in normalized image space. Centred by
        #: default, i.e. "reach for the object you are looking at".
        self.target_norm = np.asarray(target_norm, dtype=float).reshape(2)
        self.start_ns: Optional[int] = None

    def _phase(self, now_ns: int) -> float:
        if self.start_ns is None:
            self.start_ns = now_ns
        t = (now_ns - self.start_ns) / 1e9
        return (t % self.loop_s) / self.loop_s      # 0..1

    def detect(self, frame=None, timestamp_ns: int = 0) -> List[HandObservation]:
        p = self._phase(timestamp_ns)
        out: List[HandObservation] = []

        # 0.00-0.15 idle / approach, 0.15-0.30 pinch, 0.30-0.60 translate,
        # 0.60-0.80 rotate, 0.80-0.95 release, 0.95-1.00 return.
        openness = 1.0
        if 0.15 <= p < 0.30:
            openness = 1.0 - (p - 0.15) / 0.15
        elif 0.30 <= p < 0.80:
            openness = 0.05
        elif 0.80 <= p < 0.95:
            openness = (p - 0.80) / 0.15

        lm = CANONICAL_OPEN_HAND.copy()
        # Close the pinch by pulling the index tip fully onto the thumb tip.
        thumb_tip = lm[4, :2].copy()
        lm[8, :2] = thumb_tip + (lm[8, :2] - thumb_tip) * (0.02 + 0.98 * openness)
        lm[7, :2] = thumb_tip + (lm[7, :2] - thumb_tip) * (0.20 + 0.80 * openness)

        # Translation during the "grab" window.
        dx = 0.0
        if 0.30 <= p < 0.60:
            dx = 0.18 * math.sin((p - 0.30) / 0.30 * math.pi)
        # Rotation: rotate the whole hand about the palm centre.
        roll = 0.0
        if 0.60 <= p < 0.80:
            roll = 0.9 * ((p - 0.60) / 0.20)

        # Aim the pinch point at the target (the object in front), then apply
        # the deliberate drag offset and wrist roll on top of that.
        pinch_xy = 0.5 * (lm[4, :2] + lm[8, :2])
        lm[:, :2] += (self.target_norm - pinch_xy)

        centre = lm.mean(axis=0)
        c, s = math.cos(roll), math.sin(roll)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        lm = (lm - centre) @ R.T + centre
        lm[:, 0] += dx
        lm[:, 2] = -0.15 - 0.25 * abs(dx)          # depth moves as it reaches

        lm += self.rng.normal(0, 0.0015, lm.shape)  # sensor-like jitter
        out.append(HandObservation(lm, "right", 0.95, timestamp_ns))

        if self.hands >= 2:
            lm2 = (CANONICAL_OPEN_HAND.copy() * np.array([-1, 1, 1]) + np.array([1.0, 0.0, 0.0]))
            lm2[:, 0] += -dx
            out.append(HandObservation(lm2, "left", 0.9, timestamp_ns))
        return out


class MediaPipeHandTracker(HandTracker):
    """Real hand tracking via MediaPipe, used when the camera reaches the Mac.

    MediaPipe is an optional dependency; the import is deferred and the failure
    is explicit so the system degrades to the mock instead of crashing.
    """

    name = "mediapipe"

    def __init__(self, max_hands: int = 2, min_confidence: float = 0.6):
        try:
            import mediapipe as mp  # type: ignore
        except ImportError as exc:  # pragma: no cover - depends on install
            raise RuntimeError(
                "mediapipe is not installed. Install with `pip install mediapipe` "
                "or use gesture.source=mock."
            ) from exc
        self._mp = mp
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )

    def detect(self, frame=None, timestamp_ns: int = 0) -> List[HandObservation]:
        if frame is None:
            return []
        rgb = np.asarray(frame)
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        result = self.hands.process(rgb)
        out: List[HandObservation] = []
        if not result.multi_hand_landmarks:
            return out
        for i, hand in enumerate(result.multi_hand_landmarks):
            lm = np.array([[p.x, p.y, p.z] for p in hand.landmark], dtype=float)
            label = "right"
            if result.multi_handedness and i < len(result.multi_handedness):
                label = result.multi_handedness[i].classification[0].label.lower()
            out.append(HandObservation(lm, label, 0.9, timestamp_ns))
        return out

    def close(self) -> None:  # pragma: no cover
        try:
            self.hands.close()
        except Exception:
            pass


class PhoneSideHandTracker(HandTracker):
    """Consumes landmark packets produced on the phone.

    The phone runs the same topology; results arrive via ``HAND_LANDMARKS`` and
    are decoded into :class:`HandObservation` here.
    """

    name = "phone"
    LANDMARK_FLOAT = 4  # 3 coords + confidence, per landmark

    def __init__(self, min_confidence: float = 0.5):
        self.min_confidence = min_confidence
        self._latest: List[HandObservation] = []
        self._last_rx = 0.0

    def submit(self, payload: bytes, timestamp_ns: int = 0) -> None:
        import struct

        if len(payload) < 2:
            return
        (count,) = struct.unpack_from("<H", payload, 0)
        off = 2
        obs: List[HandObservation] = []
        for _ in range(count):
            need = 1 + 4 + 21 * 3 * 4     # hand id + confidence + 21 xyz floats
            if off + need > len(payload):
                break
            (hand_id,) = struct.unpack_from("<B", payload, off)
            off += 1
            (conf,) = struct.unpack_from("<f", payload, off)
            off += 4
            arr = np.frombuffer(payload, dtype="<f4", count=21 * 3, offset=off).reshape(21, 3)
            off += 21 * 3 * 4
            if conf >= self.min_confidence:
                obs.append(HandObservation(arr.astype(float), "right",
                                           float(conf), timestamp_ns))
        self._latest = obs
        self._last_rx = time.monotonic()

    def detect(self, frame=None, timestamp_ns: int = 0) -> List[HandObservation]:
        # Landmarks older than 150 ms mean tracking is effectively lost.
        if time.monotonic() - self._last_rx > 0.15:
            return []
        return list(self._latest)


def make_tracker(source: str, **kwargs) -> HandTracker:
    source = (source or "mock").lower()
    if source == "mock":
        return MockHandTracker(**kwargs)
    if source == "mediapipe":
        try:
            return MediaPipeHandTracker(**{k: v for k, v in kwargs.items()
                                           if k in ("max_hands", "min_confidence")})
        except RuntimeError as exc:
            log.warning("falling back to mock hand tracker: %s", exc)
            return MockHandTracker()
    if source == "phone":
        return PhoneSideHandTracker(**{k: v for k, v in kwargs.items()
                                       if k in ("min_confidence",)})
    raise ValueError(f"unknown hand tracker source {source!r}")
