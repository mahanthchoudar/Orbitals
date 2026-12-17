"""Gesture recognition: raw landmarks -> semantic interaction events.

The recogniser is deliberately renderer-free and scene-free. It answers
"what did the hand just do", not "which cube moved". The interaction manager
(spatial layer) decides what those events mean for the scene, which is what
keeps gestures reusable when AR/VFX arrives.

Recognised gestures:

===================  ==========================================
PINCH                thumb+index close (with hysteresis)
GRAB_BEGIN           pinch sustained past ``grab_hold_ms``
GRAB_MOVE            translation while grabbed
GRAB_ROTATE          hand roll beyond the dead-zone while grabbed
GRAB_END             pinch released
POINT                index extended, others curled
OPEN_PALM            all fingers extended
TWO_HAND_SCALE       both hands pinching, span changing
===================  ==========================================
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import numpy as np

from ..shared.logging_setup import get_logger
from .hands import HandObservation

log = get_logger("gestures.recognizer")


class GestureType(Enum):
    NONE = "none"
    PINCH = "pinch"
    GRAB_BEGIN = "grab_begin"
    GRAB_MOVE = "grab_move"
    GRAB_ROTATE = "grab_rotate"
    GRAB_END = "grab_end"
    POINT = "point"
    OPEN_PALM = "open_palm"
    TWO_HAND_SCALE = "two_hand_scale"


@dataclass
class GestureEvent:
    type: GestureType
    hand: str = "right"
    confidence: float = 1.0
    #: pinch point in normalized camera space (x, y, depth)
    position_norm: np.ndarray = field(default_factory=lambda: np.zeros(3))
    #: frame-to-frame movement in normalized space
    delta_norm: np.ndarray = field(default_factory=lambda: np.zeros(3))
    #: roll change since grab start (radians)
    roll: float = 0.0
    scale_delta: float = 1.0
    timestamp_ns: int = 0
    #: filled in by the interaction layer once mapped into the world
    world_point: Optional[np.ndarray] = None


@dataclass
class _HandState:
    pinching: bool = False
    pinch_since_s: float = 0.0
    grab_active: bool = False
    grab_origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    last_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    roll_origin: float = 0.0
    last_roll: float = 0.0
    reported_move: bool = False
    reported_rotate: bool = False


class GestureRecognizer:
    """Stateful, hysteresis-driven gesture recogniser (one state per hand)."""

    def __init__(self, *, pinch_on: float = 0.35, pinch_off: float = 0.55,
                 grab_hold_ms: int = 120, rotate_deadzone_rad: float = 0.08,
                 smoothing: float = 0.45, two_hand_enabled: bool = True,
                 move_epsilon: float = 0.004):
        """``pinch_on``/``pinch_off`` are thumb-index separation as a fraction
        of palm width, with hysteresis between them."""
        if pinch_off < pinch_on:
            raise ValueError("pinch_off must be >= pinch_on (hysteresis)")
        self.pinch_on = pinch_on
        self.pinch_off = pinch_off
        self.grab_hold_s = grab_hold_ms / 1000.0
        self.rotate_deadzone = rotate_deadzone_rad
        self.smoothing = smoothing
        self.two_hand_enabled = two_hand_enabled
        self.move_epsilon = move_epsilon
        self._state: Dict[str, _HandState] = {}
        self._two_hand_span: Optional[float] = None
        self.event_counts: Dict[str, int] = {}

    # -- helpers -------------------------------------------------------- #
    def _state_for(self, hand: str) -> _HandState:
        if hand not in self._state:
            self._state[hand] = _HandState()
        return self._state[hand]

    def _emit(self, events: List[GestureEvent], ev: GestureEvent) -> None:
        events.append(ev)
        self.event_counts[ev.type.value] = self.event_counts.get(ev.type.value, 0) + 1

    def reset(self) -> None:
        self._state.clear()
        self._two_hand_span = None

    # -- main entry ----------------------------------------------------- #
    def update(self, hands: List[HandObservation], now_s: Optional[float] = None) -> List[GestureEvent]:
        now = time.monotonic() if now_s is None else now_s
        events: List[GestureEvent] = []
        pinching_hands: List[HandObservation] = []

        for hand in hands:
            st = self._state_for(hand.handedness)
            d = hand.pinch_distance()
            point = hand.pinch_point()
            roll = hand.roll_angle()

            # --- pinch with hysteresis --------------------------------- #
            was = st.pinching
            if not was and d < self.pinch_on:
                st.pinching = True
                st.pinch_since_s = now
            elif was and d > self.pinch_off:
                st.pinching = False

            if st.pinching:
                pinching_hands.append(hand)

            # --- grab lifecycle ---------------------------------------- #
            if st.pinching and not st.grab_active and (now - st.pinch_since_s) >= self.grab_hold_s:
                st.grab_active = True
                st.reported_move = False
                st.reported_rotate = False
                st.grab_origin = point.copy()
                st.last_position = point.copy()
                st.roll_origin = roll
                st.last_roll = roll
                self._emit(events, GestureEvent(
                    GestureType.GRAB_BEGIN, hand.handedness, hand.confidence,
                    point.copy(), np.zeros(3), 0.0, 1.0, hand.timestamp_ns))

            if st.grab_active and st.pinching:
                delta = point - st.last_position
                st.last_position = point.copy()
                if not st.reported_move and np.linalg.norm(delta[:2]) > self.move_epsilon:
                    st.reported_move = True
                if st.reported_move:
                    self._emit(events, GestureEvent(
                        GestureType.GRAB_MOVE, hand.handedness, hand.confidence,
                        point.copy(), delta, roll - st.roll_origin, 1.0, hand.timestamp_ns))

                drot = roll - st.last_roll
                st.last_roll = roll
                if abs(roll - st.roll_origin) > self.rotate_deadzone:
                    self._emit(events, GestureEvent(
                        GestureType.GRAB_ROTATE, hand.handedness, hand.confidence,
                        point.copy(), delta, roll - st.roll_origin, 1.0, hand.timestamp_ns))

            if st.grab_active and not st.pinching:
                st.grab_active = False
                self._emit(events, GestureEvent(
                    GestureType.GRAB_END, hand.handedness, hand.confidence,
                    point.copy(), np.zeros(3), roll - st.roll_origin, 1.0, hand.timestamp_ns))

            if st.pinching:
                self._emit(events, GestureEvent(
                    GestureType.PINCH, hand.handedness, hand.confidence,
                    point.copy(), np.zeros(3), roll - st.roll_origin, 1.0, hand.timestamp_ns))
                continue

            # --- non-pinch gestures ------------------------------------ #
            if hand.is_open_palm():
                self._emit(events, GestureEvent(
                    GestureType.OPEN_PALM, hand.handedness, hand.confidence,
                    hand.palm_centre.copy(), np.zeros(3), 0.0, 1.0, hand.timestamp_ns))
            elif hand.is_pointing():
                self._emit(events, GestureEvent(
                    GestureType.POINT, hand.handedness, hand.confidence,
                    hand.landmarks[8].copy(), np.zeros(3), 0.0, 1.0, hand.timestamp_ns))

        # --- two-hand scaling ------------------------------------------ #
        if self.two_hand_enabled and len(pinching_hands) >= 2:
            a, b = pinching_hands[0], pinching_hands[1]
            span = float(np.linalg.norm(a.palm_centre - b.palm_centre))
            if self._two_hand_span is not None and self._two_hand_span > 1e-6:
                ratio = span / self._two_hand_span
                if abs(ratio - 1.0) > 0.02:
                    mid = 0.5 * (a.pinch_point() + b.pinch_point())
                    self._emit(events, GestureEvent(
                        GestureType.TWO_HAND_SCALE, "both", min(a.confidence, b.confidence),
                        mid, np.zeros(3), 0.0, ratio, a.timestamp_ns))
            self._two_hand_span = span
        else:
            self._two_hand_span = None

        return events

    # -- introspection -------------------------------------------------- #
    def active_grabs(self) -> List[str]:
        return [h for h, s in self._state.items() if s.grab_active]

    def is_pinching(self, hand: str) -> bool:
        return self._state.get(hand, _HandState()).pinching
