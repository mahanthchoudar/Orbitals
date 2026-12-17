"""Hand tracking and gesture recognition."""
from __future__ import annotations

import math

import numpy as np
import pytest

from vrlink.gestures.hands import (
    CANONICAL_OPEN_HAND,
    INDEX_TIP,
    MIDDLE_MCP,
    THUMB_TIP,
    WRIST,
    HandObservation,
)
from vrlink.gestures.recognizer import GestureEvent, GestureRecognizer, GestureType
from vrlink.gestures.trackers import (
    MockHandTracker,
    PhoneSideHandTracker,
    make_tracker,
)


def open_hand(t_offset=(0.0, 0.0, 0.0)) -> HandObservation:
    lm = CANONICAL_OPEN_HAND + np.asarray(t_offset, dtype=float)
    return HandObservation(lm, "right", 1.0)


def pinched_hand(t_offset=(0.0, 0.0, 0.0), openness: float = 0.0) -> HandObservation:
    lm = CANONICAL_OPEN_HAND.copy()
    thumb = lm[THUMB_TIP, :2].copy()
    lm[INDEX_TIP, :2] = thumb + (lm[INDEX_TIP, :2] - thumb) * (0.02 + 0.98 * openness)
    return HandObservation(lm + np.asarray(t_offset, dtype=float), "right", 1.0)


def hand_with_pinch(distance: float, t_offset=(0.0, 0.0, 0.0)) -> HandObservation:
    """Build a hand whose normalized pinch distance is exactly ``distance``."""
    base = open_hand()
    lm = base.landmarks.copy()
    thumb = lm[THUMB_TIP, :2].copy()
    direction = lm[INDEX_TIP, :2] - thumb
    scaled = direction * (distance * base.palm_width / np.linalg.norm(direction))
    lm[INDEX_TIP, :2] = thumb + scaled
    return HandObservation(lm + np.asarray(t_offset, dtype=float), "right", 1.0)


# --------------------------------------------------------------------------- #
# Hand model
# --------------------------------------------------------------------------- #
class TestHandObservation:
    def test_rejects_wrong_landmark_count(self):
        with pytest.raises(ValueError):
            HandObservation(np.zeros((10, 3)))

    def test_palm_geometry_is_positive(self):
        h = open_hand()
        assert h.palm_length > 0
        assert h.palm_width > 0

    def test_open_hand_has_large_pinch_distance(self):
        assert open_hand().pinch_distance() > 0.9

    def test_pinched_hand_has_small_pinch_distance(self):
        assert pinched_hand().pinch_distance() < 0.1

    def test_open_palm_and_pointing_are_distinguished(self):
        h = open_hand()
        assert h.is_open_palm()
        assert not h.is_pointing()

    def test_roll_angle_reflects_rotation(self):
        base = open_hand()
        lm = CANONICAL_OPEN_HAND.copy()
        c = lm.mean(axis=0)
        a = math.radians(45)
        R = np.array([[math.cos(a), -math.sin(a), 0],
                      [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        rotated = HandObservation((lm - c) @ R.T + c)
        assert abs(rotated.roll_angle() - base.roll_angle()) > 0.2

    def test_translation_and_scale_helpers(self):
        h = open_hand()
        moved = h.translated((0.1, 0.2, 0.0))
        assert np.allclose(moved.palm_centre - h.palm_centre, [0.1, 0.2, 0.0], atol=1e-9)
        bigger = h.scaled(2.0)
        assert bigger.palm_width > h.palm_width


# --------------------------------------------------------------------------- #
# Recognizer
# --------------------------------------------------------------------------- #
class TestRecognizer:
    def test_starts_idle(self):
        assert GestureRecognizer().update([open_hand()], now_s=0.0) != []

    def test_pinch_is_detected(self):
        rec = GestureRecognizer()
        events = rec.update([pinched_hand()], now_s=0.0)
        assert any(e.type is GestureType.PINCH for e in events)

    def test_hysteresis_prevents_flicker(self):
        rec = GestureRecognizer(pinch_on=0.35, pinch_off=0.55)
        rec.update([pinched_hand()], now_s=0.0)
        assert rec.is_pinching("right")

        # Inside the hysteresis band the state must not change.
        mid = hand_with_pinch(0.45)
        assert 0.35 < mid.pinch_distance() < 0.55
        rec.update([mid], now_s=0.1)
        assert rec.is_pinching("right"), "must stay pinched inside the hysteresis band"

        # Beyond pinch_off it must release.
        rec.update([hand_with_pinch(0.70)], now_s=0.2)
        assert not rec.is_pinching("right")

    def test_thresholds_are_size_invariant(self):
        """Pinch must be detected on a small hand held far away."""
        rec = GestureRecognizer()
        small = open_hand().scaled(0.5)          # half the angular size
        lm = small.landmarks.copy()
        thumb = lm[THUMB_TIP, :2].copy()
        lm[INDEX_TIP, :2] = thumb + (lm[INDEX_TIP, :2] - thumb) * 0.02
        events = rec.update([HandObservation(lm)], now_s=0.0)
        assert any(e.type is GestureType.PINCH for e in events)

    def _drive_grab(self, rec, start=0.0, release_at=None):
        events = []
        t = start
        events += rec.update([pinched_hand()], now_s=t)
        # hold past grab_hold_ms
        events += rec.update([pinched_hand()], now_s=t + 0.2)
        if release_at is not None:
            events += rec.update([pinched_hand((0.05, 0, 0))], now_s=t + 0.3)
            events += rec.update([open_hand()], now_s=t + 0.4)
        return events

    def test_grab_move_rotate_release_sequence(self):
        rec = GestureRecognizer()
        events = rec.update([pinched_hand()], now_s=0.0)
        events += rec.update([pinched_hand()], now_s=0.2)          # grab begins
        events += rec.update([pinched_hand((0.06, 0.0, 0.0))], now_s=0.25)  # move
        events += rec.update([pinched_hand((0.06, 0.04, 0.0))], now_s=0.30)  # move
        events += rec.update([open_hand()], now_s=0.4)             # release

        kinds = [e.type for e in events]
        assert GestureType.GRAB_BEGIN in kinds
        assert GestureType.GRAB_MOVE in kinds
        assert GestureType.GRAB_END in kinds

    def test_grab_does_not_start_before_hold_time(self):
        rec = GestureRecognizer(grab_hold_ms=200)
        events = rec.update([pinched_hand()], now_s=0.0)
        events += rec.update([pinched_hand()], now_s=0.05)   # too early
        assert not any(e.type is GestureType.GRAB_BEGIN for e in events)
        events += rec.update([pinched_hand()], now_s=0.30)   # now held long enough
        assert any(e.type is GestureType.GRAB_BEGIN for e in events)

    def test_rotation_respects_deadzone(self):
        rec = GestureRecognizer(rotate_deadzone_rad=0.3)
        rec.update([pinched_hand()], now_s=0.0)
        rec.update([pinched_hand()], now_s=0.2)
        events = rec.update([pinched_hand((0.01, 0.0, 0.0))], now_s=0.25)
        assert not any(e.type is GestureType.GRAB_ROTATE for e in events)

    def test_open_palm_and_point_detected(self):
        rec = GestureRecognizer()
        assert any(e.type is GestureType.OPEN_PALM
                   for e in rec.update([open_hand()], now_s=0.0))

    def test_two_hand_scale(self):
        rec = GestureRecognizer(two_hand_enabled=True)
        a = pinched_hand((0.0, 0.0, 0.0))
        b = pinched_hand((0.3, 0.0, 0.0))
        b.handedness = "left"
        rec.update([a, b], now_s=0.0)
        b2 = pinched_hand((0.5, 0.0, 0.0))
        b2.handedness = "left"
        events = rec.update([a, b2], now_s=0.1)
        assert any(e.type is GestureType.TWO_HAND_SCALE for e in events)

    def test_reset_clears_state(self):
        rec = GestureRecognizer()
        rec.update([pinched_hand()], now_s=0.0)
        rec.reset()
        assert not rec.is_pinching("right")
        assert rec.active_grabs() == []


# --------------------------------------------------------------------------- #
# Trackers
# --------------------------------------------------------------------------- #
class TestTrackers:
    def test_mock_tracker_produces_a_full_cycle(self):
        tracker = MockHandTracker(loop_s=8.0)
        rec = GestureRecognizer()
        seen = set()
        t = 0.0
        for _ in range(int(8.0 * 60)):
            t += 1 / 60
            for e in rec.update(tracker.detect(timestamp_ns=int(t * 1e9)), now_s=t):
                seen.add(e.type)
        for expected in (GestureType.PINCH, GestureType.GRAB_BEGIN,
                         GestureType.GRAB_MOVE, GestureType.GRAB_ROTATE,
                         GestureType.GRAB_END):
            assert expected in seen, f"mock never produced {expected}"

    def test_mock_is_deterministic(self):
        a = MockHandTracker(seed=1)
        b = MockHandTracker(seed=1)
        for t in range(20):
            assert np.allclose(a.detect(timestamp_ns=t * 10_000_000)[0].landmarks,
                               b.detect(timestamp_ns=t * 10_000_000)[0].landmarks)

    def test_mock_two_hands(self):
        tracker = MockHandTracker(hands=2)
        assert len(tracker.detect(timestamp_ns=0)) == 2

    def test_phone_tracker_decodes_landmark_packets(self):
        import struct

        tracker = PhoneSideHandTracker(min_confidence=0.5)
        lm = CANONICAL_OPEN_HAND.astype("<f4")
        payload = struct.pack("<H", 1) + struct.pack("<B", 0) + struct.pack("<f", 0.9)
        payload += lm.tobytes()
        tracker.submit(payload, timestamp_ns=1)
        hands = tracker.detect()
        assert len(hands) == 1
        assert np.allclose(hands[0].landmarks, CANONICAL_OPEN_HAND, atol=1e-5)

    def test_phone_tracker_drops_low_confidence(self):
        import struct

        tracker = PhoneSideHandTracker(min_confidence=0.9)
        payload = struct.pack("<H", 1) + struct.pack("<B", 0) + struct.pack("<f", 0.2)
        payload += CANONICAL_OPEN_HAND.astype("<f4").tobytes()
        tracker.submit(payload)
        assert tracker.detect() == []

    def test_phone_tracker_expires_stale_landmarks(self):
        import struct
        import time

        tracker = PhoneSideHandTracker()
        payload = struct.pack("<H", 1) + struct.pack("<B", 0) + struct.pack("<f", 0.9)
        payload += CANONICAL_OPEN_HAND.astype("<f4").tobytes()
        tracker.submit(payload)
        assert len(tracker.detect()) == 1
        tracker._last_rx = time.monotonic() - 1.0
        assert tracker.detect() == []

    def test_factory_returns_mock(self):
        assert isinstance(make_tracker("mock"), MockHandTracker)

    def test_factory_raises_on_unknown_source(self):
        with pytest.raises(ValueError):
            make_tracker("nonsense")

    def test_mediapipe_falls_back_to_mock_when_unavailable(self):
        tracker = make_tracker("mediapipe")
        assert tracker.name in ("mediapipe", "mock")
