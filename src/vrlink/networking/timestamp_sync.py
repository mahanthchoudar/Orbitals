"""Timestamp synchronization between phone and Mac.

Handles clock synchronization between phone and Mac using NTP-style
algorithm with RTT measurement and clock offset estimation.
"""
from __future__ import annotations

import time
import threading
from dataclasses import dataclass, field
from typing import Optional, List
from collections import deque

from ..shared.logging_setup import get_logger

log = get_logger("networking.timestamp_sync")


@dataclass
class TimestampSample:
    """A single timestamp exchange sample."""
    t1: int      # Phone send time (phone clock)
    t2: int      # Mac receive time (Mac clock)
    t3: int      # Mac send time (Mac clock)
    t4: int      # Phone receive time (phone clock)
    rtt_ns: int  # Round-trip time in nanoseconds
    offset_ns: int  # Estimated clock offset (Mac - Phone)


@dataclass
class ClockSyncState:
    """Current clock synchronization state."""
    offset_ns: int = 0          # Estimated offset (Mac - Phone) in nanoseconds
    offset_std_ns: float = 0.0  # Standard deviation of offset estimates
    rtt_ns: int = 0             # Current RTT estimate in nanoseconds
    samples_count: int = 0      # Number of samples used
    last_update_ns: int = 0     # Last successful sync timestamp


class TimestampSynchronizer:
    """Synchronizes clocks between phone and Mac using NTP-style algorithm.

    The synchronizer runs on both phone and Mac, exchanging timestamped
    messages to estimate clock offset and round-trip time.
    """

    def __init__(self, is_phone: bool = True, window_size: int = 10):
        self.is_phone = is_phone
        self.window_size = window_size
        self._lock = threading.RLock()

        # Sample history for offset estimation
        self._samples: deque = deque(maxlen=window_size)
        self._state = ClockSyncState()

        # Sync parameters
        self._sync_interval_ns = 1_000_000_000  # 1 second
        self._min_samples = 3
        self._max_offset_std_ns = 500_000  # 0.5ms max std deviation

        # Callbacks
        self.on_sync_update: Optional[Callable[[ClockSyncState], None]] = None

    @property
    def is_synchronized(self) -> bool:
        """Check if clocks are sufficiently synchronized."""
        with self._lock:
            return (self._state.samples_count >= self._min_samples and
                    self._state.offset_std_ns < self._max_offset_std_ns)

    @property
    def offset_ns(self) -> int:
        """Get current estimated clock offset (Mac - Phone) in nanoseconds."""
        with self._lock:
            return self._state.offset_ns

    @property
    def rtt_ns(self) -> int:
        """Get current RTT estimate in nanoseconds."""
        with self._lock:
            return self._state.rtt_ns

    def convert_to_mac_time(self, phone_time_ns: int) -> int:
        """Convert phone timestamp to estimated Mac timestamp."""
        return phone_time_ns + self.offset_ns

    def convert_to_phone_time(self, mac_time_ns: int) -> int:
        """Convert Mac timestamp to estimated phone timestamp."""
        return mac_time_ns - self.offset_ns

    # Phone-side: send sync request and process response
    def create_sync_request(self) -> dict:
        """Create a timestamp synchronization request (phone side)."""
        t1 = time.time_ns()
        return {
            'type': 'sync_request',
            't1': t1,
            'seq': self._next_seq(),
        }

    def process_sync_response(self, response: dict) -> None:
        """Process sync response from Mac (phone side)."""
        t4 = time.time_ns()
        t1 = response.get('t1', 0)
        t2 = response.get('t2', 0)
        t3 = response.get('t3', 0)

        if not all([t1, t2, t3]):
            return

        # NTP-style offset and RTT calculation
        # offset = ((t2 - t1) + (t3 - t4)) / 2
        # rtt = (t4 - t1) - (t3 - t2)
        offset = ((t2 - t1) + (t3 - t4)) // 2
        rtt = (t4 - t1) - (t3 - t2)

        if rtt < 0:
            return  # Invalid sample

        self._add_sample(offset, rtt, t4)

    def process_sync_request(self, request: dict) -> dict:
        """Process sync request from phone and generate response (Mac side)."""
        t2 = time.time_ns()
        t1 = request.get('t1', 0)

        # Send response immediately
        t3 = time.time_ns()

        return {
            'type': 'sync_response',
            't1': t1,
            't2': t2,
            't3': t3,
            'seq': request.get('seq', 0),
        }

    def _add_sample(self, offset_ns: int, rtt_ns: int, timestamp_ns: int) -> None:
        """Add a new offset/RTT sample and update state."""
        with self._lock:
            sample = TimestampSample(
                t1=0, t2=0, t3=0, t4=timestamp_ns,
                rtt_ns=rtt_ns, offset_ns=offset_ns
            )
            self._samples.append(sample)

            # Update state using median filter for robustness
            if len(self._samples) >= self._min_samples:
                offsets = [s.offset_ns for s in self._samples]
                rtts = [s.rtt_ns for s in self._samples]

                # Use median for robustness against outliers
                offsets_sorted = sorted(offsets)
                rtts_sorted = sorted(rtts)

                n = len(offsets_sorted)
                if n % 2 == 1:
                    median_offset = offsets_sorted[n // 2]
                    median_rtt = rtts_sorted[n // 2]
                else:
                    median_offset = (offsets_sorted[n // 2 - 1] + offsets_sorted[n // 2]) // 2
                    median_rtt = (rtts_sorted[n // 2 - 1] + rtts_sorted[n // 2]) // 2

                # Calculate standard deviation
                mean_offset = sum(offsets) / len(offsets)
                variance = sum((x - mean_offset) ** 2 for x in offsets) / len(offsets)
                offset_std = (variance ** 0.5)

                self._state = ClockSyncState(
                    offset_ns=int(median_offset),
                    offset_std_ns=offset_std,
                    rtt_ns=int(median_rtt),
                    samples_count=len(self._samples),
                    last_update_ns=time.time_ns()
                )

                if self.on_sync_update:
                    self.on_sync_update(self._state)

    def get_state(self) -> ClockSyncState:
        """Get current synchronization state."""
        with self._lock:
            return ClockSyncState(
                offset_ns=self._state.offset_ns,
                offset_std_ns=self._state.offset_std_ns,
                rtt_ns=self._state.rtt_ns,
                samples_count=self._state.samples_count,
                last_update_ns=self._state.last_update_ns
            )

    def _next_seq(self) -> int:
        """Generate next sequence number."""
        self._seq = (self._seq + 1) & 0xFFFFFFFF
        return self._seq

    def reset(self) -> None:
        """Reset synchronization state."""
        with self._lock:
            self._samples.clear()
            self._state = ClockSyncState()
            self._seq = 0


# Phone-side sync manager
class PhoneTimestampSync:
    """Manages timestamp synchronization on the phone side."""

    def __init__(self, transport, sync_callback=None):
        self.transport = transport
        self.sync = TimestampSynchronizer(is_phone=True)
        self.sync.on_sync_update = sync_callback or self._on_sync_update
        self._running = False
        self._thread = None
        self._lock = threading.RLock()

    def _on_sync_update(self, state: ClockSyncState) -> None:
        """Callback when sync state updates."""
        # Log sync status
        if state.samples_count >= 3:
            offset_ms = state.offset_ns / 1_000_000
            rtt_ms = state.rtt_ns / 1_000_000
            # log.debug(f"Clock sync: offset={offset_ms:.2f}ms RTT={rtt_ms:.2f}ms")

    def start(self) -> bool:
        """Start periodic synchronization."""
        with self._lock:
            if self._running:
                return True
            self._running = True
            self._thread = threading.Thread(target=self._sync_loop, name="phone-sync", daemon=True)
            self._thread.start()
            return True

    def stop(self) -> None:
        with self._lock:
            self._running = False
            if self._thread:
                self._thread.join(timeout=1.0)
                self._thread = None

    def _sync_loop(self) -> None:
        while self._running:
            try:
                # Send sync request
                request = self.sync.create_sync_request()
                self.transport.send(USBFrame(
                    channel=USBChannel.DIAGNOSTIC,
                    sequence=0,
                    timestamp_ns=time.time_ns(),
                    payload=json.dumps(request).encode('utf-8'),
                    flags=0
                ))

                # Wait for response (handled by transport callback)
                time.sleep(1.0)  # Sync every second

            except Exception as e:
                log.error(f"Sync loop error: {e}")
                time.sleep(1.0)

    def get_mac_time(self, phone_time_ns: int) -> int:
        """Convert phone timestamp to estimated Mac timestamp."""
        return self.sync.convert_to_mac_time(phone_time_ns)


# Mac-side sync manager
class MacTimestampSync:
    """Manages timestamp synchronization on the Mac side."""

    def __init__(self, transport):
        self.transport = transport
        self.sync = TimestampSynchronizer(is_phone=False)
        self._running = False
        self._lock = threading.RLock()

    def start(self) -> bool:
        """Start listening for sync requests."""
        with self._lock:
            if self._running:
                return True
            self._running = True
            # Register callback for DIAGNOSTIC channel
            return True

    def stop(self) -> None:
        with self._lock:
            self._running = False

    def handle_sync_request(self, request: dict) -> dict:
        """Handle incoming sync request from phone."""
        return self.sync.process_sync_request(request)

    def get_phone_time(self, mac_time_ns: int) -> int:
        """Convert Mac timestamp to estimated phone timestamp."""
        return self.sync.convert_to_phone_time(mac_time_ns)


# Export
__all__ = [
    'TimestampSynchronizer',
    'ClockSyncState',
    'TimestampSample',
    'PhoneTimestampSync',
    'MacTimestampSync',
]