"""Session lifecycle: handshake -> streaming -> (timeout -> reconnect).

Kept separate from packet parsing on purpose: the link engine owns *what a
packet means*, this module owns *whether we are talking to anyone*.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from ..shared.logging_setup import LatencyHistogram, get_logger

log = get_logger("net.session")


class SessionState(Enum):
    IDLE = "idle"
    HANDSHAKING = "handshaking"
    CONNECTED = "connected"
    STREAMING = "streaming"
    TIMEOUT = "timeout"
    CLOSED = "closed"


@dataclass
class PeerStats:
    """Everything the operator needs to judge link quality in one place."""

    rtt_ms: float = 0.0
    jitter_ms: float = 0.0
    packets_received: int = 0
    packets_lost: int = 0
    packets_out_of_order: int = 0
    duplicate_packets: int = 0
    bytes_received: int = 0
    updaterate_hz: float = 0.0
    loss_ratio: float = 0.0
    latency: LatencyHistogram = field(default_factory=LatencyHistogram)
    _last_seq: Optional[int] = None
    _next_expected: Optional[int] = None
    _rtt_ewma: Optional[float] = None

    def on_packet(self, seq: int, size: int, now_s: float) -> None:
        self.packets_received += 1
        self.bytes_received += size
        if self._last_seq is not None:
            gap = (seq - self._last_seq) & 0xFFFFFFFF
            if gap == 0:
                self.duplicate_packets += 1
            elif gap > 1:
                if gap < 1000:  # ignore absurd jumps (resets)
                    self.packets_lost += gap - 1
            elif gap == 0xFFFFFFFF:
                self.packets_out_of_order += 1
        self._last_seq = seq
        expected = self.packets_received + self.packets_lost
        self.loss_ratio = self.packets_lost / expected if expected else 0.0

    def on_rtt(self, rtt_ms: float) -> None:
        self.latency.add(rtt_ms)
        a = 0.2
        self._rtt_ewma = rtt_ms if self._rtt_ewma is None else (1 - a) * self._rtt_ewma + a * rtt_ms
        self.rtt_ms = self._rtt_ewma
        self.jitter_ms = self.latency.stats()["jitter"]

    def reset(self) -> None:
        self.packets_lost = 0
        self._last_seq = None


@dataclass
class Session:
    """Tracks liveness and drives reconnection with exponential backoff."""

    timeout_ms: int = 3000
    heartbeat_ms: int = 500
    state: SessionState = SessionState.IDLE
    peer: Optional[tuple] = None
    session_id: int = 0
    stats: PeerStats = field(default_factory=PeerStats)
    last_rx_s: float = 0.0
    last_tx_s: float = 0.0
    reconnect_attempts: int = 0
    connect_since_s: float = 0.0

    def touch(self, now_s: Optional[float] = None) -> None:
        self.last_rx_s = time.monotonic() if now_s is None else now_s
        if self.state in (SessionState.IDLE, SessionState.HANDSHAKING, SessionState.TIMEOUT):
            self.state = SessionState.CONNECTED
            self.connect_since_s = self.last_rx_s
            self.reconnect_attempts = 0
            log.info("peer connected: %s", self.peer)

    def mark_streaming(self, now_s: Optional[float] = None) -> None:
        if self.state == SessionState.CONNECTED:
            self.state = SessionState.STREAMING
            self.connect_since_s = time.monotonic() if now_s is None else now_s

    def check_timeout(self, now_s: Optional[float] = None) -> bool:
        if self.state in (SessionState.IDLE, SessionState.CLOSED):
            return False
        now = time.monotonic() if now_s is None else now_s
        if self.last_rx_s and (now - self.last_rx_s) * 1000.0 > self.timeout_ms:
            if self.state != SessionState.TIMEOUT:
                log.warning("peer timed out after %.0f ms",
                            (now - self.last_rx_s) * 1000.0)
            self.state = SessionState.TIMEOUT
            self.reconnect_attempts += 1
            self.stats.reset()
            return True
        return False

    def should_send_heartbeat(self, now_s: Optional[float] = None) -> bool:
        now = time.monotonic() if now_s is None else now_s
        return (now - self.last_tx_s) * 1000.0 >= self.heartbeat_ms

    def backoff_ms(self, base: float = 250.0, cap: float = 5000.0) -> float:
        return min(cap, base * (2 ** max(0, self.reconnect_attempts - 1)))

    def is_alive(self) -> bool:
        return self.state in (SessionState.CONNECTED, SessionState.STREAMING)

    def describe(self) -> str:
        return (
            f"{self.state.value} peer={self.peer} rtt={self.stats.rtt_ms:.1f}ms "
            f"loss={self.stats.loss_ratio * 100:.1f}% "
            f"rx={self.stats.packets_received} lost={self.stats.packets_lost}"
        )
