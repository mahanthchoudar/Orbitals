"""Structured logging + lightweight performance counters.

Dependency-free: a compact JSON formatter and a ring-buffer latency
histogram shared by the Mac server and the tests.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from collections import deque
from typing import Deque, Optional

_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": round(record.created, 4),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        for key in ("seq", "latency_ms", "fps", "session"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        return json.dumps(payload, separators=(",", ":"))


def configure(level: str = "INFO", json_logs: bool = False,
              stream=sys.stderr) -> logging.Logger:
    root = logging.getLogger("vrlink")
    root.handlers.clear()
    handler = logging.StreamHandler(stream)
    if json_logs:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                              datefmt="%H:%M:%S")
        )
    root.addHandler(handler)
    root.setLevel(_LEVELS.get(level.upper(), logging.INFO))
    root.propagate = False
    return root


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"vrlink.{name}")


class LatencyHistogram:
    """Rolling window of samples with p50/p95/p99 and jitter."""

    def __init__(self, window: int = 512):
        self.samples: Deque[float] = deque(maxlen=window)

    def add(self, value: float) -> None:
        self.samples.append(float(value))

    def clear(self) -> None:
        self.samples.clear()

    def __len__(self) -> int:
        return len(self.samples)

    def percentile(self, p: float) -> float:
        if not self.samples:
            return 0.0
        ordered = sorted(self.samples)
        idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
        return ordered[idx]

    def stats(self) -> dict:
        if not self.samples:
            return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "jitter": 0.0}
        mean = sum(self.samples) / len(self.samples)
        var = sum((s - mean) ** 2 for s in self.samples) / len(self.samples)
        return {
            "n": len(self.samples),
            "mean": round(mean, 3),
            "p50": round(self.percentile(50), 3),
            "p95": round(self.percentile(95), 3),
            "p99": round(self.percentile(99), 3),
            "jitter": round(var ** 0.5, 3),
        }


class RateMeter:
    """Counts events and reports a smoothed rate in Hz."""

    def __init__(self, half_life_s: float = 1.0):
        self.half_life = half_life_s
        self.last_ts: Optional[float] = None
        self.rate = 0.0
        self.count = 0

    def tick(self, now: Optional[float] = None) -> float:
        now = time.monotonic() if now is None else now
        self.count += 1
        if self.last_ts is not None:
            dt = max(1e-6, now - self.last_ts)
            inst = 1.0 / dt
            alpha = 1.0 - 0.5 ** (dt / self.half_life)
            self.rate = self.rate * (1 - alpha) + inst * alpha if self.rate else inst
        self.last_ts = now
        return self.rate
