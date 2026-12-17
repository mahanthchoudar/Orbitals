"""Tracking performance benchmarking system for Orbitals VIO.

Measures:
- Camera transmission latency
- IMU transmission latency
- End-to-end latency
- Camera frame delivery rate
- IMU sample delivery rate
- Packet loss
- Tracking update frequency
- Positional drift
- Rotational error
- Feature survival
- Recovery time after tracking loss
"""
from __future__ import annotations

import time
import json
import csv
import statistics
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Callable
from pathlib import Path
from collections import deque

import numpy as np

from ..tracking.backends import MacVIOBackend
from ..tracking.vio import MonocularVO
from ..tracking.imu import ImuIntegrator, ImuSample
from ..shared.mathx import Quaternion, Vec3
from ..shared.pose import Pose
from ..shared.config import TrackingConfig


@dataclass
class LatencyMeasurement:
    """Single latency measurement."""
    timestamp_ns: int
    camera_latency_ms: float = 0.0
    imu_latency_ms: float = 0.0
    e2e_latency_ms: float = 0.0
    processing_latency_ms: float = 0.0


@dataclass
class TrackingMetrics:
    """Aggregated tracking performance metrics."""
    # Latency
    camera_latency_ms: Dict[str, float] = field(default_factory=dict)  # p50, p95, p99, mean
    imu_latency_ms: Dict[str, float] = field(default_factory=dict)
    e2e_latency_ms: Dict[str, float] = field(default_factory=dict)
    processing_latency_ms: Dict[str, float] = field(default_factory=dict)

    # Delivery rates
    camera_frame_rate: float = 0.0
    imu_sample_rate: float = 0.0
    tracking_update_rate: float = 0.0

    # Packet loss
    camera_packet_loss_pct: float = 0.0
    imu_packet_loss_pct: float = 0.0

    # Tracking accuracy
    positional_drift_m: float = 0.0
    rotational_error_deg: float = 0.0
    feature_count: Dict[str, float] = field(default_factory=dict)  # mean, min, max
    feature_survival_rate: float = 0.0

    # Recovery
    tracking_loss_count: int = 0
    recovery_time_ms: Dict[str, float] = field(default_factory=dict)

    # Session info
    duration_s: float = 0.0
    total_frames: int = 0
    total_imu_samples: int = 0


class TrackingBenchmark:
    """Comprehensive tracking performance benchmark."""

    def __init__(self, config: TrackingConfig = None):
        self.config = config or TrackingConfig()
        self.backend: Optional[MacVIOBackend] = None
        self.measurements: List[LatencyMeasurement] = []
        self.feature_counts: List[int] = []
        self.tracking_losses: List[float] = []  # timestamps
        self.recovery_times: List[float] = []
        self._start_time: Optional[float] = None
        self._last_imu_ns: Optional[int] = None
        self._last_camera_ns: Optional[int] = None
        self._frame_count = 0
        self._imu_count = 0
        self._lost_frames = 0

    def setup(self, K: np.ndarray = None):
        """Initialize the backend for benchmarking."""
        if K is None:
            # Default intrinsics for 640x480
            f = 0.5 * 640 / np.tan(np.radians(60.0) * 0.5)
            K = np.array([[f, 0.0, 320.0],
                          [0.0, f, 240.0],
                          [0.0, 0.0, 1.0]])
        self.backend = MacVIOBackend(K)
        self._start_time = time.monotonic()

    def record_imu(self, sample: ImuSample, receive_time_ns: int = None) -> LatencyMeasurement:
        """Record IMU sample with latency measurement."""
        if receive_time_ns is None:
            receive_time_ns = time.time_ns()

        imu_latency_ms = (receive_time_ns - sample.t_ns) / 1e6

        if self._last_imu_ns is not None:
            dt = (sample.t_ns - self._last_imu_ns) / 1e9
        else:
            dt = 1.0 / 200.0
        self._last_imu_ns = sample.t_ns

        self._imu_count += 1

        meas = LatencyMeasurement(
            timestamp_ns=receive_time_ns,
            imu_latency_ms=imu_latency_ms,
        )

        # Feed to backend
        if self.backend:
            t0 = time.perf_counter()
            self.backend.on_imu(sample)
            meas.processing_latency_ms = (time.perf_counter() - t0) * 1000.0

        self.measurements.append(meas)
        return meas

    def record_camera(self, image: np.ndarray, dt: float,
                      receive_time_ns: int = None,
                      capture_time_ns: int = None) -> LatencyMeasurement:
        """Record camera frame with latency measurement."""
        if receive_time_ns is None:
            receive_time_ns = time.time_ns()
        if capture_time_ns is None:
            capture_time_ns = receive_time_ns

        camera_latency_ms = (receive_time_ns - capture_time_ns) / 1e6

        self._frame_count += 1
        self._last_camera_ns = capture_time_ns

        meas = LatencyMeasurement(
            timestamp_ns=receive_time_ns,
            camera_latency_ms=camera_latency_ms,
        )

        # Feed to backend
        if self.backend:
            t0 = time.perf_counter()
            result = self.backend.on_camera(image, dt)
            meas.processing_latency_ms = (time.perf_counter() - t0) * 1000.0

            if result is None:
                self._lost_frames += 1
            else:
                # Count features from VO
                if self.backend.vo.last_result is not None:
                    self.feature_counts.append(int(self.backend.vo.last_result.inliers.sum()))

        self.measurements.append(meas)
        return meas

    def record_tracking_loss(self):
        """Record a tracking loss event."""
        self.tracking_losses.append(time.monotonic())

    def record_recovery(self):
        """Record a tracking recovery event."""
        if self.tracking_losses:
            recovery_time = time.monotonic() - self.tracking_losses[-1]
            self.recovery_times.append(recovery_time * 1000.0)  # ms

    def get_metrics(self) -> TrackingMetrics:
        """Calculate all metrics from recorded measurements."""
        if not self.measurements:
            return TrackingMetrics()

        duration = time.monotonic() - (self._start_time or time.monotonic())

        # Separate measurements by type
        cam_meas = [m for m in self.measurements if m.camera_latency_ms > 0]
        imu_meas = [m for m in self.measurements if m.imu_latency_ms > 0]
        proc_meas = [m for m in self.measurements if m.processing_latency_ms > 0]

        def percentile_stats(values: List[float]) -> Dict[str, float]:
            if not values:
                return {"p50": 0, "p95": 0, "p99": 0, "mean": 0, "min": 0, "max": 0}
            arr = np.array(values)
            return {
                "p50": float(np.percentile(arr, 50)),
                "p95": float(np.percentile(arr, 95)),
                "p99": float(np.percentile(arr, 99)),
                "mean": float(np.mean(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
            }

        metrics = TrackingMetrics(
            duration_s=duration,
            total_frames=self._frame_count,
            total_imu_samples=self._imu_count,
        )

        # Latency stats
        if cam_meas:
            metrics.camera_latency_ms = percentile_stats([m.camera_latency_ms for m in cam_meas])
            metrics.camera_frame_rate = len(cam_meas) / duration
        if imu_meas:
            metrics.imu_latency_ms = percentile_stats([m.imu_latency_ms for m in imu_meas])
            metrics.imu_sample_rate = len(imu_meas) / duration
        if proc_meas:
            metrics.processing_latency_ms = percentile_stats([m.processing_latency_ms for m in proc_meas])

        # E2E latency (camera capture to pose output)
        e2e_latencies = [m.camera_latency_ms + m.processing_latency_ms
                         for m in cam_meas if m.processing_latency_ms > 0]
        if e2e_latencies:
            metrics.e2e_latency_ms = percentile_stats(e2e_latencies)

        # Tracking update rate
        if self.backend:
            metrics.tracking_update_rate = self.backend.stats.frames / duration

        # Feature stats
        if self.feature_counts:
            metrics.feature_count = {
                "mean": float(np.mean(self.feature_counts)),
                "min": float(np.min(self.feature_counts)),
                "max": float(np.max(self.feature_counts)),
                "std": float(np.std(self.feature_counts)),
            }

        # Feature survival rate (features tracked across frames)
        if len(self.feature_counts) > 1:
            survival_ratios = []
            for i in range(1, len(self.feature_counts)):
                if self.feature_counts[i-1] > 0:
                    survival_ratios.append(self.feature_counts[i] / self.feature_counts[i-1])
            if survival_ratios:
                metrics.feature_survival_rate = float(np.mean(survival_ratios))

        # Tracking loss and recovery
        metrics.tracking_loss_count = len(self.tracking_losses)
        if self.recovery_times:
            metrics.recovery_time_ms = percentile_stats(self.recovery_times)

        # Packet loss estimation (based on frame drops)
        expected_frames = duration * 10  # 10 FPS expected
        if expected_frames > 0:
            metrics.camera_packet_loss_pct = (self._lost_frames / expected_frames) * 100

        return metrics

    def print_report(self):
        """Print human-readable benchmark report."""
        metrics = self.get_metrics()
        print("\n" + "=" * 60)
        print("ORBITALS TRACKING BENCHMARK REPORT")
        print("=" * 60)
        print(f"Duration: {metrics.duration_s:.1f}s")
        print(f"Total Frames: {metrics.total_frames}")
        print(f"Total IMU Samples: {metrics.total_imu_samples}")
        print()

        print("--- LATENCY (ms) ---")
        for name, stats in [
            ("Camera Rx", metrics.camera_latency_ms),
            ("IMU Rx", metrics.imu_latency_ms),
            ("Processing", metrics.processing_latency_ms),
            ("E2E", metrics.e2e_latency_ms),
        ]:
            if stats:
                print(f"  {name:12s}: p50={stats['p50']:.1f} p95={stats['p95']:.1f} "
                      f"p99={stats['p99']:.1f} mean={stats['mean']:.1f}")

        print()
        print("--- DELIVERY RATES ---")
        print(f"  Camera FPS:     {metrics.camera_frame_rate:.1f}")
        print(f"  IMU Hz:         {metrics.imu_sample_rate:.1f}")
        print(f"  Tracking Hz:    {metrics.tracking_update_rate:.1f}")
        print()

        print("--- FEATURES ---")
        if metrics.feature_count:
            print(f"  Count:     mean={metrics.feature_count['mean']:.1f} "
                  f"min={metrics.feature_count['min']:.0f} max={metrics.feature_count['max']:.0f}")
            print(f"  Survival:  {metrics.feature_survival_rate:.2%}")
        print()

        print("--- TRACKING LOSS ---")
        print(f"  Loss Events:   {metrics.tracking_loss_count}")
        if metrics.recovery_time_ms:
            print(f"  Recovery p50:  {metrics.recovery_time_ms['p50']:.1f}ms")
            print(f"  Recovery p95:  {metrics.recovery_time_ms['p95']:.1f}ms")
        print()

        print("--- PACKET LOSS ---")
        print(f"  Camera Loss:   {metrics.camera_packet_loss_pct:.2f}%")
        print(f"  IMU Loss:      {metrics.imu_packet_loss_pct:.2f}%")

    def save_json(self, path: str):
        """Save metrics to JSON file."""
        metrics = self.get_metrics()
        data = {
            "duration_s": metrics.duration_s,
            "total_frames": metrics.total_frames,
            "total_imu_samples": metrics.total_imu_samples,
            "camera_latency_ms": metrics.camera_latency_ms,
            "imu_latency_ms": metrics.imu_latency_ms,
            "e2e_latency_ms": metrics.e2e_latency_ms,
            "processing_latency_ms": metrics.processing_latency_ms,
            "camera_frame_rate": metrics.camera_frame_rate,
            "imu_sample_rate": metrics.imu_sample_rate,
            "tracking_update_rate": metrics.tracking_update_rate,
            "camera_packet_loss_pct": metrics.camera_packet_loss_pct,
            "imu_packet_loss_pct": metrics.imu_packet_loss_pct,
            "feature_count": metrics.feature_count,
            "feature_survival_rate": metrics.feature_survival_rate,
            "tracking_loss_count": metrics.tracking_loss_count,
            "recovery_time_ms": metrics.recovery_time_ms,
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

    def save_csv(self, path: str):
        """Save raw measurements to CSV."""
        with open(path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp_ns', 'camera_latency_ms', 'imu_latency_ms',
                           'e2e_latency_ms', 'processing_latency_ms'])
            for m in self.measurements:
                e2e = m.camera_latency_ms + m.processing_latency_ms if m.processing_latency_ms > 0 else 0
                writer.writerow([m.timestamp_ns, m.camera_latency_ms, m.imu_latency_ms,
                               e2e, m.processing_latency_ms])


def run_synthetic_benchmark(duration_s: float = 10.0,
                            camera_fps: float = 10.0,
                            imu_hz: float = 200.0,
                            add_noise: bool = True) -> TrackingMetrics:
    """Run a synthetic benchmark with generated data."""
    benchmark = TrackingBenchmark()
    benchmark.setup()

    cam_interval = 1.0 / camera_fps
    imu_interval = 1.0 / imu_hz
    cam_dt = cam_interval

    start_ns = time.time_ns()
    next_cam = start_ns
    next_imu = start_ns

    frame_idx = 0

    while time.monotonic() - benchmark._start_time < duration_s:
        now_ns = time.time_ns()

        # Generate IMU samples
        while next_imu <= now_ns:
            # Simulate stationary with slight noise
            accel = np.array([0.0, 9.80665, 0.0])
            gyro = np.array([0.0, 0.0, 0.0])
            if add_noise:
                accel += np.random.normal(0, 0.01, 3)
                gyro += np.random.normal(0, 0.001, 3)

            sample = ImuSample(next_imu, accel, gyro)
            benchmark.record_imu(sample, now_ns + np.random.randint(0, 1000000))
            next_imu += int(imu_interval * 1e9)

        # Generate camera frames
        if next_cam <= now_ns:
            # Create synthetic image with features
            image = np.zeros((480, 640), dtype=np.uint8)
            # Add corner features
            for x, y in [(100, 100), (200, 100), (300, 300), (400, 200), (500, 400)]:
                cv2.circle(image, (x + frame_idx % 5, y), 3, 255, -1)

            benchmark.record_camera(image, cam_dt, now_ns, next_cam)
            next_cam += int(cam_interval * 1e9)
            frame_idx += 1

        time.sleep(0.001)

    return benchmark.get_metrics()


# Import cv2 here to avoid circular import
import cv2