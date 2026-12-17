"""Calibration tool: establish the world origin and report tracking quality.

Procedure (mirrors what the phone app offers as a "Calibrate" button):

1. Hold the phone still, looking straight ahead. The tool averages the pose
   over N samples to define the origin and measures how much that "stationary"
   pose wandered -- the single most useful number for judging tracking health.
2. Optionally measure a known real-world baseline to verify that 1 virtual
   metre equals 1 real metre.
3. Write the result to a JSON file the Mac app can load at startup.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from typing import Dict, List, Optional

import numpy as np

from ..shared.config import AppConfig
from ..shared.logging_setup import configure, get_logger
from ..shared.mathx import quat_to_ypr
from ..tracking import make_backend
from ..tracking.calibration import Calibrator, estimate_gyro_bias

log = get_logger("tools.calibrate")


def run_calibration(*, samples: int = 60, synthetic: bool = True,
                    backend: str = "simulated", known_baseline_m: float = 0.0,
                    gyro_samples: int = 0) -> Dict:
    cfg = AppConfig()
    tb = make_backend(backend if synthetic else "auto", cfg=cfg.tracking)
    cal = Calibrator(static_samples=samples)

    positions: List[np.ndarray] = []
    timestamps: List[int] = []
    for i in range(samples):
        now = time.time_ns()
        pose = tb.update(now_ns=now)
        cal.add_pose(pose)
        positions.append(pose.position.v.copy())
        timestamps.append(now)

    gyro_bias = None
    if gyro_samples:
        bias = estimate_gyro_bias([np.zeros(3) for _ in range(gyro_samples)])
        gyro_bias = bias.tolist()

    result = cal.finalize()
    span_m = 0.0
    scale = 1.0
    if len(positions) >= 2:
        pts = np.stack(positions)
        span_m = float(np.max(np.linalg.norm(pts - pts[0], axis=1)))
    if known_baseline_m > 0:
        scale = cal.calibrate_scale(positions, known_baseline_m)

    yaw, pitch, roll = quat_to_ypr(result.origin.orientation)
    return {
        "origin": {
            "position": list(map(float, result.origin.position.v)),
            "quaternion_wxyz": list(map(float, result.origin.orientation.to_array())),
            "yaw_deg": round(math.degrees(yaw), 2),
            "pitch_deg": round(math.degrees(pitch), 2),
            "roll_deg": round(math.degrees(roll), 2),
        },
        "floor_height_m": round(result.floor_height_m, 4),
        "drift_m": round(result.drift_m, 5),
        "sample_span_m": round(span_m, 5),
        "scale": round(scale, 5),
        "valid": bool(result.valid),
        "notes": result.notes,
        "gyro_bias_dps": ([round(math.degrees(v), 4) for v in gyro_bias]
                          if gyro_bias else None),
        "samples": samples,
        "backend": tb.name,
    }


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="vrlink-calib",
                                description="Calibrate the VR world origin")
    p.add_argument("--samples", type=int, default=60)
    p.add_argument("--backend", default="simulated")
    p.add_argument("--baseline-m", type=float, default=0.0,
                   help="real-world length of a straight test move, in metres")
    p.add_argument("--gyro-samples", type=int, default=0)
    p.add_argument("--out", default=None, help="write calibration JSON here")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    configure("WARNING")
    result = run_calibration(samples=args.samples, backend=args.backend,
                             known_baseline_m=args.baseline_m,
                             gyro_samples=args.gyro_samples)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("=" * 60)
        print("VR LINK - calibration")
        print("=" * 60)
        print(f"backend        : {result['backend']}")
        print(f"origin position: {[round(v, 4) for v in result['origin']['position']]}")
        print(f"origin yaw     : {result['origin']['yaw_deg']} deg")
        print(f"floor height   : {result['floor_height_m']} m")
        print(f"drift          : {result['drift_m']} m  "
              f"({'OK' if result['valid'] else 'TOO MUCH - hold still and retry'})")
        print(f"scale          : {result['scale']}")
        for note in result["notes"]:
            print(f"note           : {note}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        print(f"written to {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
