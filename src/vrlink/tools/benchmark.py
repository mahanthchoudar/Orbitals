"""Performance benchmark: where do the milliseconds actually go?

Measures the render pipeline (prediction, both eyes, lens warp) for each
renderer and eye resolution, and reports throughput against the 30 FPS budget.
This is the tool that answers "are we meeting the target" with numbers rather
than optimism.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import Dict, List, Optional

import numpy as np

from ..app.scene_builder import build_demo_scene
from ..renderer import make_renderer
from ..shared.config import AppConfig
from ..shared.logging_setup import LatencyHistogram, configure, get_logger
from ..shared.pose import Pose
from ..shared.mathx import Quaternion
from ..tracking import make_backend
from ..vr.lens import LensModel, identity_lens
from ..vr.pipeline import FramePipeline

log = get_logger("tools.benchmark")


def benchmark_pipeline(*, renderer: str = "software", frames: int = 30,
                       eye_size: Optional[int] = None, lens: bool = False,
                       warmup: int = 3) -> Dict:
    cfg = AppConfig()
    if eye_size:
        size = int(eye_size)
        cfg.render.eye_width = size
        cfg.render.eye_height = min(size, cfg.display.panel_height_px)
        cfg.display.per_eye_width_px = size
        cfg.display.per_eye_height_px = cfg.render.eye_height
    cfg.validate()

    scene, physics, _ = build_demo_scene(with_physics=True)
    rv = make_renderer(renderer, cfg=cfg.render)
    tracking = make_backend("simulated")
    model = (LensModel(*cfg.display.lens_distortion_k, cfg.display.chromatic_aberration)
             if lens else identity_lens())
    pipe = FramePipeline(cfg, scene, rv, tracking, lens=model)

    head = Pose(np.array([0.0, 1.0, 0.0]), Quaternion.identity())
    total = LatencyHistogram()
    # Warmup: first frames pay cache and allocation costs.
    for _ in range(warmup):
        pipe.render_frame(head, timestamp_ns=time.time_ns(), drop_if_stale=False)

    for i in range(frames):
        head = Pose(np.array([0.05 * np.sin(i * 0.2), 1.0, 0.0]), Quaternion.identity())
        t0 = time.perf_counter()
        pipe.render_frame(head, timestamp_ns=time.time_ns(), drop_if_stale=False)
        total.add((time.perf_counter() - t0) * 1000.0)

    budget = 1000.0 / cfg.display.target_fps
    stats = total.stats()
    out = {
        "renderer": rv.name,
        "eye_size": f"{cfg.render.eye_width}x{cfg.render.eye_height}",
        "composite": f"{cfg.frame_width if hasattr(cfg, 'frame_width') else 2 * cfg.render.eye_width}x{cfg.render.eye_height}",
        "lens_correction": lens,
        "frames": frames,
        "pipeline_ms": stats,
        "budget_ms": round(budget, 2),
        "headroom_ms": round(budget - stats["p50"], 2),
        "meets_30fps": stats["p95"] < budget,
        "implied_fps": round(1000.0 / max(1e-6, stats["mean"]), 1) if stats["mean"] else 0.0,
        "last_stages": pipe.last_timings.as_dict(),
    }
    return out


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="vrlink-bench",
                                description="Benchmark the VR render pipeline")
    p.add_argument("--renderer", default="software",
                   choices=["software", "blender", "null"])
    p.add_argument("--frames", type=int, default=30)
    p.add_argument("--eye-size", type=int, default=None,
                   help="per-eye width (height follows the panel)")
    p.add_argument("--lens", action="store_true", help="enable lens correction")
    p.add_argument("--all", action="store_true", help="sweep renderers and sizes")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    configure("WARNING")

    if args.all:
        rows = []
        for renderer in ("null", "software", "blender"):
            for size in (None, 320, 480, 640):
                for lens in (False, True):
                    try:
                        rows.append(benchmark_pipeline(renderer=renderer, frames=8,
                                                       eye_size=size, lens=lens,
                                                       warmup=1))
                    except Exception as exc:  # pragma: no cover
                        rows.append({"renderer": renderer, "eye_size": size,
                                     "error": str(exc)})
        if args.json:
            print(json.dumps(rows, indent=2, default=str))
        else:
            print(f"{'renderer':<10}{'eye':<10}{'lens':<6}{'p50 ms':<9}{'p95 ms':<9}{'fps':<8}{'ok':<5}")
            for r in rows:
                if "error" in r:
                    print(f"{r['renderer']:<10}{r.get('eye_size')!s:<10}ERROR {r['error']}")
                    continue
                print(f"{r['renderer']:<10}{r['eye_size']:<10}{str(r['lens_correction']):<6}"
                      f"{r['pipeline_ms']['p50']:<9}{r['pipeline_ms']['p95']:<9}"
                      f"{r['implied_fps']:<8}{str(r['meets_30fps']):<5}")
        return 0

    result = benchmark_pipeline(renderer=args.renderer, frames=args.frames,
                               eye_size=args.eye_size, lens=args.lens)
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
