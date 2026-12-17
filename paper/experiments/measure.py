"""Reproducible measurements for the Orbitals manuscript.

Every number in the paper's results tables comes from this script or from the
unmodified pytest suite. It writes ``paper/data/measurements.json`` and the CSVs
consumed by ``paper/figures/make_figures.py``.

Method: each condition is run as R=5 independent trials of F=50 frames. Frames
inside a trial are not independent (caches, thermal state, allocator reuse), so
the trial mean is the unit of analysis; the reported 95% interval uses the
Student-t critical value for 4 degrees of freedom (2.776).

Run from the repository root:

    .venv/bin/python paper/experiments/measure.py
"""
from __future__ import annotations

import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from vrlink.app.scene_builder import build_demo_scene
from vrlink.networking.video import make_encoder
from vrlink.renderer import make_renderer
from vrlink.shared.config import load
from vrlink.shared.mathx import Quaternion
from vrlink.shared.pose import Pose
from vrlink.tracking import make_backend
from vrlink.tracking.vio import MonocularVO
from vrlink.vr.lens import LensModel, identity_lens
from vrlink.vr.pipeline import FramePipeline

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "data"
TRIALS = 5
FRAMES = 50
T975_DF4 = 2.776  # two-sided 95%, Student t, df = 4


def ci95(values):
    if len(values) < 2:
        return 0.0
    sd = statistics.stdev(values)
    return T975_DF4 * sd / math.sqrt(len(values))


def summarise(values, unit="ms"):
    m = statistics.fmean(values)
    h = ci95(values)
    return {
        "mean": round(m, 2),
        "ci95": round(h, 2),
        "sd": round(statistics.stdev(values), 2) if len(values) > 1 else 0.0,
        "min": round(min(values), 2),
        "max": round(max(values), 2),
        "unit": unit,
        "n_trials": len(values),
    }


def make_pipeline(cfg, lens_enabled=True):
    scene, _, _ = build_demo_scene(with_physics=True)
    renderer = make_renderer("software", cfg=cfg.render)
    tracking = make_backend("simulated")
    # ``None`` would make FramePipeline build the calibrated model from the
    # config anyway, so the ablation has to pass an explicit identity lens.
    lens = (LensModel(*cfg.display.lens_distortion_k,
                      cfg.display.chromatic_aberration)
            if lens_enabled else identity_lens())
    return FramePipeline(cfg, scene, renderer, tracking, lens=lens)


def trial_pipeline(cfg, *, lens_enabled, backdrop, eye, frames=FRAMES):
    cfg.render.eye_width, cfg.render.eye_height = eye
    cfg.display.per_eye_width_px, cfg.display.per_eye_height_px = eye
    cfg.validate()
    pipe = make_pipeline(cfg, lens_enabled)
    rng = np.random.default_rng(11)
    image = None
    if backdrop:
        image = (rng.random((eye[1], eye[0], 3)) * 255).astype(np.uint8)
    # warm-up pays allocator and cache costs that a steady session never sees
    for _ in range(5):
        pipe.render_frame(Pose(np.array([0.0, 1.2, 0.0]), Quaternion.identity(),
                               timestamp_ns=time.time_ns()),
                          timestamp_ns=time.time_ns(), drop_if_stale=False,
                          background_image=image)
    times = []
    for i in range(frames):
        pose = Pose(np.array([0.05 * math.sin(i * 0.2), 1.2, 0.0]),
                    Quaternion.identity(), timestamp_ns=time.time_ns())
        t0 = time.perf_counter()
        pipe.render_frame(pose, timestamp_ns=time.time_ns(),
                          drop_if_stale=False, background_image=image)
        times.append((time.perf_counter() - t0) * 1000.0)
    pipe.close()
    return statistics.fmean(times)


def measure_pipeline_grid(cfg):
    rows = []
    for eye in [(256, 288), (384, 432), (512, 576), (640, 720)]:
        for lens_enabled in (True, False):
            for backdrop in (True, False):
                if not lens_enabled and backdrop:
                    continue  # the shipped configuration, and its two ablations
                trials = [trial_pipeline(cfg, lens_enabled=lens_enabled,
                                         backdrop=backdrop, eye=eye)
                          for _ in range(TRIALS)]
                row = {
                    "eye": f"{eye[0]}x{eye[1]}",
                    "eye_w": eye[0], "eye_h": eye[1],
                    "lens": lens_enabled,
                    "passthrough": backdrop,
                    "pipeline_ms": summarise(trials),
                    "fps": summarise([1000.0 / t for t in trials], "fps"),
                }
                rows.append(row)
                print(f"{row['eye']:<9} lens={lens_enabled!s:<5} "
                      f"pass={backdrop!s:<5} "
                      f"{row['pipeline_ms']['mean']:.1f} ± "
                      f"{row['pipeline_ms']['ci95']:.1f} ms")
    return rows


def measure_encoder(cfg, eye, frames=150):
    """Encode real rendered composites at one composite size."""
    cfg.render.eye_width, cfg.render.eye_height = eye
    cfg.display.per_eye_width_px, cfg.display.per_eye_height_px = eye
    cfg.validate()
    pipe = make_pipeline(cfg, lens_enabled=True)
    rng = np.random.default_rng(3)
    backdrop = (rng.random((eye[1], eye[0], 3)) * 255).astype(np.uint8)
    enc = make_encoder(cfg)
    if enc is None:
        return None
    times, sizes = [], []
    for i in range(frames * TRIALS):
        frame = pipe.render_frame(
            Pose(np.array([0.05 * math.sin(i * 0.2), 1.2, 0.0]),
                 Quaternion.identity(), timestamp_ns=time.time_ns()),
            timestamp_ns=time.time_ns(), drop_if_stale=False,
            background_image=backdrop)
        composite = frame.composite()
        t0 = time.perf_counter()
        packet = enc.encode(composite)
        dt = (time.perf_counter() - t0) * 1000.0
        times.append(dt)
        if packet is not None:
            sizes.append(len(packet.data))
    pipe.close()
    trial_means = [statistics.fmean(times[k * frames:(k + 1) * frames])
                   for k in range(TRIALS)]
    return {
        "width": enc.width, "height": enc.height,
        "bitrate_kbps": enc.bitrate_kbps,
        "encode_ms": summarise(trial_means),
        "payload_mean_kb": round(statistics.fmean(sizes) / 1024.0, 1),
        "payload_max_kb": round(max(sizes) / 1024.0, 1),
        "payload_p95_kb": round(float(np.percentile(sizes, 95)) / 1024.0, 1),
        "frames": len(sizes),
        "implied_mbps_at_30fps": round(
            statistics.fmean(sizes) * 8 * 30 / 1e6, 2),
    }


def measure_vio(cfg, frames=50):
    """Monocular VO cost on synthetic textured 640x480 frames."""
    rng = np.random.default_rng(5)
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    vo = MonocularVO(K, min_features=24, ransac_iterations=500)

    def frame(shift):
        img = (rng.random((480, 640)) * 40 + 100).astype(np.uint8)
        for _ in range(120):
            x, y = rng.integers(20, 620), rng.integers(20, 460)
            img[y:y + 4, x:x + 4] = rng.integers(0, 255)
        return np.roll(img, shift, axis=1)

    times, inliers = [], []
    for i in range(frames):
        t0 = time.perf_counter()
        result = vo.process_frame(frame(i), 1.0 / 15.0)
        times.append((time.perf_counter() - t0) * 1000.0)
        if result is not None:
            inliers.append(result.inlier_ratio * 100.0)
    return {
        "frame_ms": summarise([statistics.fmean(
            times[k * 10:(k + 1) * 10]) for k in range(frames // 10)]),
        "mean_inlier_ratio_pct": round(statistics.fmean(inliers), 1) if inliers else None,
        "frames": frames,
    }


def measure_stages(cfg, trials=5, frames=50):
    """Stage breakdown of one shipped-configuration frame."""
    cfg.render.eye_width, cfg.render.eye_height = (512, 576)
    cfg.display.per_eye_width_px, cfg.display.per_eye_height_px = (512, 576)
    cfg.validate()
    rng = np.random.default_rng(13)
    backdrop = (rng.random((576, 512, 3)) * 255).astype(np.uint8)
    keys = ["predict", "render_left", "render_right", "warp", "composite"]
    per_trial = {k: [] for k in keys}
    totals = []
    for _ in range(trials):
        pipe = make_pipeline(cfg, lens_enabled=True)
        for _ in range(5):
            pipe.render_frame(Pose(np.array([0.0, 1.2, 0.0]),
                                   Quaternion.identity(), timestamp_ns=time.time_ns()),
                              timestamp_ns=time.time_ns(), drop_if_stale=False,
                              background_image=backdrop)
        stage_samples = {k: [] for k in keys}
        frame_times = []
        for i in range(frames):
            pose = Pose(np.array([0.05 * math.sin(i * 0.2), 1.2, 0.0]),
                        Quaternion.identity(), timestamp_ns=time.time_ns())
            t0 = time.perf_counter()
            pipe.render_frame(pose, timestamp_ns=time.time_ns(),
                              drop_if_stale=False, background_image=backdrop)
            frame_times.append((time.perf_counter() - t0) * 1000.0)
            for k in keys:
                stage_samples[k].append(getattr(pipe.last_timings, f"{k}_ms"))
        pipe.close()
        for k in keys:
            per_trial[k].append(statistics.fmean(stage_samples[k]))
        totals.append(statistics.fmean(frame_times))
    return {
        "stages": {k: summarise(v) for k, v in per_trial.items()},
        "total_ms": summarise(totals),
    }


def measure_app_loop(cfg, seconds=12, trials=3):
    """Frames per second of the complete Mac loop, simulated tracking, no link."""
    from vrlink.app.mac_server import MacApplication

    cfg = load(str(ROOT / "config" / "mac.json"))
    cfg.simulate = True
    fps = []
    for _ in range(trials):
        app = MacApplication(cfg, renderer="software", tracking="simulated",
                             gestures="mock")
        t0 = time.monotonic()
        app.run(duration_s=seconds, stats_every_s=60)
        elapsed = time.monotonic() - t0
        fps.append(app.stats.frames / elapsed)
        app.pipeline.close()
    return summarise(fps, "fps")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load(str(ROOT / "config" / "mac.json"))
    results = {
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "cpu_count": __import__("os").cpu_count(),
            "eye_size": f"{cfg.render.eye_width}x{cfg.render.eye_height}",
            "composite": f"{2 * cfg.render.eye_width}x{cfg.render.eye_height}",
            "target_fps": cfg.display.target_fps,
            "bitrate_kbps": cfg.network.h264_bitrate_kbps,
            "trials": TRIALS, "frames_per_trial": FRAMES,
            "interval": "mean +/- 95% CI of trial means (Student t, df=4)",
        },
        "pipeline": measure_pipeline_grid(cfg),
        "encoder": {
            "shipped_1024x576": measure_encoder(cfg, (512, 576)),
            "native_1280x720": measure_encoder(cfg, (640, 720)),
        },
        "vio": measure_vio(cfg),
        "stages": measure_stages(cfg),
        "app_loop_fps": measure_app_loop(cfg),
    }
    (OUT / "measurements.json").write_text(json.dumps(results, indent=2))
    with (OUT / "pipeline.csv").open("w") as fh:
        fh.write("eye,eye_w,eye_h,lens,passthrough,mean_ms,ci95_ms,fps,fps_ci95\n")
        for r in results["pipeline"]:
            fh.write(f"{r['eye']},{r['eye_w']},{r['eye_h']},{int(r['lens'])},"
                     f"{int(r['passthrough'])},{r['pipeline_ms']['mean']},"
                     f"{r['pipeline_ms']['ci95']},{r['fps']['mean']},"
                     f"{r['fps']['ci95']}\n")
    st = results["stages"]["stages"]
    with (OUT / "stages.csv").open("w") as fh:
        fh.write("stage,mean_ms,ci95_ms\n")
        for k, v in st.items():
            fh.write(f"{k},{v['mean']},{v['ci95']}\n")

    print(json.dumps({k: v for k, v in results.items()
                      if k != "pipeline"}, indent=2))


if __name__ == "__main__":
    main()
