# Orbitals (VRLink) — phone-as-headset 6DoF VR

This repository is published as **Orbitals**. The code, the Android app and the
paper use the name **VRLink**.

Use a **Samsung Galaxy M06** as a 6DoF VR headset and a **Mac** as the computer
that does the work. The phone's screen is the display, its IMU and camera are the
sensors, and the Mac runs tracking, the scene, physics, gestures, and rendering.

This is **not** a virtual desktop, not a floating-monitor tool, and not a spatial
computer. It is one thing: a working 6DoF headset with hand-tracked 3D
interaction.

```
  Samsung Galaxy M06 (headset)                      Mac (main computer)
  ────────────────────────────                      ───────────────────
  Camera ──► H.264 encode ──┐
  IMU @200 Hz ──────────────┤                       ┌─► hand tracking
       │
                             └──► ─────────────►  VrLink (auth + channel)
                                                      │
                                                 TrackingBackend
                                                 (Mac-side VIO)
                                                      │
                                                 scene + physics + interaction
                                                      │
                                                 FramePipeline (2 eyes + lens)
                                                      │
  stereo display  ◄── MediaCodec ◄── UDP fragmented ◄── Renderer (Eevee | CPU)
```

## Status at a glance

| | |
| --- | --- |
| Mac-side Python package | complete, **413 tests passing** |
| Release classification | **beta** for the Mac + Blender path; **experimental** for the phone path (built and APK-verified, not yet run on a device in this build) |
| Android app | complete, **builds to an installable APK** (verified with `aapt2`) |
| Verified with no hardware | protocol, auth, encryption, tracking maths, gestures, interaction, render, and the full end-to-end pipeline over **real UDP sockets** |
| **Requires a physical M06** | optics fit, real tracking quality, Wi-Fi latency, camera/H.264 encode |
| Verified with Blender 5.1, headless **and live GUI** | the bridge renders fresh stereo frames (`vrlink-bridge-check`: 3.9-6.5% inter-eye disparity, repeat renders bit-identical), 27-44 ms per eye at 640x720 with the shipped quality profile, and **30 FPS sustained end to end** with `config/mac.blender-30fps.json` |
| Not verified on this machine | the add-on's **panel buttons** (the in-process render path behind them *is* verified over TCP), and the phone's **MediaCodec H.264 decode** (the Mac-side encoder *is* implemented and round-trip verified) |
| Unresolved | ARCore dependency removed - tracking is Mac-side VIO only |

The system is designed so every one of those "requires hardware" items is a
*runtime* question, not a code change: ARCore is probed on the phone, the Mac
falls back to its own VIO, and the renderer falls back from Blender to the CPU
rasteriser. Nothing silently degrades to 3DoF.

## The non-negotiables, and how each is met

* **True 6DoF, never 3DoF.** Position *and* orientation from Mac-side visual-inertial fusion. There is no code path that drops to orientation-only; `imu_only` exists for diagnostics and is labelled as not 6DoF. ARCore dependency has been removed.
* **The Mac does the main rendering.** The phone only encodes one camera stream
  and displays what it is sent.
* **Blender + Eevee where appropriate.** A TCP bridge and a Blender add-on are
  provided; the CPU rasteriser is a dependency-free fallback for machines without
  Blender.
* **Hand gestures for 3D interaction.** Pinch to grab, move, rotate, release —
  driven by a hysteresis state machine and palm-width-normalised thresholds.
* **720p / 30 FPS target.** 640x720 per eye, 1600x720 panel, 30 FPS budget.
* **Low latency above graphical quality.** UDP with no retransmit stalls, pose
  prediction, stale-frame dropping, and a fragmenting sender that never waits.
* **Modular.** Strictly downward dependencies; each layer is testable alone.
* **AR/VFX later.** Tracking backends and the renderer are interfaces, and the
  gesture recogniser knows nothing about the scene.

## Quick start (no phone needed)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[video]'  # + PyAV, for the H.264 stream

.venv/bin/vrlink-sim                          # whole pipeline, simulated phone
.venv/bin/vrlink-bench --all                  # where the milliseconds go
.venv/bin/vrlink-calib                        # world-origin calibration
.venv/bin/python -m pytest                    # 413 tests

# with Blender running the add-on (or the background worker):
.venv/bin/vrlink-bridge-check                 # fresh frames + real stereo disparity?
.venv/bin/python tools/audit_frames.py 47790 60 --config config/mac.blender-30fps.json   # ~33 FPS
```

## Quick start (real phone)

```bash
# 1. Mac
vrlink-server --config config/mac.json        # prints a 6-digit PAIRING CODE

# 2. Phone — build and install the app
cd android && ./gradlew installDebug
#    enter the Mac's IP:port and the pairing code, tap Connect
```

Full instructions, including the DIY headset, are in
[docs/SETUP.md](docs/SETUP.md).

## Documentation

| Document | What it answers |
| --- | --- |
| [docs/INSTALLATION.md](docs/INSTALLATION.md) | **Start here.** Install the Mac server and the phone app, then pair them |
| [docs/HANDOFF.md](docs/HANDOFF.md) | The non-negotiables, the invariants that must not be undone, what is verified vs unverified, and the rules for the next session |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How the layers fit, what each owns, the data flow |
| [docs/HARDWARE.md](docs/HARDWARE.md) | What the Galaxy M06 actually has — verified vs assumed |
| [docs/COORDINATES.md](docs/COORDINATES.md) | Axes, quaternion order, and why conversions happen once |
| [docs/PROTOCOL.md](docs/PROTOCOL.md) | The wire format, byte by byte, and the pairing handshake |
| [docs/TECH_CHOICES.md](docs/TECH_CHOICES.md) | Why Python, why Eevee, why UDP, why this filter |
| [docs/SETUP.md](docs/SETUP.md) | Set up the Mac, build the headset, run it |
| [docs/RUNBOOK.md](docs/RUNBOOK.md) | **Every runnable script, every flag, and the directory to run it in — step by step** |
| [docs/AUDIT_RUN_ALL.md](docs/AUDIT_RUN_ALL.md) | An **executed** audit of every entry point — real output, exit codes, and where the docs and reality differ |
| [docs/AUDIT_RUN_DEVICES.md](docs/AUDIT_RUN_DEVICES.md) | Running it on the **Mac and the phone**: exact commands, expected logs, checkpoints, and a symptom→cause table |
| [docs/TESTING.md](docs/TESTING.md) | What is tested, with measured numbers |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | When it does not work |
| [config/README.md](config/README.md) | The three configuration profiles |
| [android/README.md](android/README.md) | Building and installing the phone app |
| [docs/BUILDING.md](docs/BUILDING.md) | Reproducible wheel/sdist and APK builds |
| [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md) | What is verified on hardware vs expected but untested |
| [docs/RELEASE.md](docs/RELEASE.md) | Versioning, release checklist, artifacts, readiness classification |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Setup, tests, style, and the two promises reviewers check |
| [SECURITY.md](SECURITY.md) | Threat model, the crypto's real limits, how to report a vulnerability |
| [CHANGELOG.md](CHANGELOG.md) | What changed, including the black-screen and decoder fixes |

## Layout

```
src/vrlink/
  shared/      math, poses, wire protocol, config, logging   (no dependencies)
  networking/  UDP transports, pairing/encryption, link engine
  tracking/    IMU fusion, VIO, prediction, calibration, backends
  gestures/    21-landmark hand model, recogniser, trackers
  spatial/     scene graph, raycast, grab/move/rotate, physics
  vr/          stereo rig, lens model, frame pipeline
  renderer/    renderer seam, CPU rasteriser, Blender bridge
  app/         MacApplication: the frame loop
  tools/       simulator, benchmark, calibration, bridge-check CLIs
tests/         413 tests
android/       Kotlin app for the phone
blender/       Blender add-on (Eevee render server)
config/        example configurations
```

## Known limitations (stated plainly)

1. **ARCore dependency has been removed.** The tracking is now exclusively Mac-side via VIO (visual-inertial odometry).
2. **The CPU rasteriser does not reach 30 FPS at 640x720.** Measured ~43 ms/frame
   against a 33.3 ms budget. The CPU path is for correctness, tests, and reduced
   resolutions; the Blender path's numbers are in item 4.
3. **H.264 is on in the real-phone profile, off in the library default.** Raw RGB
   at 640x720 is ~2.7 MB per frame (~82 MB/s at 30 FPS), which Wi-Fi cannot
   carry. Set `"video_codec": "h264"` (and install the `video` extra) and the Mac encodes
   with libx264 instead: measured over **real UDP with encryption**, 24 frames
   cost **0.33 MB in total** instead of 24.6 MB, all 24 arrived, and the encoder
   added ~1.6 ms per frame. The phone already decodes H.264 with `MediaCodec`;
   what is untested is that decode on the actual M06.
4. **Blender/Eevee at 640x720 is not real-time, and Workbench is not pretty.**
   Measured end to end with `tools/audit_frames.py` (both eyes, readback, warp,
   composite, serialisation, delivery), 2026-10-24:

   | path | frame p50 | sustained |
   | --- | --- | --- |
   | as found (8 samples, shadows, PNG, zlib) | 276.9 ms | 3.6 FPS |
   | `config/mac.blender.json` (Eevee, 2 samples, no shadows) | 84-105 ms | 9.9-11.9 FPS |
   | `config/mac.blender-30fps.json` (Workbench, 400x400) | **29.9 ms** | **33.4 FPS** |

   **30 FPS is met only by the second profile**, which trades Eevee materials and
   lighting for Workbench flat shading and drops to 400x400 per eye. At 640x720
   the two renders alone cost ~80 ms, because Blender charges ~30 ms per render
   regardless of resolution plus ~7.8 ms per Eevee sample, so the fixed target
   is unreachable there. The H.264 path has run end to end over real sockets
   (see item 3), but not against the phone's decoder on hardware, and the panel
   buttons are still clicked by hand.
5. **The optics are DIY.** IPD, lens FOV, and distortion coefficients are
   configuration values matching a generic cardboard-class headset, not a
   calibrated measurement of your specific lenses.
