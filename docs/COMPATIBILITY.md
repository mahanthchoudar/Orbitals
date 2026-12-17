# Compatibility

This table distinguishes **verified** from **expected but untested**. Nothing in
the second column has been run on this project's hardware, and the code does not
claim otherwise.

## Verified on this project

| Component | Version / device | What was actually verified |
| --- | --- | --- |
| macOS | arm64 Mac (Apple Silicon) | full Python suite, simulator, Blender worker, Blender bridge audits, 30 FPS profile |
| Blender | 5.1.0 (`--factory-startup`) | add-on loads, headless worker renders, `vrlink-bridge-check` PASS, `tools/audit_frames.py` 33.6 FPS at 400×400 per eye |
| Python | 3.9.6 (venv; code requires 3.9+) | 407 tests, all CLIs |
| PyAV | 15.1.0 | H.264 encode/decode round trip, real-socket encrypted run |
| Android build | AGP 8.5.2, Gradle 8.7, JDK 17, SDK 34 | `assembleDebug` succeeds; APK metadata verified with `aapt2` |
| Android app runtime | — | **not verified:** no phone was attached to this build |

## Expected to work, not tested

| Component | Why it should work | Risk |
| --- | --- | --- |
| Samsung Galaxy M06 (the target device) | app targets API 26+, uses camera2 + MediaCodec + optional ARCore | ARCore certification unknown; camera/decoder behaviour unmeasured |
| Other Android 8.0+ phones | same APIs; capabilities probed at runtime | MediaCodec quirks differ per vendor; H.264 profile/level negotiation unmeasured |
| Intel Macs | pure-Python + numpy; Blender runs on Intel | CPU rasteriser slower; Blender version support differs |
| Windows / Linux | Python package is platform-neutral; Blender add-on too | socket buffer tuning and `SO_RCVBUF` behaviour differ; untested |
| Wi-Fi 5 / 6 at 5 GHz | 9 KB fragmentation keeps loss bounded | latency depends on AP; no roaming handling |
| 60/90/120 Hz displays | the app presents whatever arrives; no refresh-rate lock | frame pacing at >60 Hz not tuned |
| Android 15 | targetSdk 34 runs, edge-to-edge/insets handled via `WindowInsets` | untested |

## Explicitly not supported

* **iOS** — no app exists.
* **Standalone headsets (Quest etc.)** — the design requires a phone camera and
  a Mac renderer.
* **Internet / WAN play** — the protocol has no relay, NAT traversal or TLS
  termination; it is LAN-only by design.
* **3DoF-only fallback** — deliberate omission: `imu_only` exists for
  diagnostics and is labelled as not 6DoF, but it is never selected
  automatically.

## Hardware requirements

* Phone: rear camera, accelerometer, gyroscope (magnetometer and ARCore
  optional). The app reports missing sensors and refuses to pretend it has 6DoF.
* Mac: any Apple Silicon or Intel Mac running macOS 12+. Blender is optional;
  without it the CPU rasteriser is used and 30 FPS at 640×720 is **not** met
  (measured ~23 FPS at 640×720, 31.6 FPS at 320×320 per eye).
* Network: both devices on the same subnet, UDP 47777 reachable, no client
  isolation.

When you test a new combination, add it to the first table with the date and the
numbers you measured. Do not move a row up without a run behind it.
