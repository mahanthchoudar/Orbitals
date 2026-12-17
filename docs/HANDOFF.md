# Handoff — read this first

Context for anyone (human or agent) picking this project up in a fresh session.
It exists because most of the ways to "improve" this codebase are ways to break
it *silently*, and several of them have already cost real debugging time.

Project root: `/path/to/orbitals`

---

## 1. What this is

A **phone-as-headset 6DoF VR system**.

* **Samsung Galaxy M06** = the headset: display, head tracking, and camera.
* **Mac** = the real computer: renders the eyes, fuses tracking, runs the app.
* **Wi-Fi** = the link between them.

It is **not** a virtual desktop, not floating monitors, not a terminal, not a
JARVIS-style UI, and not a "spatial computer". If a change moves it toward any of
those, the change is wrong.

---

## 2. The non-negotiables

These are requirements, not preferences. Breaking one is a regression even if all
tests still pass.

| Requirement | Where it lives | What breaking it looks like |
| --- | --- | --- |
| **True 6DoF — never 3DoF** | `tracking/backends.py` (`make_backend`) | A path that emits orientation-only. `imu_only` exists **for diagnostics only** and is documented as not-6DoF; never make it a fallback for `auto` |
| **The Mac renders** | `renderer/`, `app/mac_server.py` | Moving rendering onto the phone |
| **Blender + Eevee where appropriate** | `renderer/blender_bridge.py`, `blender/vrlink_addon.py` | Choosing Cycles on the interactive path, or deleting the CPU fallback (machines without Blender need it) |
| **Hand gestures for 3D interaction** | `gestures/` | A gesture recogniser that reaches into the scene graph — it is deliberately scene-agnostic |
| **720p / 30 FPS target** | `vr/stereo.py`, `vr/lens.py`, `vr/pipeline.py` | Raising per-eye resolution without re-measuring the budget |
| **Low latency **above** graphical quality** | `networking/`, `vr/pipeline.py` | Adding TCP, retransmit-and-wait, or frame pacing that trades latency for fidelity |
| **Modular, strictly downward deps** | whole tree | See §6 |
| **AR/VFX extensible later** | backend + renderer interfaces | Hard-coding ARCore or Blender into call sites |

---

## 3. Verified state (as of the last session)

| | |
| --- | --- |
| Python package | `src/vrlink/`, **42 modules, 7,498 LOC** |
| Android app | 7 Kotlin files, 1,853 LOC, **builds to a valid APK** (`assembleDebug`, aapt2-verified) |
| Tests | **407 passing in ~17 s**, exit 0 (`tests/`, 12 test modules + `conftest.py`) |
| Benchmarks | `vrlink-bench --all` runs; numbers are single-run medians |
| Docs | 13 project markdown files |
| **Version control** | **NONE. This is not a git repository.** |

Every number above was re-measured, not remembered.

### The one structural risk

**There is no git repository, so there is no undo.** Everything else in this
document is recoverable from a bad edit; an uncommitted bad edit is not.

If you do one thing in your first session: initialise version control and make a
baseline commit. A `.gitignore` needs, at minimum: `.venv/`, `__pycache__/`,
`*.egg-info/`, `.pytest_cache/`, and Android build output
(`android/app/build/`, `android/build/`, `android/.gradle/`, `android/.kotlin/`,
`android/local.properties` — the last one holds a machine-specific SDK path).

---

## 4. The landmines

Each row is an invariant that encodes a bug which already happened. Reverting any
of these re-introduces a bug that is hard to see.

| Invariant | Exact value / rule | The bug it prevents |
| --- | --- | --- |
| Frames are **fragmented at the protocol level** | `SAFE_DATAGRAM = 9216`, `SAFE_DATAGRAM_PAYLOAD = 9184` (9216 − 32) is what senders chunk at; `MAX_DATAGRAM = 65507` / `MAX_DATAGRAM_PAYLOAD = 65475` remain the protocol's absolute receive bounds; `fragment_meta` / `parse_fragment_meta` / `fragment_count` / `FrameAssembler` in `shared/protocol.py` | A 640×320 composite is ~600 KB ≈ 65 datagrams. One `sendto` raises `EMSGSIZE`, the transport swallowed the `OSError`, and the phone received **0 of 10 frames** |
| Fragments respect the **platform** datagram cap, not UDP/IPv4's | `SAFE_DATAGRAM = 9216` (macOS `net.inet.udp.maxdgram`); measured: 9216 sends, 9500 fails with EMSGSIZE | Chunking at 65475 fitted UDP/IPv4 and failed on the Mac that sends the frames, so every large frame was lost. `SocketTransport.send` logs the first EMSGSIZE at warning level instead of debug |
| Fragments carry a **serial** | `meta[3]` = serial (float32) | Fragments can arrive out of order, and two consecutive same-length frames are otherwise indistinguishable. Assembling without the serial fails the out-of-order test |
| Sealed chunks reserve overhead | `SEAL_OVERHEAD = 40` (8-byte counter + 32-byte tag) subtracted **before** chunking | A chunk sized exactly at the raw limit becomes unsendable the moment encryption is on (EMSGSIZE) |
| Frame **metadata rides in the four reserved float slots** of the frame header | `meta[0]=index`, `meta[1]=count`, `meta[2]=total_len`, `meta[3]=serial` | Keeps fragmentation wire-compatible; float32 is exact for these magnitudes |
| Pairing **AUTH_RESULT is exactly 18 bytes** | `mac_nonce(16) ‖ status(1) ‖ encryption(1)`; status `0=challenge, 1=accepted, 2=rejected` | The phone had no way to learn the Mac's encryption setting, so **encrypted links could never connect**. The 18th byte is optional on read, so old phones still work |
| `Handshake.encrypt` is authoritative, not `VrLink.encrypt` | `_auth_result_body()` uses `self.handshake.encrypt` | Sending the wrong value made a test fail |
| Handshake has **two** flags | `authenticated` (may read sealed) vs `can_seal` (may write sealed) | The phone sealed its `AUTH` before the Mac had keys |
| Encryption is **SHA256-CTR + encrypt-then-MAC**, not AES-GCM | `networking/security.py` | Deliberate, documented choice. If you swap it, change **both** sides in the same change: `Protocol.kt` mirrors this on the phone |
| **Quaternions are `(w, x, y, z)`**, composed left-to-right | `shared/mathx.py`, `shared/pose.py` | `from_euler` once composed in the reverse order to `to_euler` and silently destroyed round-trips |
| Axes: **X right, Y up, −Z forward**; `WORLD_UP = (0, 1, 0)` | `shared/mathx.py:287` | The AHRS once assumed −Z gravity while the phone reports **+Y** at rest (`≈ (0, +9.81, 0)`), so the horizon tilted with yaw |
| `YXZ` is this project's Y-up Euler order | `quat_from_ypr` / `quat_to_ypr` (ZYX is aeronautical) | Wrong order = wrong head rotation |
| Frame timestamp lives in the **int64 header field** `pts_ns` | `shared/protocol.py` | It once rode in a float32 slot; measured latency read as −42 s |
| Lens warp uses **flat `np.take` gathers** | `_flat_indices` / `_sample_plane` in `vr/lens.py` | The naive version cost **42.7 ms** for both eyes at 640×720 — alone over the 33.3 ms budget. The rewrite gives 27.1 ms with **bit-identical** output. Do not "simplify" it back |
| RANSAC uses **non-minimal hypotheses** and local optimisation | `m = clamp(n // 12, 8, 16)`, `iterations = max(400, 40 * (n // 8))` in `tracking/vio.py` | 8-point-on-8-sample hypotheses gave ~33 inliers vs ~152 correct; the fix gives a stable **0.76** inlier ratio |
| `estimate_essential` **Hartley-normalises** | `tracking/vio.py` | Failed outright on well-textured pairs |
| Renderer seam is `Renderer.render_eye(RenderRequest) -> (H, W, 3) uint8` | `renderer/base.py` | Keeps Blender, CPU, loopback and null interchangeable |
| The Blender add-on **replaces Blender's scene** | `rebuild_scene` / `_clear_scene` (deletes datablocks — never `read_factory_settings`, which tears down the timer list and kills the render callback) | By design: the Mac is the source of truth. Warn the user to save Blender work first |
| The camera gets the **same Y-up → Z-up basis change** as the nodes | `_YUP_TO_ZUP` in `_prepare_render` | Applying it to nodes but not the camera put it 1.6 m along Blender's depth instead of its height: empty sky, zero disparity |
| **One render is discarded after every scene upload** | `_Server._warmup` in `_run_job`/`_render` | The first frame after a rebuild lands between the new pose and the previous one (~12/255 off); ordering and tagging the camera writes changed nothing. Cost is one render per upload, not per frame |
| Rendering the **same pose twice is bit-identical** (0.0/255) | `vrlink-bridge-check` | That exactness is what makes "different pose, identical pixels" proof of a stale frame rather than a heuristic |
| Blender add-on default port is **47790** and must match the Mac | `bl_info`, `BlenderRenderer`, `config/mac.blender.json` — pinned by `tests/test_blender_addon.py` | The **Start server** button passed the port as the *host* argument, so it tried to bind `"47790"` as a hostname and could never start |

### Performance reality check

The 33.3 ms frame budget (30 FPS) is **not** met on the CPU path at full
resolution. Do not claim otherwise without a fresh measurement:

| Case | Measured | Verdict |
| --- | --- | --- |
| null renderer, 640×720, no lens | 0.25 ms | — |
| null renderer, 640×720, **with lens** | 26.6 ms | passes |
| software, 320×320, no lens | 32.5 ms (p95 33.0) | **borderline** — observed both passing and failing |
| software, 640×720, no lens | 42.9 ms | **fails** |
| software, 640×720, with lens | 68.7 ms | fails |
| **Blender/Eevee, 640×720, 2 samples, no shadows** (`config/mac.blender.json`) | 85.2 ms (p95 103.9) | fails at 11.4 FPS — quality profile |
| **Blender/Workbench, 400×400** (`config/mac.blender-30fps.json`) | **30.4 ms (p95 31.8)** | **passes — 33.1 FPS over 90 frames** |

Both Blender rows are complete stereo frames (scene update, two eyes, lens warp,
composite, serialise, fragment and send), measured sequentially with
`tools/audit_frames.py <port> <frames> --config <profile>`. The 30 FPS profile is
the only configuration verified to meet the budget end to end; full-resolution
Eevee cannot, because the two 640×720 renders alone exceed 33.3 ms. Also note:
the `blender-loopback` benchmark rows are the **CPU rasteriser wearing Blender's
name** — with nothing listening on 47790, `make_renderer("blender")` degrades to
software and logs it. They are not Eevee timings.

---

## 5. What is **not** built or **not** verified

State these as limitations. Never present them as working.

| Gap | Detail |
| --- | --- |
| **Phone-side H.264 decode on real hardware** | The Mac encoder exists and is verified (`networking/video.py`, libx264 via PyAV, Annex-B with SPS/PPS in every IDR). Round trip decoded back to RGB in-process, and 24 frames went over **real UDP with encryption**: 0.33 MB total instead of 24.6 MB, 0 missed, ~1.6 ms to encode a frame. `StereoRenderer.kt` already feeds the payload to `MediaCodec`, but that decode has never run on the M06. Raw RGB at 640×720 is ~665 Mbps, so `video_codec: h264` is the Wi-Fi path |
| **Blender/Eevee, and its speed** | Blender 5.1 **is** installed. The bridge is verified both headlessly and against a **live GUI Blender**: `vrlink-bridge-check` passes (6 fresh poses, 3.9-6.5% stereo disparity, bit-identical repeats), 19 malformed/concurrent/disconnect cases leave the server serving, and 120 eyes ran with zero errors. The old ~120 ms/eye figure was the original PNG + 8 samples + shadows path; with BMP readback and the per-request `samples`/`shadows` knobs a 640x720 eye costs 27-44 ms, and `config/mac.blender-30fps.json` (Workbench, 400x400) sustains **33 FPS end to end** (`tools/audit_frames.py`). Full-resolution Eevee still cannot reach 30 FPS: two 640x720 renders exceed the 33.3 ms budget on their own. The panel *buttons* are still only exercised by hand (no accessibility permission for GUI automation on this machine). H.264 encode is implemented and verified; the phone's decode is not |
| **No Android test suite** | Three Kotlin defects were caught by hand-review only. Running one needs an emulator + device matrix |
| **No physical phone** | Camera capture/encode, real Wi-Fi latency and loss, and tracking quality are all unverified on hardware |
| **ARCore support for the M06** | **Unresolved.** Google's list page was truncated and searches were inconclusive. Hence `--tracking auto` probes at runtime and falls back to Mac VIO |
| **Optics are generic** | IPD 63 mm, FOV 90°, k1/k2 = 0.22/0.10 are cardboard-class values, not measured for this phone + lens pair |
| `createCaptureSession` deprecation | One remaining compiler warning in `CameraStreamer.kt:201`, deliberately left: it is untestable camera code |
| `./gradlew clean` | Exits 1 with "a process is still writing" (benign daemon race). `rm -rf app/build build .gradle` works |

---

## 6. Architecture

Layers depend **only downward**. Do not add an upward import; the payoff is that
every layer is testable in isolation (that is what makes 407 hardware-free tests
possible).

```
shared/      math, poses, wire protocol, config, logging    (no deps)
networking/  UDP transports, pairing/encryption, link engine
tracking/    IMU fusion, VIO, prediction, calibration, backends
gestures/    21-landmark hand model, recogniser, trackers
spatial/     scene graph, raycast, grab/move/rotate, physics
vr/          stereo rig, lens model, frame pipeline
renderer/    the renderer seam: software, Blender bridge, loopback, null
app/         MacApplication: the frame loop
tools/       simulator, benchmark, calibration CLIs
```

Verified conventions:

* **Wire header** is 32 bytes, little-endian: `struct "<4sBBBBIQIQ"`, magic
  `b"VRLK"`, version `1`, fields `seq u32 / timestamp_ns int64 / payload_len u32 /
  session_id u64`.
* **UDP** for media and pose — no retransmit stalls.
* **Ports:** Mac binds `47777`, the phone replies on `47778`, the Blender bridge
  is `127.0.0.1:47790` (Mac → Blender only; the phone never talks to Blender).
* **Security:** 6-digit pairing code → HMAC-SHA256 challenge/response → SHA256
  key expansion (96 bytes → `mac_to_phone` / `phone_to_mac`) → SHA256-CTR
  keystream + encrypt-then-MAC → replay rejection.
* **Stereo:** 1600×720 panel (lands as 720×1600 in portrait), 640×720 per eye,
  1280×720 composite, IPD 63 mm, lens FOV 90°, near 0.05, far 200.
* **Lens:** barrel pre-distortion `scale(r) = 1 + k1·r² + k2·r⁴` with k1 = 0.22,
  k2 = 0.10, chromatic aberration 0.006. An identity lens is detected and skipped
  automatically.
* **Tracking backends:** `arcore`, `mac_vio`, `simulated`, `imu_only`, selected
  by `make_backend(name, K=, cfg=, simulator_kwargs=)`.
* **Predictor:** constant velocity in **both** position and orientation; ignores
  pose gaps > 0.5 s; horizon clamped by `max_horizon_ms`.
* **Android:** platform views only, no AndroidX UI. AndroidX is enabled solely
  because the ARCore AAR needs it. ARCore 1.45.

---

## 7. Run it

Three stations. **Start order: Blender → Mac → phone.**

```bash
# --- no hardware at all: sanity check, ~30 s -------------------------------
cd /path/to/orbitals
.venv/bin/python -m pytest              # expect 407 passed
.venv/bin/vrlink-sim                    # whole pipeline, simulated phone
.venv/bin/vrlink-server --simulate      # Mac app, no phone

# --- station 1: Blender (optional, for real quality) ----------------------
brew install --cask blender
#   Edit > Preferences > Add-ons > Install... > blender/vrlink_addon.py
#   enable "VR Link Render Server"  >  N panel  >  "VR Link"  >  Start server
#   listens on 127.0.0.1:47790

# --- station 2: the Mac ----------------------------------------------------
ipconfig getifaddr en0                              # the IP the phone needs
.venv/bin/vrlink-server --config config/mac.blender.json
#   prints:  PAIRING CODE: NNNNNN (enter this on the phone)

# --- station 3: the phone --------------------------------------------------
cd android && JAVA_HOME=$(/usr/libexec/java_home -v 17) ./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
#   open "VRLink" > enter <MacIP>:47777 and the 6-digit code > Connect & enter VR
#   tap the screen any time to bring the setup panel back (Calibrate / Recenter)
```

Config profiles: `config/mac.json` (real M06, software render, MediaPipe),
`config/mac.simulate.json` (no hardware, 320 px), `config/mac.blender.json`
(Blender/Eevee, encryption on, best picture at ~11 FPS), and
`config/mac.blender-30fps.json` (Blender/Workbench 400×400 — the only profile
verified at 30 FPS end to end).

The **6DoF check** that matters: move your head *sideways and lean forward*. The
world must slide with you on all three axes. Rotation-only means it fell back to
3DoF — see `docs/TROUBLESHOOTING.md`.

Full walkthrough: `docs/SETUP.md`. **Exhaustive command reference** — every entry
point, every flag, the working directory for each, plus a pre-flight checklist
and an exit-code/artifacts table: `docs/RUNBOOK.md`.

---

## 8. How to verify any change

```bash
.venv/bin/python -m pytest                 # must stay at 407+, exit 0
.venv/bin/vrlink-sim                       # whole pipeline still works
.venv/bin/vrlink-sim --real-socket         # over real UDP (this is what caught the 0-of-10 bug)
.venv/bin/vrlink-sim --real-socket --encrypt
.venv/bin/vrlink-bench --all               # performance regressions
.venv/bin/vrlink-server --simulate         # CLI smoke

# Blender changes (headless, on a test port -- never the live one):
VRLINK_ADDON_LOG=/tmp/vrlink_test.log \
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \
    --python blender/vrlink_render_worker.py -- --port 47811 &
.venv/bin/vrlink-bridge-check --port 47811   # fresh frames, stereo disparity, exit 0
```

Two habits that matter here:

1. **`--real-socket` is not optional.** A 96 px test frame is 55 KB and fits in
   one datagram, which is exactly how the fragmentation bug hid for so long.
   Test at a realistic frame size or you are not testing the transport.
2. **Pin the exit status.** If you pipe pytest through `tail`/`grep`, the
   pipeline's exit code is the filter's. Use `set -o pipefail` or
   `${PIPESTATUS[0]}`.

---

## 9. This machine's environment

| | |
| --- | --- |
| Working dir | `/path/to/orbitals` (**not** a git repo) |
| OS | macOS arm64 |
| Python | 3.9.6, venv at `.venv`, package installed **editable** |
| Console scripts | `.venv/bin/vrlink-{server,sim,bench,calib}` |
| Installed extras | numpy 2.0.2, pytest 8.4.2 |
| **Not** installed | `PIL`, `cv2`, `mediapipe`, `av`, **Blender**, **ffmpeg** |
| Java / Gradle | OpenJDK 17.0.18; Gradle 9.8 via Homebrew, but the project uses a **pinned wrapper (8.7)** — use `./gradlew` |
| Android SDK | `~/Library/Android/sdk`; build-tools 34.0.0 & 36.0.0 |
| Homebrew | `/opt/homebrew/bin/brew` |

Optional installs that unlock more: `pip install pillow` (a real PNG from
`--save-frame`; without it the same command writes a dependency-free PPM),
`pip install mediapipe` (real hand tracking), `.venv/bin/python -m pip install -e '.[video]'`
(PyAV: H.264 encoding for the display stream, and decoding the phone's camera
stream).

Tip: `.venv/bin/python -m pip install -e .` again after editing `pyproject.toml`
or adding a console script.

---

## 10. Open work, in priority order

1. **Initialise git and commit a baseline.** Nothing else on this list protects
   the project the way this does.
2. **Verify H.264 decode on the M06.** The Mac half is done and measured
   (`network.video_codec = h264`, see §5); the phone half is `MediaCodec` in
   `StereoRenderer.kt`, untested on hardware. Watch for the decoder wanting
   `csd-0`/`csd-1`: the stream is Annex-B with SPS/PPS in every IDR precisely so
   it does not.
3. **Android instrumented tests** to cover the Kotlin clients (three past bugs
   were review-only catches).
4. **Resolve ARCore support for the M06** and, if supported, verify poses.
5. **Real-hardware tuning pass**: optics (IPD/FOV/distortion), Wi-Fi latency,
   and the `drop_stale_ms` guard.
6. **Re-measure the 30 FPS profile with the encoder on.** `audit_frames.py`
   measures delivery, not encoding, so the 33 FPS figure is raw-RGB delivery.

---

## 11. Rules for the next session

**Do**
* Run the verification block in §8 before claiming anything works, and re-run it
  after your edits.
* Keep every number in the docs re-measured, or label it as an estimate.
* Keep changes layered and downward-only.
* Prefer editing an existing module over adding a new one.
* Say plainly what you could not test. This project's docs are honest about that
  on purpose — keep it that way.

**Do not**
* Downgrade 6DoF to 3DoF, or let `imu_only` become a silent fallback.
* Split a frame into one `sendto`, or bypass fragmentation.
* Emit an H.264 keyframe without SPS and PPS in the same access unit: the phone
  creates its decoder without `csd-0`/`csd-1` and would never start.
* Send sealed chunks larger than `SAFE_DATAGRAM_PAYLOAD − SEAL_OVERHEAD`, or
  chunk at `MAX_DATAGRAM_PAYLOAD` (65507 − 32): macOS refuses anything above
  9216 bytes with EMSGSIZE.
* Change the coordinate convention, quaternion order, or the 18-byte
  `AUTH_RESULT` body without changing **both** the Python and Kotlin sides.
* Swap SHA256-CTR/encrypt-then-MAC for another scheme without updating
  `Protocol.kt` in the same commit.
* Revert the lens warp to the naive per-pixel version.
* Move rendering onto the phone, or turn this into a virtual desktop.
* Claim the CPU path meets 30 FPS at 640×720 — it does not.
* Report a check as passing when you filtered its output and did not confirm the
  exit status.
