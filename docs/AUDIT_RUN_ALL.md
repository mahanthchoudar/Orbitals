# Audit — running every app and script

**This is not a plan; it is a record.** Every command below was executed on
2026-11-11 on this Mac against the current tree. Quoted output is pasted from
those runs, exit codes included. Anything that could not be verified says so and
says why.

Run `docs/RUNBOOK.md` for the tutorial form of the same material. This document
answers a different question: *of everything that is supposed to be runnable,
what actually runs today, with what output, and where does reality differ from
the docs?*

**Legend**

| | meaning |
| --- | --- |
| ✅ | executed now, exit 0, output matches the docs |
| ⚠️ | executed, works, but behaviour differs from what a reader would expect |
| ⛔ | cannot be executed on this machine (needs the phone) |

**Environment audited:** macOS (arm64 Mac), Blender 5.1.0 at
`/Applications/Blender.app`, PyAV 15.1.0 in `.venv`, no `pillow`, no
`mediapipe`, OpenJDK 17.0.18, Android SDK with build-tools 34.0.0, **no phone
attached** (`adb devices` empty), Gradle wrapper 8.7.

---

## 0. Inventory — everything that is runnable

| # | Entry point | Kind | Where | Status |
| --- | --- | --- | --- | --- |
| 1 | `pytest` | test suite, 401 tests | project root | ✅ |
| 2 | `vrlink-sim` | simulated phone + whole pipeline | project root | ✅ |
| 3 | `vrlink-bench` | render pipeline benchmark | project root | ✅ |
| 4 | `vrlink-calib` | world-origin calibration | project root | ✅ |
| 5 | `vrlink-server` | **the Mac application** | project root | ✅ (`--simulate`); ⛔ (real phone) |
| 6 | `vrlink-bridge-check` | is the Blender bridge rendering? | any dir | ✅ |
| 7 | `tools/audit_frames.py` | complete stereo frames/sec | project root | ✅ |
| 8 | `tools/audit_scene_updates.py` | scene replace / transform / animation | project root | ✅ |
| 9 | `tools/audit_geometry.py` | camera + stereo geometry, in pixels | project root | ✅ |
| 10 | `tools/audit_protocol.py` | malformed clients, concurrency, recovery | project root | ✅ |
| 11 | `tools/audit_perf.py` | 60 stereo frames, freshness, stability | project root | ✅ |
| 12 | `blender/vrlink_addon.py` | Eevee render server, inside Blender | Blender | ⚠️ worker path verified; GUI buttons not automatable |
| 13 | `blender/vrlink_render_worker.py` | same server, headless | terminal | ✅ |
| 14 | `./gradlew assembleDebug` | builds the phone APK | `android/` | ✅ |
| 15 | `aapt2 dump badging` | proves the APK is valid | any dir | ✅ |
| 16 | `adb install -r …apk` | installs on the phone | any dir | ⛔ |
| 17 | `adb logcat -s …` | phone's live log | any dir | ⛔ |
| 18 | phone app `com.vrlink.phone` | connect / display / decode | phone | ⛔ |

Start order for a real session: **Blender (12/13) → Mac (5) → phone (16/18)**.
The phone never talks to Blender.

---

## 1. Terminal — the five console scripts

Installed by `.venv/bin/python -m pip install -e .` (one-time). They live in
`.venv/bin/`; run them from the project root so relative `config/…` paths
resolve. All five accept `--help`.

### 1.1 `pytest` — the suite

```bash
cd /path/to/orbitals
.venv/bin/python -m pytest
```

**Audited:** `401 passed in 18.39s`, exit 0. Piping through `tail`/`grep` hides
the real exit status — use `set -o pipefail` when scripting.

### 1.2 `vrlink-sim` — no hardware needed

```bash
.venv/bin/vrlink-sim --frames 12 --render-size 320
```

**Audited output (raw RGB):**

```
frames rendered      : 12
display codec        : raw (0 frames encoded, 0.0 ms to encode the last one)
phone frames received: 12 (missed 0)
e2e latency          : p50 36.89 ms, p95 37.36 ms, mean 37.77 ms
bandwidth            : 7.373 MB received
```

Real sockets + encryption + H.264:

```bash
.venv/bin/vrlink-sim --real-socket --encrypt --codec h264 --frames 12 --render-size 320
```

```
frames rendered      : 12
display codec        : h264 (12 frames encoded, 0.764 ms to encode the last one)
phone frames received: 12 (missed 0)
e2e latency          : p50 72.6 ms, p95 74.22 ms, mean 57.34 ms
bandwidth            : 0.089 MB received
```

Simulated 5 % packet loss:

```bash
.venv/bin/vrlink-sim --real-socket --encrypt --drop-rate 0.05 --frames 12 --render-size 320
# phone frames received: 10 (missed 0)   <- lost fragments drop whole frames,
#                                           they are not "missed" payloads
```

All exit 0. Pass condition everywhere: `frames rendered` == `received` and
`missed 0` (except the loss run, by design).

### 1.3 `vrlink-bench` — where the milliseconds go

```bash
.venv/bin/vrlink-bench --renderer software --eye-size 320
```

**Audited (JSON for a single configuration):** `pipeline_ms` p50 **31.612**,
p95 32.066, `meets_30fps: true`, `implied_fps: 31.6`, `headroom_ms: 1.72`; the
stages show `render_left 15.717`, `render_right 15.637`, warp 0.001.

```bash
.venv/bin/vrlink-bench --renderer null --eye-size 640 --lens
# p50 13.028 ms -> lens warp + pipeline alone is comfortably inside 33.3 ms
```

⚠️ **Output format depends on the run:** a single renderer prints JSON; the
table with the `ok` column (quoted in `docs/RUNBOOK.md` §A3) is printed when a
sweep produces several rows, e.g. `--all`.

### 1.4 `vrlink-calib` — world origin

```bash
.venv/bin/vrlink-calib
```

```
backend        : simulated
origin position: [-0.0, 0.0573, -0.001]
origin yaw     : 0.01 deg
floor height   : 0.0573 m
drift          : 0.01111 m  (OK)
scale          : 1.0
note           : origin stable, drift 0.0111 m
```

With an output file: `.venv/bin/vrlink-calib --baseline-m 1.0 --out /tmp/vrlink-calib.json`
→ exit 0, 577-byte JSON, **but `scale: 87.57229`**. ⚠️ `--baseline-m` means
"this move was really N metres"; the default **simulated** backend does not move
1 m, so the derived scale is nonsense there. Use it only with a real backend
(`--backend mac_vio` or `arcore`). `scale 1.0` from the default run is the
expected good value.

### 1.5 `vrlink-server` — the Mac application

```bash
.venv/bin/vrlink-server --simulate --frames 5 \
    --report /tmp/vrlink-report.json --save-frame /tmp/vrlink-frame.png
```

**Audited:** exit 0; report written (1,435 bytes); image written **as
`/tmp/vrlink-frame.ppm` (2,764,816 bytes)**, not `.png`.

⚠️ With no `pillow` installed, `--save-frame` swaps the extension to `.ppm` and
logs that it did (this is documented behaviour, but the path you get is not the
path you typed). `pip install pillow` restores PNG.

Real phone (unverified end to end — no device): `.venv/bin/vrlink-server --config config/mac.json`
prints `PAIRING CODE: nnnnnn`, listens on UDP **47777**, and — because that
profile now sets `network.video_codec: h264` — encodes the display stream.

### 1.6 `vrlink-bridge-check` — with nothing listening

```bash
.venv/bin/vrlink-bridge-check
# bridge unreachable at 127.0.0.1:47790: nothing is listening (start the
# add-on server from the VR Link panel, or the background worker; see docs/RUNBOOK.md B4)
```

**Audited exit code: 2.** Exit 1 means "reachable but a frame is wrong"; 0 means
pass. Do not treat 2 as a crash.

---

## 2. Terminal — the `tools/` audit scripts

These are **plain scripts with positional arguments**, not argparse CLIs:
`python tools/audit_x.py [port] [frames]`. There is no `--help` — passing it
raises `ValueError: invalid literal for int() with base 10: '--help'` (⚠️
finding 7.3). Run them from the project root; each inserts `src/` itself.

| Script | Audited command | Result |
| --- | --- | --- |
| `audit_frames.py` | `… 47790 30 --config config/mac.blender-30fps.json` | ✅ 29.84 ms p50, 30.24 ms p95, **33.6 FPS**, 30/30 distinct, disparity ≥4.74 % |
| `audit_scene_updates.py` | `… 47790` | ✅ 12/12 checks, 166 ms for two uploads + two eyes |
| `audit_geometry.py` | `… 47790` | ✅ 13/13 (parallax 5.00 px vs predicted 4.54 px; second scene replaced the first) |
| `audit_protocol.py` | `… 47790` | ✅ 19/19 (pipelined, concurrent, unknown geometry kind, survives all) |
| `audit_perf.py` | `… 47790 60` | ✅ PERF PASS: 120 eyes p50 **106.1 ms**, p95 109.1, 120/120 unique, still serving |

With no bridge running, `audit_frames.py` exits **1** after logging the software
fallback and `bridge unreachable … Connection refused`.

`audit_perf.py` runs at 640×720 with compression, i.e. the **quality**
configuration, which is why it reports ~4.7 effective FPS per stereo frame while
`audit_frames.py --config config/mac.blender-30fps.json` reports 33.6. They
measure different profiles on purpose; do not compare the two numbers as if one
were wrong.

---

## 3. Blender

### 3.1 The add-on (GUI path)

`blender/vrlink_addon.py` (52,438 bytes) is installed once:

1. Blender → **Edit → Preferences → Add-ons → Install…**
2. Select `prototype-2/blender/vrlink_addon.py`, tick **VR Link Render Server**.
3. 3D Viewport → `N` → **VR Link** tab → **Start server** → `127.0.0.1:47790`.

⚠️ **Not audited:** the panel *buttons*. This machine has no accessibility
permission for GUI automation, so the clicks cannot be driven from a script. The
same server code is verified below through the worker, and the add-on's
`start_server()`/`stop_server()` functions are exercised by the test suite.

### 3.2 The headless worker (the auditable path)

```bash
cd /path/to/orbitals
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \
    --python blender/vrlink_render_worker.py -- --port 47790
```

**Audited:** starts in ~2 s, logs
`[vrlink-worker] serving 127.0.0.1:47790 (blender 5.1.0)`, and `nc -z` succeeds.
Same port, same protocol, same scene as the add-on; the Mac cannot tell them
apart. Stop with `Ctrl-C` (or `kill` the process).

### 3.3 Verification ladder — do these in order

```bash
nc -z 127.0.0.1 47790 && echo "bridge up"     # port open (weak)
.venv/bin/vrlink-bridge-check                 # renders 6 poses, checks pixels (strong)
.venv/bin/python tools/audit_frames.py 47790 30 --config config/mac.blender-30fps.json
```

**Audited `vrlink-bridge-check` (worker running):**

```
pose      left sum     right sum  |L-R|  changed    std   ms/eye
   0   135,121,234   135,200,885   1.67    3.72%   34.1      138
   1   135,608,273   135,666,681   1.64    3.77%   34.4       33
   2   129,486,798   129,910,281   3.08    5.72%   33.9       32
   3   132,076,760   132,201,384   0.48    1.50%   34.5       33
   4   118,292,371   118,001,954   0.37    0.66%   30.1       34
   5   135,121,234   135,200,885   1.67    3.72%   34.1       44

PASS: 6 poses rendered fresh, ... repeated pose reproduced byte-for-byte
```

Exit 0. The first eye of a run costs 138 ms (one discarded render after the
scene upload); steady state is 32–44 ms.

**Audited `audit_frames.py`:** `29.84 ms p50, 30.24 ms p95`, **33.6 FPS over 30
frames**, `210 datagrams, 0.96 MB/frame`, `VERDICT: within 30 FPS budget at p95`,
exit 0. That is complete stereo frames including serialise + UDP split, not a
single eye.

### 3.4 If you do not start Blender

Nothing breaks; the Mac logs per frame and falls back to the CPU rasteriser:

```
WARNING vrlink.renderer.blender: Blender bridge unavailable ([Errno 61] Connection refused); using software
```

⚠️ `vrlink-bench` rows labelled `blender-loopback` with nothing listening are
**the software renderer wearing Blender's name** — the fallback is logged above
them, do not read those rows as Eevee.

---

## 4. The phone

### 4.1 Prerequisites (audited present)

```bash
/usr/libexec/java_home -v 17
# /opt/homebrew/Cellar/openjdk@17/17.0.18/libexec/openjdk.jdk/Contents/Home
~/Library/Android/sdk/platform-tools/adb devices
# List of devices attached        <- empty: no phone connected
```

### 4.2 Build (audited)

```bash
cd /path/to/orbitals/android
JAVA_HOME=$(/usr/libexec/java_home -v 17) ./gradlew assembleDebug
```

**Audited:** `BUILD SUCCESSFUL in 4s`, `36 actionable tasks: 36 up-to-date`,
exit 0. Incremental builds are this fast; a cold build downloads Gradle 8.7,
AGP 8.5.2, Kotlin 2.0.21 and ARCore (~1–2 min). Output:
`app/build/outputs/apk/debug/app-debug.apk`, **1,734,462 bytes**.

Use the wrapper (`./gradlew`), never a system `gradle`.

### 4.3 Prove the APK is valid (audited, no phone needed)

```bash
~/Library/Android/sdk/build-tools/34.0.0/aapt2 dump badging \
    android/app/build/outputs/apk/debug/app-debug.apk
```

Audited facts: `package: name='com.vrlink.phone' versionName='0.1.0'`,
`sdkVersion:'26'`, `targetSdkVersion:'34'`, permissions `INTERNET`,
`ACCESS_NETWORK_STATE`, `CAMERA`, `WAKE_LOCK`; features accelerometer and
gyroscope (required), camera/AR optional; launcher
`com.vrlink.phone.MainActivity`.

### 4.4 Install, launch, watch (⛔ blocked — no device)

```bash
adb install -r android/app/build/outputs/apk/debug/app-debug.apk
# or: cd android && ./gradlew installDebug

adb logcat -s VrLink VrLink.Main VrLink.Sensors VrLink.Camera VrLink.Display VrLink.ARCore
adb uninstall com.vrlink.phone
```

These are the exact commands in `docs/RUNBOOK.md` §C3–C6; they could not be run
because `adb devices` lists nothing. Launch, pairing, camera permission, and the
`MediaCodec` H.264 decode on the M06 remain unverified.

---

## 5. A complete run, in the order it must happen

```bash
# terminal 1 — renderer (skip to use the CPU rasteriser; you get ~11-30 FPS less)
cd /path/to/orbitals
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \
    --python blender/vrlink_render_worker.py -- --port 47790

# terminal 2 — the Mac application (prints the pairing code)
cd /path/to/orbitals
ipconfig getifaddr en0                             # e.g. 192.168.1.42
.venv/bin/vrlink-server --config config/mac.json   # or mac.blender-30fps.json
#   → PAIRING CODE: 481920

# terminal 3 — the phone app
cd /path/to/orbitals/android
JAVA_HOME=$(/usr/libexec/java_home -v 17) ./gradlew installDebug
adb logcat -s VrLink VrLink.Main VrLink.Camera VrLink.Display
#   then on the phone: VRLink → 192.168.1.42:47777 + 481920 → Connect & enter VR
```

The **6DoF check**: lean forward and sideways — the world must translate, not
just rotate.

Pre-flight, cheapest first, with the values this audit measured:

| # | Command | Expected |
| --- | --- | --- |
| 1 | `.venv/bin/python -m pytest` | `401 passed` |
| 2 | `.venv/bin/vrlink-sim --frames 12 --render-size 320` | 12/12, missed 0, p50 ~37 ms |
| 3 | `.venv/bin/vrlink-sim --real-socket --encrypt --codec h264 --frames 12 --render-size 320` | 12/12, missed 0, ~0.09 MB |
| 4 | `.venv/bin/vrlink-bench --renderer software --eye-size 320` | `meets_30fps: true` |
| 5 | `.venv/bin/vrlink-server --simulate --frames 5` | exit 0, 5 frames |
| 6 | `.venv/bin/vrlink-bridge-check` | exit 0 + `PASS: 6 poses …` (needs Blender) |
| 7 | `adb devices` | the M06 listed as `device` |

---

## 6. Findings — where reality differs from the docs

1. **No phone is attached**, so every phone-side claim in this audit is a build
   and packaging check, not a runtime check: install, launch, pairing, camera,
   ARCore probe, and H.264 decode are all ⛔.
2. **`--save-frame out.png` produced `out.ppm`** because `pillow` is not
   installed. The fallback is correct and logged, but scripts that hard-code the
   PNG path will fail. Install `pillow` or accept `.ppm`.
3. **`tools/audit_*.py --help` raises a traceback** (`int('--help')`). They take
   a positional port, not flags. They also do not report usage, so a typo looks
   like a crash. Low severity, confusing.
4. **`vrlink-calib --baseline-m 1.0` with the default simulated backend yields
   `scale: 87.6`**, which is meaningless. The flag is only valid with a real
   tracking backend; `docs/RUNBOOK.md` §A4 pairs it with `--backend mac_vio`,
   which is right, but nothing warns you if you omit that.
5. **`vrlink-bench` prints JSON for one configuration and a table for a sweep.**
   `docs/RUNBOOK.md` shows only the table. Both are correct outputs.
6. **Packet loss surfaces as fewer frames received, with `missed 0`.** 12
   rendered → 10 received at 5 % loss is the expected, healthy behaviour, but
   the summary line invites the opposite reading.
7. **H.264 raised measured end-to-end p50 latency at 320 px** (72.6 ms vs 36.9 ms
   raw) while cutting bandwidth 83× (0.089 MB vs 7.373 MB). Some of that is one
   frame of encoder delay plus the simulated phone's decode stand-in. Whether it
   holds on the M06 is unmeasured; do not quote the H.264 latency as a win or a
   loss yet.
8. **The add-on's panel buttons remain hand-only.** The server behind them is
   proven via the worker and `vrlink-bridge-check`, but the click path is not
   automated on this machine.
9. **A Blender GUI worker left running blocks a second one** (address already in
   use). Check `lsof -nP -iTCP:47790 -sTCP:LISTEN` before starting another.

---

## 7. Exit codes and artifacts

| Command | Success | Artifact |
| --- | --- | --- |
| `pytest` | 0, `401 passed` | none |
| `vrlink-sim` | 0 | `--out F` report JSON |
| `vrlink-bench` | 0 | JSON/table on stdout (`--json` forces JSON) |
| `vrlink-calib --out F` | 0 | calibration JSON at `F` |
| `vrlink-server` | 0 when `--frames`/`--seconds` ends it; `Ctrl-C` otherwise | `--report F` session JSON, `--save-frame P` image (PPM without `pillow`) |
| `vrlink-bridge-check` | 0 pass, 1 wrong frame, 2 unreachable | none |
| `audit_frames.py` | 0 valid stereo run, 1 otherwise | `--json` on stdout |
| `audit_scene_updates.py`, `audit_geometry.py`, `audit_protocol.py` | 0 all checks pass, 1 otherwise | PASS/FAIL lines |
| `audit_perf.py` | 0 `PERF PASS`, 1 otherwise | per-eye timing table |
| `./gradlew assembleDebug` | 0, `BUILD SUCCESSFUL` | `android/app/build/outputs/apk/debug/app-debug.apk` |
| `aapt2 dump badging` | 0 | text listing |
| `adb install` | 0, `Success` | app on the phone |
