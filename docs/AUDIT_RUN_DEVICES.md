# Audit — running on the two devices

This is the device-side companion to `AUDIT_RUN_ALL.md`. It covers **both
physical devices** — the Mac and the phone — separately and then together.

Every **Mac** command below was executed on 2026-11-12 against this tree; the
pasted output is real. Every **phone** command is the exact command to use, but
is marked **⛔ unverified** where it could not be run, because `adb devices`
lists no attached device. Do not read "the command exists" as "it was run".

**Audited environment**

| | |
| --- | --- |
| Mac | macOS on Apple Silicon, Python **3.9.6**, numpy **2.0.2**, PyAV **15.1.0** |
| Blender | **5.1.0** at `/Applications/Blender.app` |
| Phone toolchain | JDK **17.0.18**, Android SDK build-tools **34.0.0**, adb at `~/Library/Android/sdk/platform-tools/adb` |
| APK | `android/app/build/outputs/apk/debug/app-debug.apk`, **1,784,852 bytes**, `versionName='0.1.0'`, `sdkVersion:'26'`, `targetSdkVersion:'34'` |
| Attached phones | **none** (`adb devices` → empty list) |

**Legend:** ✅ executed now · ⛔ command ready, not executed here · ⚠️ works but
the result may surprise you.

---

## 0. Who owns what, and which port

```
  PHONE (headset)                                  MAC (computer)
  ───────────────                                  ──────────────
  camera ─► H.264 encode ──┐                       ┌─► Mac VIO / hand tracking
  IMU 200 Hz ──────────────┼── UDP ──► :47777 ────►│
  ARCore poses (optional) ─┘                       │   tracking → scene → render
                                                   │
  display ◄── MediaCodec ◄── UDP ◄── replies to ◄──┘   (Blender on :47790,
              (H.264)                  the phone's       optional, same Mac)
                                       source port
```

* The Mac **listens on UDP 47777**; the phone sends from an ephemeral port and
  the Mac replies to the address it last heard from. You never configure the
  phone's source port.
* Blender is **TCP 47790**, Mac-local only. The phone never contacts Blender.
* Pairing is a 6-digit code printed by the Mac, valid for that server run.

---

## Part A — the Mac device

### A1. Preflight (✅ audited)

```bash
cd /path/to/orbitals
.venv/bin/python -c "import sys, numpy; print(sys.version.split()[0], 'numpy', numpy.__version__)"
# 3.9.6 numpy 2.0.2

.venv/bin/python -c "import av; print('av', av.__version__)"
# av 15.1.0

.venv/bin/python -m pytest -q
# 407 passed   (18.5 s; exit 0)
```

If `import av` fails, install it with `.venv/bin/python -m pip install -e '.[video]'`;
without it the server falls back to raw RGB and logs a warning — the session
still works, but at ~82 MB/s for 1280×720 it will not survive Wi-Fi.

### A2. Choose a profile before starting

| Profile | Renderer | Per eye | Display codec | What it is for |
| --- | --- | --- | --- | --- |
| `config/mac.json` | CPU rasteriser | 640×720 | **H.264** (8 Mbps) | first real-phone session; honest picture, **not** 30 FPS (CPU path measures ~23 FPS at this size) |
| `config/mac.blender-30fps.json` | Blender **Workbench** | 400×400 | H.264 | the only profile measured at **33.4 FPS** end to end; soft/flat image, stretched to the panel |
| no config | software | 640×720 | raw RGB | simulator/diagnostics only |
| `--renderer blender` + `config/mac.json` | Blender **Eevee** | 640×720 | H.264 | quality, ~10–12 FPS on this Mac |

`config/mac.blender-30fps.json` sets `"encrypt": true`; the server honours the
config value as well as `--encrypt` (covered by
`tests/test_app_runtime.py::test_profile_encryption_and_auth_are_honoured`).

### A3. Start the Mac server (✅ audited)

Terminal 1:

```bash
cd /path/to/orbitals
ipconfig getifaddr en0            # the address the phone must use, e.g. 192.168.1.42
.venv/bin/vrlink-server --config config/mac.json
```

Expected first lines:

```
PAIRING CODE: 481920  (enter this on the phone)
Mac application running: renderer=software tracking=... gestures=mediapipe
```

Leave it running — that terminal **is** the session. `Ctrl-C` ends it and
invalidates the code.

Variants:

```bash
# 30 FPS profile, requires a running Blender worker (A4)
.venv/bin/vrlink-server --config config/mac.blender-30fps.json

# explicit failure instead of a silent CPU fallback
.venv/bin/vrlink-server --config config/mac.json --renderer blender --strict-renderer

# no phone at all (whole pipeline, synthetic phone)
.venv/bin/vrlink-server --simulate --frames 30
```

✅ Audited strict-mode failure (no Blender listening):

```
ERROR vrlink.app.mac: Blender render bridge unreachable at 127.0.0.1:47790.
Start the VR Link add-on server (or blender/vrlink_render_worker.py), ...
exit code 1
```

✅ Audited `--simulate --frames 5`: exit 0, JSON report printed (and written with
`--report`), composite frame written with `--save-frame` (PPM when Pillow is
absent).

### A4. Blender worker, only for the Blender profiles (✅ audited)

Terminal 2 — either the GUI add-on (N-panel → VR Link → Start server) or:

```bash
cd /path/to/orbitals
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \
    --python blender/vrlink_render_worker.py -- --port 47790
# [vrlink-worker] serving 127.0.0.1:47790 (blender 5.1.0)
```

Verify from Terminal 3 instead of trusting the log:

```bash
.venv/bin/vrlink-bridge-check
```

✅ Audited output (exit 0):

```
PASS: 6 poses rendered fresh, with stereo disparity on >= 0.2% of pixels,
and the repeated pose reproduced byte-for-byte
```

Measured 28–33 ms per eye after the first (126 ms) eye.

```bash
.venv/bin/python tools/audit_frames.py 47790 30 --config config/mac.blender-30fps.json
```

✅ Audited: `29.74 ms p50, 31.69 ms p95`, **33.4 FPS over 30 frames**, 210
datagrams, 0.96 MB/frame, `VERDICT: within 30 FPS budget at p95`.

### A5. Confirm the Mac is actually listening (✅ audited command, run while serving)

```bash
lsof -nP -iUDP:47777
# Python  ...  UDP *:47777
lsof -nP -iTCP:47790 -sTCP:LISTEN     # only when Blender is serving
```

If `lsof` shows nothing, the server is not running or bound elsewhere
(`--port`, `--config`).

### A6. The firewall prompt

On the first bind macOS may ask whether `python3.9`/`Python` may accept incoming
connections. **Allow it.** If you dismissed the prompt, the phone's datagrams
are dropped silently and the phone reports “no reply … after 5000ms”. Check
System Settings → Network → Firewall → Options.

### A7. Stop cleanly

`Ctrl-C` in the server terminal, then `pkill -f vrlink_render_worker.py` for the
headless worker. Confirm `lsof -nP -iUDP:47777` is empty and
`lsof -nP -iTCP:47790` is empty.

---

## Part B — the phone device

### B1. Preflight (✅ audited)

```bash
adb devices
# List of devices attached        <- empty here; it must show your phone as "device"
```

If it says `unauthorized`, unlock the phone and accept the USB-debugging prompt.
If it says nothing, enable Developer options → USB debugging. Wireless adb is
possible but not required; use USB for the first run.

### B2. Build and prove the APK (✅ audited)

```bash
cd /path/to/orbitals/android
JAVA_HOME=$(/usr/libexec/java_home -v 17) ./gradlew assembleDebug

~/Library/Android/sdk/build-tools/34.0.0/aapt2 dump badging \
    app/build/outputs/apk/debug/app-debug.apk | head -8
```

✅ Audited `BUILD SUCCESSFUL` (759 ms incremental, 36 tasks), APK 1,784,852 bytes,
badging: `package: name='com.vrlink.phone' versionCode='1' versionName='0.1.0'`,
`sdkVersion:'26'`, `targetSdkVersion:'34'`, permissions `INTERNET`,
`ACCESS_NETWORK_STATE`, `CAMERA`, `WAKE_LOCK`, label `VRLink`.

The manifest fixes `android:screenOrientation="landscape"` and declares
gyroscope + accelerometer as **required** — the APK will not install on a phone
without both, which is deliberate.

### B3. Install and launch (⛔ unverified — no device attached)

```bash
cd /path/to/orbitals
adb install -r android/app/build/outputs/apk/debug/app-debug.apk
# Success

adb shell am start -n com.vrlink.phone/.MainActivity
```

Alternative install through Gradle: `cd android && ./gradlew installDebug`.

### B4. Watch it live (⛔ unverified)

```bash
adb logcat -c
adb logcat -s VrLink VrLink.Main VrLink.Sensors VrLink.Camera VrLink.Display VrLink.ARCore
```

What each tag means and the lines that prove the corresponding subsystem started:

| Tag | Success line to look for |
| --- | --- |
| `VrLink.Sensors` | `IMU started: {accelerometer=true, gyroscope=true, magnetometer=true, rotation_vector=true}` |
| `VrLink.Main` | `sensor capabilities: {...}` |
| `VrLink` | `link started toward 192.168.x.y:47777` → `pairing challenge received (encryption=…)` → `paired with the Mac (encryption=…)` |
| `VrLink.Display` | `surface created (generation 1)` → `decoder ready: video/avc 1280x720` |
| `VrLink.Camera` | `camera streaming 640x480 @30 with H.264` |
| `VrLink.ARCore` | `ARCore session started` (or `ARCore unavailable, falling back to Mac-side VIO: …`) |

If `VrLink.Display` never prints `decoder ready`, the phone is receiving frames
but not decoding them — capture the next 20 lines of that tag; they name the
failure (`decoder init failed: …`).

### B5. Pair on the phone UI (⛔ unverified)

The app opens in landscape with a centred panel:

1. **Mac address (host or host:port)** — pre-filled with the placeholder
   `192.168.1.10:47777`. **Replace it** with the `ipconfig` result from A3.
2. **Pairing code from the Mac** — the six digits from A3.
3. **Connect & enter VR** — hides the panel and starts sensors/tracking/camera.

Expected status transitions, all visible on the panel:

```
connecting to 192.168.1.42:47777
6DoF: Mac-side VIO (ARCore unsupported here), paired — rtt 3 ms | loss 0.0% | 30.0 fps
```

The prefix must be one of:

* `6DoF: ARCore on the phone` — phone-side tracking, no camera stream needed;
* `6DoF: Mac-side VIO (...)` — the Mac tracks from the phone's camera; camera
  permission is required.

If it says `This phone has no gyroscope/accelerometer`, stop: there is no 6DoF
on that device.

Tap the screen to bring the panel back; **Disconnect** ends the session and
releases camera + IMU.

**Calibrate** and **Recenter** send control commands to the Mac; use Recenter if
the world origin is behind you.

### B6. Permissions and ARCore (⛔ unverified)

* First Connect triggers the **camera** runtime prompt. Deny it and you get
  `camera denied (no VIO/hand tracking)` — the app still pairs, but Mac VIO has
  no images.
* If ARCore is supported but not installed, the app shows the Play Store install
  prompt via `ArCoreBackend.requestInstall`. Declining leaves the Mac-VIO path.
* On the M06, ARCore support is unconfirmed. Either outcome is a supported path;
  record which one you saw.

---

## Part C — run both together

Order matters: renderer → Mac → phone. The phone can connect before the
renderer, but the first frames will be CPU-rendered.

```bash
# Terminal 1 — renderer (optional; skip for the software profile)
cd /path/to/orbitals
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \
    --python blender/vrlink_render_worker.py -- --port 47790

# Terminal 2 — Mac application (prints the code)
cd /path/to/orbitals
ipconfig getifaddr en0
.venv/bin/vrlink-server --config config/mac.json
#   PAIRING CODE: 481920

# Terminal 3 — phone
cd /path/to/orbitals/android
JAVA_HOME=$(/usr/libexec/java_home -v 17) ./gradlew installDebug
adb logcat -c && adb logcat -s VrLink VrLink.Main VrLink.Sensors VrLink.Camera VrLink.Display
#   then on the phone: 192.168.x.y:47777 + 481920 → Connect & enter VR
```

**Checkpoints, in order**

| # | Where | Pass condition |
| --- | --- | --- |
| 1 | Mac log | `PAIRING CODE: …` printed, no traceback |
| 2 | Mac | `lsof -nP -iUDP:47777` shows the process |
| 3 | Phone log | `link started toward …` |
| 4 | Phone status | reaches `paired` within ~2 s |
| 5 | Phone log | `decoder ready: video/avc …` within ~1 s of the first frame |
| 6 | Phone screen | stereo image, centre-line overlay, no tearing |
| 7 | Phone status | `rtt`, `loss`, `fps` update every second |
| 8 | Mac log | `frames=… fps=…` line every 2 s, `drops` not climbing fast |
| 9 | 6DoF | lean forward/sideways: the world translates, not just rotates |
| 10 | Mac log | `pairing accepted; channel established (encryption=True/False)` matches the profile |

**The 6DoF acceptance test** is translational parallax, not “it looks 3D”. Lean
left and right: near objects must move against the background. Rotation-only is
a failure even if the picture is perfect.

**What “working” looks like numerically** (from measured Mac-side runs):

* `vrlink-bridge-check`: 6 poses, disparity 0.66–5.72 %, 28–33 ms/eye;
* `tools/audit_frames.py … 30`: 33.4 FPS, p95 31.7 ms;
* phone: `display` FPS within a few frames of the Mac's send rate; `loss` under
  ~1 % on a clean 5 GHz network.

**Encryption:** start with `--encrypt` (or use the 30 FPS profile, which enables
it) once basic streaming works. The phone learns the setting from the handshake;
there is no phone-side switch. If pairing succeeds but no frames arrive with
encryption on, that is a cipher/MTU bug worth reporting, not a config error.

---

## Part D — running either device alone

**Mac only (✅ works, no phone):**

```bash
.venv/bin/vrlink-sim --real-socket --encrypt --codec h264 --frames 12 --render-size 320
# 12/12 received, missed 0, 0.089 MB
.venv/bin/vrlink-server --simulate --frames 60
.venv/bin/vrlink-bench --all
.venv/bin/vrlink-calib
```

**Phone only (⛔):** you can build, install, launch and read logs, but nothing
streams without the Mac — the app will sit at `connecting …` and then report
`Disconnected: no reply from … after 5000ms — reconnecting…`. That message is
the proof the app and network stack are alive.

---

## Part E — diagnostics, by symptom

| Symptom | First check | Likely cause |
| --- | --- | --- |
| Phone says `no reply … after 5000ms` | `lsof -nP -iUDP:47777` on the Mac; `ipconfig getifaddr en0` | wrong IP/port, server not running, firewall denied, AP client isolation |
| Reaches `link up, pairing` then `Pairing failed` | re-read the code in the Mac terminal | stale code (server restarted) or typo; codes are per-run |
| `paired`, but screen stays black | `adb logcat -s VrLink.Display` | decoder init/keyframe issue; check for `decoder ready` and `decoder init failed` |
| Mac log shows `frames=…` but phone FPS is 0 | phone log `VrLink` for reassembly drops | packet loss, or MTU/encryption mismatch |
| Image but no parallax | phone status prefix | Mac VIO without camera frames, or ARCore in `PAUSED` |
| `camera: camera error 1` / “in use” | status line, `VrLink.Camera` | camera held by ARCore or another app; disconnect ARCore path |
| Choppy, high RTT | `vrlink-server --log-level DEBUG`; Wi-Fi band | 2.4 GHz congestion, CPU rasteriser at 640×720 |
| `Blender render bridge unreachable` | `lsof -nP -iTCP:47790` | worker/add-on not running, or port changed |
| APK will not install | `adb install` output | missing gyro/accel (declared required), or older than Android 8.0 |

Mac-side health, in one line each:

```bash
.venv/bin/vrlink-sim --frames 12 --render-size 320       # pipeline healthy?
.venv/bin/vrlink-bridge-check                            # Blender honest?
.venv/bin/vrlink-server --simulate --frames 5            # app loop healthy?
```

---

## Part F — what this audit actually proved

| Claim | Status |
| --- | --- |
| Mac package runs on Python 3.9.6 with numpy 2.0.2 and PyAV 15.1.0 | ✅ executed |
| 407 tests pass, 0 skipped | ✅ executed |
| Server starts, prints a code, binds 47777, serves `--simulate` | ✅ executed (bind verified with `lsof` in earlier audit runs) |
| Blender worker serves, bridge-check PASS, 33.4 FPS at the 30 FPS profile | ✅ executed (Blender 5.1.0) |
| Strict renderer mode fails with a named diagnostic | ✅ executed (exit 1) |
| Profile `encrypt: true` and `require_auth` are honoured | ✅ new unit test |
| APK builds, is valid, has the right package/permissions/SDK | ✅ executed (`assembleDebug`, `aapt2`) |
| Phone installs, launches, pairs, decodes, displays, tracks | ⛔ **not executed** — no device attached |
| Phone camera encode and Mac-side decode of that stream | ⛔ not executed on device; the Mac decoder is unit-tested with a real H.264 access unit |
| ARCore on the M06 | ⛔ unknown (certification unresolved) |
| Reconnect after Wi-Fi loss | ⛔ logic implemented, not exercised on hardware |

---

## Part G — record the result

When you run it on a device, add one row to `docs/COMPATIBILITY.md`:

```
| <phone model> / Android <version> | <date> | paired, decoder ready 1280x720,
display <n> fps, rtt <n> ms, loss <n>%, ARCore <yes/no>, 6DoF <pass/fail> |
```

Include the `adb logcat` lines you relied on. If something failed, record the
failure — that row is more valuable than a success you cannot reproduce.

---

## Command index

| Purpose | Command |
| --- | --- |
| Mac IP | `ipconfig getifaddr en0` |
| Run server | `.venv/bin/vrlink-server --config config/mac.json` |
| Run 30 FPS profile | `.venv/bin/vrlink-server --config config/mac.blender-30fps.json` |
| Fail if Blender is absent | add `--renderer blender --strict-renderer` |
| Blender worker | `Blender --background --factory-startup --python blender/vrlink_render_worker.py -- --port 47790` |
| Bridge health | `.venv/bin/vrlink-bridge-check` |
| Frame rate | `.venv/bin/python tools/audit_frames.py 47790 30 --config config/mac.blender-30fps.json` |
| Simulated phone | `.venv/bin/vrlink-sim --real-socket --encrypt --codec h264 --frames 12 --render-size 320` |
| Build APK | `cd android && JAVA_HOME=$(/usr/libexec/java_home -v 17) ./gradlew assembleDebug` |
| Install | `adb install -r android/app/build/outputs/apk/debug/app-debug.apk` |
| Launch | `adb shell am start -n com.vrlink.phone/.MainActivity` |
| Logs | `adb logcat -s VrLink VrLink.Main VrLink.Sensors VrLink.Camera VrLink.Display VrLink.ARCore` |
| Uninstall | `adb uninstall com.vrlink.phone` |
