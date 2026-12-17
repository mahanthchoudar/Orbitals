# Installation

Two halves: the **Mac** (Python server) and the **phone** (Android app). The
phone never talks to Blender; Blender is optional on the Mac.

## 1. Mac — the server

Requirements: macOS 12+, Python 3.9+, ~200 MB of disk (Blender excluded).

```bash
cd prototype-2
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[video]'    # [video] = PyAV/H.264
```

Optional extras:

```bash
.venv/bin/python -m pip install -e '.[hand]'     # MediaPipe hand tracking
.venv/bin/python -m pip install pillow           # PNG --save-frame instead of PPM
```

Check it:

```bash
.venv/bin/vrlink-sim --frames 12 --render-size 320
.venv/bin/python -m pytest                       # 407 tests, no hardware
```

Start the server:

```bash
ipconfig getifaddr en0                           # the phone needs this IP
.venv/bin/vrlink-server --config config/mac.json
```

It prints `PAIRING CODE: 123456`. The code changes on every run and is never
written to disk. If macOS asks whether Python may accept incoming connections,
allow it — otherwise the phone's datagrams are dropped.

### Blender (optional, needed for the 30 FPS profile)

1. Install Blender 5.x from blender.org.
2. Blender → **Edit → Preferences → Add-ons → Install…** →
   `blender/vrlink_addon.py`, then tick **VR Link Render Server**.
3. 3D Viewport → `N` → **VR Link** → **Start server** (127.0.0.1:47790).

Headless alternative (what CI-like checks use):

```bash
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \
    --python blender/vrlink_render_worker.py -- --port 47790
```

Verify with `.venv/bin/vrlink-bridge-check` (exit 0 and `PASS: 6 poses …`).

## 2. Phone — the app

Build it yourself (no release APK is published yet):

```bash
cd android
JAVA_HOME=$(/usr/libexec/java_home -v 17) ./gradlew assembleDebug
# APK: app/build/outputs/apk/debug/app-debug.apk
```

Install over USB with developer options + USB debugging enabled:

```bash
adb install -r app/build/outputs/apk/debug/app-debug.apk
# or: ./gradlew installDebug
```

Requirements: Android 8.0 (API 26) or newer, a rear camera, an accelerometer and
a gyroscope. ARCore is used when the device supports it; otherwise the Mac does
the tracking from the camera stream (allowed at runtime).

## 3. Pair

1. Phone and Mac on the **same Wi-Fi** (guest networks that isolate clients
   will not work).
2. Mac: `vrlink-server` is running and shows a code.
3. Phone: enter `192.168.x.y:47777` and the 6-digit code → **Connect**.
4. Status should read `paired`; then put the phone in the headset.

If it does not connect, see [TROUBLESHOOTING.md](TROUBLESHOOTING.md). The server
log and the phone's `adb logcat -s VrLink` between them name the failure.

For the step-by-step device audit — exact commands, expected log lines,
checkpoints and a symptom→cause table — see
[AUDIT_RUN_DEVICES.md](AUDIT_RUN_DEVICES.md).

## 4. Headset

`docs/SETUP.md` covers the DIY optics, IPD and lens parameters.
