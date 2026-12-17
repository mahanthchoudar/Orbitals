# Setup

Two machines: the **Mac** (does the work) and the **Samsung Galaxy M06** (is the
headset). Both must be on the same Wi-Fi network.

> This page is the narrative walkthrough. For a command-by-command reference —
> every script, every flag, and the directory to run each in — see
> [RUNBOOK.md](RUNBOOK.md).

---

## Part 1 — The Mac

### 1.1 Install

```bash
cd prototype-2
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

That installs `vrlink` plus five console scripts:

| Script | Purpose |
| --- | --- |
| `vrlink-server` | the Mac application |
| `vrlink-sim` | simulated phone + end-to-end harness |
| `vrlink-bench` | performance benchmark |
| `vrlink-calib` | world-origin calibration |
| `vrlink-bridge-check` | does the running Blender bridge render fresh, correctly-stereo frames? |

Only **numpy** is required. Optional extras, each enabling one capability:

```bash
.venv/bin/python -m pip install av          # H.264 decode/encode on the Mac
.venv/bin/python -m pip install mediapipe   # real hand tracking
.venv/bin/python -m pip install pillow      # PNG (not PPM) from --save-frame
```

Without `av`, the Mac cannot decode the phone's camera stream, so **VIO and hand
tracking have no images**. Without `mediapipe`, hand source falls back to the mock
hand. Neither is fatal — the app logs and continues.

### 1.2 Sanity check with no phone at all

```bash
.venv/bin/vrlink-sim                 # full pipeline, simulated phone
.venv/bin/vrlink-bench --all         # measured render costs
.venv/bin/python -m pytest           # 407 tests
```

If those pass, install nothing else and go to Part 2.

### 1.3 Blender (optional, for real quality)

Install Blender, then:

1. Open Blender.
2. **Edit → Preferences → Add-ons → Install…**, choose
   `prototype-2/blender/vrlink_addon.py`.
3. Enable **"VR Link Render Server"** (category *Render*).
4. In the 3D viewport's sidebar (press `N`), find the **VR Link** tab and click
   **Start server**. It listens on `127.0.0.1:47790`.

Then run the server with `--renderer blender` or the Blender config profile. If
Blender is not listening, the Mac logs a warning and renders with the CPU
rasteriser instead.

### 1.4 Find the Mac's IP

```bash
ipconfig getifaddr en0        # Wi-Fi
```

You need `IP:47777`.

---

## Part 2 — The phone

### 2.1 Build

```bash
cd prototype-2/android
./gradlew assembleDebug
```

First build downloads Gradle 8.7, AGP 8.5.2, Kotlin 2.0.21 and ARCore (~1–2 min).
The APK lands at `app/build/outputs/apk/debug/app-debug.apk`.

`local.properties` must point at your Android SDK (`sdk.dir=...`); it is already
written for `~/Library/Android/sdk`. `ANDROID_HOME` also works.

### 2.2 Install

```bash
adb install -r app/build/outputs/apk/debug/app-debug.apk
# or:  ./gradlew installDebug
```

### 2.3 Grant the camera permission

The app asks on first connect. Grant it: the camera feed is what lets the Mac do
VIO and hand tracking. Deny it and you keep ARCore-or-nothing, with no hands.

---

## Part 3 — The DIY headset

A cardboard-class headset. Two lenses, ~45 mm from the screen, 63 mm apart.

* Put the phone in **landscape**.
* The app draws a **centre line per eye** and an eye-split line as an alignment
  overlay, so you can seat the phone without guessing.
* `ipd_mm`, `lens_eye_to_screen_mm`, `lens_fov_deg`, and the distortion
  coefficients live under `display` in the config. Adjust `lens_distortion_k`
  first if the image looks wrong.

---

## Part 4 — Run it

### On the Mac

```bash
.venv/bin/vrlink-server --config config/mac.json
```

It prints:

```
PAIRING CODE: 482913  (enter this on the phone)
```

Useful flags:

| Flag | Effect |
| --- | --- |
| `--renderer software\|blender\|null` | override the configured renderer |
| `--tracking auto\|mac_vio\|simulated\|imu_only` | override the tracking backend (arcore removed) |
| `--gestures mock\|mediapipe\|phone` | override the hand source |
| `--encrypt` | enable the authenticated channel |
| `--pairing-code 123456` | fix the code instead of generating one |
| `--seconds 30` | stop after 30 s |
| `--report out.json` | write a JSON report |
| `--save-frame out.png` | save the last composite |
| `--simulate` | no phone at all |

### On the phone

1. Launch **VRLink**.
2. Enter the Mac's address, e.g. `192.168.1.24:47777`.
3. Enter the 6-digit pairing code.
4. Tap **Connect & enter VR**. The setup panel hides; **tap the screen** to bring
   it back.

The status line reports which path you got, for example
`6DoF: Mac-side VIO, paired — rtt 12 ms | loss 0.0% | 30.0 fps`.

5. **Calibrate** and **Recenter** send control commands to the Mac.
6. **Disconnect** ends the session. There is also a `shutdown` command the Mac
   handles.

---

## Part 5 — First real session checklist

1. Run the Mac server; note the code.
2. Connect the phone; watch for `paired`.
3. Confirm the status line names a 6DoF source.
4. Hold the phone still and tap **Calibrate** — the Mac averages poses to define
   the origin and reports drift.
5. Turn your head: the world must rotate 1:1, with no roll when you yaw.
6. Move your head forward: the world must come closer. **This is the 6DoF check.**
   If only rotation works, the pose stream is not being sent — check the status
   line.
7. Put a hand in view: pinch to grab the cube, move, roll your hand to rotate it,
   release.

If step 6 fails, that is the single most important thing to debug. See
[docs/TROUBLESHOOTING.md](TROUBLESHOOTING.md).
