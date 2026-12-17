# Runbook — every script, every flag, and where to run it

A complete, copy-pasteable tutorial for **every runnable entry point** in this
project. If you only read one file before running the system, `docs/HANDOFF.md`
is the context; this is the step-by-step.

**How to read this:** every command block states the directory it must run in.
Commands are copy-pasteable as-is. `${ROOT}` always means
`/path/to/orbitals`.

> For a record of which of these were actually **executed** (with real output,
exit codes, and the gaps found), see
> [AUDIT_RUN_ALL.md](AUDIT_RUN_ALL.md). This file is how to run things; that one
> is what happened when they were run.

---

## 0. The complete map of what is runnable

| # | Command | Run it in | What it is |
| --- | --- | --- | --- |
| 1 | `.venv/bin/python -m pip install -e .` | `${ROOT}` | once: installs the package + 5 console scripts |
| 2 | `.venv/bin/python -m pytest` | `${ROOT}` | the 407-test suite |
| 3 | `.venv/bin/vrlink-sim` | `${ROOT}` | simulated phone, whole pipeline, no hardware |
| 4 | `.venv/bin/vrlink-bench` | `${ROOT}` | render performance + budget pass/fail |
| 5 | `.venv/bin/vrlink-calib` | `${ROOT}` | world-origin calibration |
| 6 | `.venv/bin/vrlink-server` | `${ROOT}` | **the Mac application.** The only one that needs a phone |
| 7 | `blender/vrlink_addon.py` | **inside Blender** | Eevee stereo render server |
| 8 | `./gradlew assembleDebug` | `${ROOT}/android` | builds the phone APK |
| 9 | `adb install -r ...apk` | any dir | installs the APK on the phone |
| 10 | `aapt2 dump badging ...apk` | any dir | proves the APK is valid |
| 11 | `adb logcat` | any dir | the phone's live log (the main debugging tool) |

**Start order for a real session: Blender (7) → Mac (6) → phone (8→9).**
The phone never talks to Blender; it only talks to the Mac.

---

## Part A — on the Mac

### A0. One-time setup

```bash
cd /path/to/orbitals
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

`-e` is *editable*: the console scripts point at `src/vrlink/`, so Python edits
take effect immediately. **Re-run this command** after editing `pyproject.toml`
or adding a console script.

Optional extras (each unlocks a feature; none are required to run):

```bash
.venv/bin/python -m pip install pillow      # --save-frame writes a real PNG instead of a PPM
.venv/bin/python -m pip install mediapipe   # real hand tracking (--gestures mediapipe)
.venv/bin/python -m pip install -e '.[video]'  # PyAV: H.264 encode + camera decode
```

Confirm the four scripts exist:

```bash
ls .venv/bin/vrlink-*
# vrlink-bench  vrlink-bridge-check  vrlink-calib  vrlink-server  vrlink-sim
```

### A1. The test suite — 407 tests

```bash
cd /path/to/orbitals
.venv/bin/python -m pytest
```

Expected: `407 passed in ~18s`. Exit code 0.

Useful variants:

```bash
.venv/bin/python -m pytest -k protocol                  # one topic
.venv/bin/python -m pytest tests/test_end_to_end.py     # the integrated tests
.venv/bin/python -m pytest -x                           # stop at the first failure
```

> If you pipe this through `tail` or `grep`, the pipe's exit code replaces
> pytest's. Use `set -o pipefail`.

### A2. `vrlink-sim` — simulated phone, no hardware

```bash
cd /path/to/orbitals
.venv/bin/vrlink-sim
```

This runs the **real** `MacApplication` against a simulated phone: pairing,
pose streaming, rendering, stereo composite, lens warp, and the gesture path.
It is the fastest way to know the code stack is healthy.

Every flag:

| Flag | Meaning |
| --- | --- |
| `--frames N` | stop after N frames |
| `--render-size N` | per-eye width in px (height follows the panel) |
| `--renderer {software,blender,null}` | which renderer to drive |
| `--real-socket` | use **real UDP sockets** instead of the in-process loopback |
| `--encrypt` | run the whole session over the sealed channel |
| `--drop-rate F` | simulate packet loss, e.g. `0.05` for 5 % |
| `--no-auth` | skip the pairing handshake (diagnostics only) |
| `--fps N` | simulated phone capture rate |
| `--json` | machine-readable output |
| `--out FILE` | write the report JSON to a file |

The commands that matter, in increasing realism:

```bash
# 1. fast sanity
.venv/bin/vrlink-sim --frames 30 --render-size 320

# 2. over real UDP — THE important one (see the warning below)
.venv/bin/vrlink-sim --real-socket --frames 10 --render-size 320

# 3. real UDP + encryption
.venv/bin/vrlink-sim --real-socket --encrypt --frames 10 --render-size 320

# 4. encrypted + lossy, to watch the assembler survive
.venv/bin/vrlink-sim --real-socket --encrypt --drop-rate 0.05 --frames 20

# 5. save a machine-readable report
.venv/bin/vrlink-sim --frames 30 --render-size 320 --json --out /tmp/sim.json

# 6. the H.264 display stream, over real UDP and encrypted
#    (needs the 'video' extra; prints bytes received and encode cost)
.venv/bin/vrlink-sim --real-socket --encrypt --codec h264 --frames 24 --render-size 640
```

`--codec h264` swaps the payload the phone receives: the Mac encodes the
composite with libx264 and the header declares codec 1 instead of raw RGB. It is
the Wi-Fi path — measured 0.33 MB for 24 frames at 1280x640 versus 24.6 MB raw,
with ~1.6 ms of encode per frame. `--codec raw` (the default) is the
no-extra-dependency path. Nothing else about the run changes, which is the point:
the transport, encryption and reassembly are identical either way.

Real output of `.venv/bin/vrlink-sim --frames 30 --render-size 320` (single run;
expect a few percent of run-to-run variance):

```
frames rendered      : 30
wall time            : 1.167 s (25.71 fps effective)
phone frames received: 30 (missed 0)
e2e latency          : p50 38.53 ms, p95 39.14 ms, mean 38.83 ms
bandwidth            : 18.432 MB received
mac pipeline         : {'n': 30, 'mean': 38.195, 'p50': 37.862, ...}
renderer             : software
tracking             : simulated (TRACKING)
gesture events       : {'open_palm': 30}
```

`phone frames received` equal to `frames rendered`, with `missed 0`, is the pass
condition. Note `25.71 fps effective` here is the **loopback** figure at 320 px
with the CPU renderer — it is not a claim about the real 30 FPS target, which is
measured by `vrlink-bench` (see A3).

> **Always include `--real-socket` and a realistic `--render-size` when you
> touch the networking code.** A 96 px test frame is ~55 KB and fits in one UDP
> datagram, which is exactly how a total frame-delivery failure hid here for a
> long time. If your test frame fits in one datagram, you are not testing the
> transport.

### A3. `vrlink-bench` — where the milliseconds go

```bash
cd /path/to/orbitals
.venv/bin/vrlink-bench --all
```

| Flag | Meaning |
| --- | --- |
| `--all` | sweep every renderer × size × lens combination |
| `--renderer {software,blender,null}` | one renderer only |
| `--eye-size N` | per-eye width in px (height follows the panel) |
| `--lens` | enable lens correction (off by default — it is expensive) |
| `--frames N` | frames per measurement |
| `--json` | machine-readable |

Focused runs:

```bash
.venv/bin/vrlink-bench --renderer null --eye-size 640 --lens   # isolates the warp
.venv/bin/vrlink-bench --renderer software --eye-size 320      # the realistic CPU path
.venv/bin/vrlink-bench --all --json
```

Read the output like this — the **`ok` column is the 33.3 ms / 30 FPS budget**:

```
renderer  eye       lens  p50 ms   p95 ms   fps     ok
null      640x720   True  26.373   29.517   37.5    True     <- lens warp alone fits
software  640x720   False 42.731   43.309   23.4    False    <- CPU path misses it
blender-loopback640x720 True 68.733 69.554   14.5    False
```

Two things the table will teach you:

* `renderer null` measures the **frame pipeline and lens warp with rendering
  removed**. It is how you tell "the renderer is slow" from "we are slow".
* **`blender-loopback` rows are not Eevee.** With nothing listening on port
  47790, `make_renderer("blender")` degrades to the CPU rasteriser and logs
  `Blender bridge unavailable (...); using software`. Those rows are the CPU
  rasteriser wearing Blender's name.

Current reality: the CPU path **does not** meet 30 FPS at 640×720. Use a smaller
`--eye-size`, or run Blender (Part B).

### A3b. `tools/audit_frames.py` — complete stereo frames per second

`vrlink-bench` times `FramePipeline`, which stops before serialisation and
handing the frame to the network. This measures the whole per-frame path —
scene update, both eyes, lens warp, composite, serialise, UDP fragmentation and
send to a local sink — and reports sustained FPS from the summed per-frame work
(its own verification work is timed separately, so it cannot flatter the result):

```bash
.venv/bin/python tools/audit_frames.py 47790 30                                  # quality profile
.venv/bin/python tools/audit_frames.py 47790 30 --config config/mac.blender-30fps.json
.venv/bin/python tools/audit_frames.py 47790 30 --engine workbench --eye-size 400 --no-compress
```

Measured 2026-10-24 on this Mac (Blender 5.1, M-series, 640×720 unless stated):

| configuration | frame p50 | p95 | sustained |
| --- | --- | --- | --- |
| **as found**: PNG readback, 8 samples, shadows on, zlib bridge | 276.9 ms | 291.4 ms | **3.6 FPS** |
| `config/mac.blender.json` (Eevee, 2 samples, no shadows, BMP, no zlib) | 83.7–104.6 ms | 119.2 ms | **9.9–11.9 FPS** |
| `config/mac.blender-30fps.json` (Workbench, 400×400, no zlib) | **29.9 ms** | **30.8 ms** | **33.4 FPS** |

Two profiles ship for a reason. The quality profile keeps Eevee's materials,
lights and 640×720 eyes and cannot reach 30 FPS: the two renders alone are
~80 ms, because Blender's per-render cost is dominated by a ~30 ms fixed
overhead plus ~7.8 ms per Eevee sample. The 30 FPS profile reaches the target by
using Workbench (flat shading, no materials or shadows) and 400×400 eyes.
Nothing in between was verified to sustain 30 FPS: 448×448 measured 29.5 FPS and
480×480 26.5 FPS.

### A4. `vrlink-calib` — world origin

```bash
cd /path/to/orbitals
.venv/bin/vrlink-calib
```

| Flag | Meaning |
| --- | --- |
| `--samples N` | how many pose samples to average |
| `--backend NAME` | which tracking backend to calibrate |
| `--baseline-m F` | real-world length of a straight test move, in metres — this is how you fix the **scale** |
| `--gyro-samples N` | samples used for the gyro-bias estimate |
| `--out FILE` | write the calibration JSON |
| `--json` | machine-readable |

```bash
# default: simulated backend, checks origin stability
.venv/bin/vrlink-calib

# fix scale against a measured 1 m move, and keep the result
.venv/bin/vrlink-calib --baseline-m 1.0 --backend mac_vio --out config/calib.json
```

Sample output:

```
backend        : simulated
origin position: [-0.0, 0.0573, -0.001]
origin yaw     : 0.01 deg
floor height   : 0.0573 m
drift          : 0.01111 m  (OK)
scale          : 1.0
note           : origin stable, drift 0.0111 m
```

`drift (OK)` means the origin is stable enough to use. **`scale` is the number to
watch** — `1.0` is correct; anything else means 1 virtual metre ≠ 1 real metre,
which is exactly what `--baseline-m` is for.

### A5. `vrlink-server` — the Mac application

This is the one that talks to a real phone.

```bash
cd /path/to/orbitals
.venv/bin/vrlink-server --config config/mac.json
```

It prints:

```
PAIRING CODE: 481920  (enter this on the phone)
```

…and listens on **UDP 47777**. Keep that terminal open; that is the session.

Every flag:

| Flag | Meaning |
| --- | --- |
| `--config FILE` | JSON profile. `config/mac.json`, `config/mac.simulate.json`, `config/mac.blender.json`, `config/mac.blender-30fps.json` |
| `--renderer {software,blender,null}` | override the profile |
| `--tracking {auto,arcore,mac_vio,simulated,imu_only}` | override the profile. **`imu_only` is not 6DoF** — diagnostics only |
| `--gestures {mock,mediapipe,phone}` | hand source: fake, Mac camera, or the phone's camera |
| `--simulate` | run with **no phone** (synthetic tracking + hands) |
| `--frames N` / `--seconds N` | stop automatically |
| `--port N` | override the bind port (default 47777) |
| `--encrypt` | seal the whole channel |
| `--no-auth` | skip pairing (diagnostics only) |
| `--pairing-code NNNNNN` | fix the code instead of generating one |
| `--report FILE` | write a JSON session report |
| `--save-frame FILE` | write the last composite frame. PNG if `pillow` is installed, otherwise a **PPM** at the same path with the extension changed (`out.png` → `out.ppm`); it logs which it did, and never fails |
| `--log-level LEVEL` | `DEBUG`, `INFO`, `WARNING`, … |
| `--json-logs` | one JSON object per log line (for scripts) |

The commands you will actually use:

```bash
# 0. no phone at all — a smoke test of the app itself
.venv/bin/vrlink-server --simulate --frames 30

# 1. real phone, CPU rendering
.venv/bin/vrlink-server --config config/mac.json

# 2. real phone, Blender/Eevee, encrypted (best picture, ~11 FPS)
.venv/bin/vrlink-server --config config/mac.blender.json

# 2b. real phone, the only profile that holds 30 FPS (Workbench 400x400)
.venv/bin/vrlink-server --config config/mac.blender-30fps.json

# 3. real phone, fixed code (easier than re-reading the terminal)
.venv/bin/vrlink-server --config config/mac.json --pairing-code 123456

# 4. a 30-second session that saves evidence to disk
.venv/bin/vrlink-server --config config/mac.json \
    --seconds 30 --report /tmp/session.json --save-frame /tmp/last-frame.png

# 5. the smoothest real-phone path today (smaller eyes, CPU renderer)
.venv/bin/vrlink-server --config config/mac.json --renderer software
```

Config profiles, and when to pick each:

| Profile | Renderer | Use it when |
| --- | --- | --- |
| `config/mac.json` | software | the default for a real M06; MediaPipe hands on the Mac |
| `config/mac.simulate.json` | software, 320 px | no hardware at all |
| `config/mac.blender.json` | **blender** | you have started the add-on server; 640×720 + encryption, quality first (~11 FPS) |
| `config/mac.blender-30fps.json` | **blender** | same, but frame rate first: Workbench 400×400, measured 33 FPS end to end |

### A6. Find the IP the phone needs

```bash
ipconfig getifaddr en0
```

That is the value you type into the phone as `192.168.x.y:47777`. If you are on
Ethernet it may be `en1` — check with `ipconfig getifaddr en1`.

---

## Part B — inside Blender

Blender runs its **own embedded Python**, so this is not a shell script you
`./run`. You install the add-on once, then click a button (or paste one line).

### B1. Install Blender

```bash
brew install --cask blender
```

### B2. Install the add-on — exact clicks

1. Open **Blender**.
2. **Edit → Preferences → Add-ons**.
3. Click **Install…** (top-right).
4. Navigate to and select:
   `/path/to/orbitals/blender/vrlink_addon.py`
5. Back in the add-ons list, tick the checkbox next to
   **"VR Link Render Server"** (category *Render*).
6. In the **3D Viewport**, press `N` to open the sidebar.
7. Click the **VR Link** tab.
8. Click **Start server**.

You should see `Listening on 127.0.0.1:47790`, plus live `renders:` and
`clients:` counters.

> **The server survives the Mac's scene uploads.** It used to stop answering
> after the first scene rebuild (Blender's `read_factory_settings` tears down the
> window-manager timer list, which killed the render callback). The add-on now
> empties the scene by deleting datablocks, so the timer keeps running. See
> `docs/TROUBLESHOOTING.md`.

> **It also survives loading a `.blend` now.** `bpy.app.timers.register` deletes
> a callback when a file is loaded unless it was registered `persistent=True`
> (the documented meaning of the flag), and the add-on used the default. Opening
> any `.blend` therefore left the port open, the panel saying *Listening*, and
> every request queued and never answered. The tick is now persistent, and
> **Start server** re-registers it if it ever goes missing — so the button
> repairs a bridge instead of you restarting Blender. Proven on Blender 5.1: a
> plain timer was gone after `wm.open_mainfile`, a persistent one survived.

### B3. Alternative: the Python Console

If the panel misbehaves, the same thing from Blender's **Scripting → Python
Console**:

```python
import sys
sys.path.append('/path/to/orbitals/blender')
import vrlink_addon
print(vrlink_addon.start_server(port=47790))
```

And to stop it:

```python
vrlink_addon.stop_server()
```

### B4. Checking the bridge is alive

From a normal Mac terminal (new tab):

```bash
lsof -nP -iTCP:47790 -sTCP:LISTEN        # should print a blender process
nc -z 127.0.0.1 47790 && echo "bridge up"
```

`nc -z` only proves the port is open. To prove Blender is *dispatching*, run
`vrlink-bridge-check`: its first act is a `ping`, and it fails in ~5 s with
`is not dispatching` (plus the repair) when the socket is up but the main-thread
render timer is gone. That is the difference between "Listening" in the panel
and a working bridge; a `.blend` load used to produce exactly that split.

When the Mac app connects, the panel's `clients:` counter increments and the
Blender terminal prints render timings.

**The add-on's log is a file, not just the console.** A Blender started from the
Dock has no visible console, so everything the add-on reports is appended to
`~/Library/Logs/vrlink/addon.log` (`VRLINK_ADDON_LOG` overrides the path, `-`
disables it). This used to be a file under the system temp directory, which on
macOS is a per-user `/var/folders/...` path, so no terminal could follow it:

```bash
tail -f ~/Library/Logs/vrlink/addon.log
# [12:44:34] listening on 127.0.0.1:47790; render timer registered=True
# [12:44:49] frame pixels read from png
```

If the log stops growing while the Mac waits, that is the first thing to check:
it says whether the render timer is still registered and whether a job is stuck.

### B4b. Optional: render in a background worker instead

Rendering in your Blender blocks its UI for the length of each eye (27-44 ms per
eye at 640x720 with the shipped quality profile, so the UI hitches rather than
freezes). To keep Blender completely free, run the server in a background
process instead:

```bash
cd /path/to/orbitals
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \
    --python blender/vrlink_render_worker.py -- --port 47790
```

The Mac cannot tell the difference: same port, same protocol, same scene. From
inside Blender the same thing is `vrlink_addon.start_worker(port=47790)`, and
`stop_server()` stops whichever one is running. Verify whichever you started with
`vrlink-bridge-check` (B4c).

### B4c. Prove the bridge renders what it was asked for

```bash
vrlink-bridge-check                      # 127.0.0.1:47790
vrlink-bridge-check --port 49000 --json
```

A TCP round trip only proves that Blender *answered*. This tool asks the other
question: it uploads the demo scene, renders six head poses (the last one repeats
the first) with the same stereo rig and client the app uses, and fails when:

For the frame loop's other half — a second scene replacing the first, object
moves actually moving, and animation not freezing — run
`tools/audit_scene_updates.py 47790` (see `docs/TESTING.md`); it drives the live
session and prints a PASS/FAIL line per measurement.

| message | meaning |
| --- | --- |
| `stale frame` | two different camera poses returned identical pixels |
| `no usable disparity` | the two eyes agree on ~all pixels: the rig lost its IPD, or both eyes rendered from one pose |
| `flat image` | the view is empty sky — the classic symptom of a camera that missed the Y-up → Z-up basis change |
| `not reproducible` | the repeated pose did not reproduce the first one byte for byte |

Exit status is 0 when every check passes, 1 when a frame is wrong, and 2 when
the bridge is unreachable or rejected the scene upload. Expected output:

```
pose      left sum     right sum  |L-R|  changed    std   ms/eye
   0   131,055,004   131,137,266   2.83    4.85%   34.5      166
   1   131,849,947   132,055,423   2.79    4.93%   34.8      108
   2   128,430,935   128,817,081   3.48    6.10%   33.9      115
   3   130,214,823   130,339,821   1.29    2.21%   34.7      111
   4   118,293,891   118,003,442   0.37    0.64%   30.1      101
   5   131,055,004   131,137,266   2.83    4.85%   34.5      122

PASS: 6 poses rendered fresh, with stereo disparity on >= 0.2% of pixels, and
the repeated pose reproduced byte-for-byte
```

The thresholds are exact rather than fuzzy because rendering the *same* pose
twice is bit-identical (measured: 0.0/255 mean absolute difference), so identical
pixels returned for two different poses can only mean a reused frame.

### B5. What the add-on actually does

Three operations over TCP, driven entirely by the Mac:

* `op="scene"` — **replaces Blender's scene** with the Mac's scene graph.
  ⚠️ It deletes every object/material/world in the file: **save any Blender work
  before connecting.** You do not build the scene by hand; the Mac sends it.
  The **first render after an upload does not come out as requested** — measured,
  it lands part-way between the new pose and the previous one (~12/255 mean
  absolute difference from the correct frame, while a repeat render of the same
  pose is bit-identical). Writing the camera before the depsgraph flush and
  tagging the camera datablock changed nothing, so the add-on does not guess at
  the mechanism: it spends one render and discards it, and every frame after that
  is exactly what was asked for.
* `op="transforms"` — moves, rotates, resizes and hides **objects that already
  exist**, by name. This is what makes animation (the spinner, the bobbing
  sphere) and grabbing an object visible in Blender. It sends nothing while the
  scene is still, and it never rebuilds: a full upload would cost ~30 ms *plus*
  a discarded render, which is more than the frame it was meant to draw.
  Verified against the live GUI bridge: advancing the demo scene by 1 s changes
  the pixels (mean |diff| 0.2/255) and moving the orange cube 0.5 m changes them
  by 2.7/255. An add-on that predates this op answers `unknown op` once; the Mac
  then stops asking and the scene simply stays static.
* `op="render"` — renders one eye using a view matrix and projection matrix
  supplied by the Mac, so Blender's camera exactly matches the Mac's stereo rig
  (IPD included). RGBA comes back over the wire, optionally zlib-compressed.
  The Mac sends the sizes of each object it built (`extents`) with the scene: the
  add-on otherwise only knew "box", and built a 1 m cube for every box, so a
  0.28 m cube rendered four times too large. Without `extents` (an older Mac)
  the add-on keeps its old unit primitives.

Engine selection probes for `BLENDER_EEVEE_NEXT` → `BLENDER_EEVEE` →
`BLENDER_WORKBENCH`, so a Blender version rename will not crash it. Cycles is
never used on the interactive path.

Frame cost in the demo scene (measured through the bridge with
`tools/audit_frames.py`, Blender 5.1, one eye, 640x720 unless stated):

| stage | time |
| --- | --- |
| scene upload (9 drawn nodes) | ~25 ms |
| one eye, 2 samples, no shadows, BMP readback | **p50 27-44 ms** |
| one eye, 2 samples, no shadows, PNG readback | +~20 ms (the PNG encoder alone) |
| one eye, 8 samples, shadows, PNG (the original settings) | p50 106 ms |
| one eye, 400x400, Workbench | ~12 ms |
| the first eye after a scene upload | + one discarded render |
| pixels → numpy → wire (zlib off) | ~1-5 ms |

Three knobs move this cost, and all three are settable: per-request
`samples`/`shadows` on the bridge op, and `blender_compress` on the Mac side.
`use_shadows = False` roughly halves the frame (96 → 27 ms at 2 samples), each
Eevee sample adds ~7.8 ms per eye, and PNG readback costs ~20 ms more than BMP
for identical pixels. What is left is ~30 ms of fixed Blender overhead per
render, which is why resolution alone cannot fix a slow frame: 448x448 sustains
29.5 FPS and 480x480 26.5 FPS. The quality profile lands at 83.7-104.6 ms per
full stereo frame (~10-12 FPS); `config/mac.blender-30fps.json` lands at 29.9 ms
p50 (**33.4 FPS**).

The spread is the machine, not the pose: the same scene and the same client
measured faster when the laptop was cool and roughly 40% slower later in the
same session, with every render still correct. Measure sequentially, one profile
at a time — overlapping runs inflate each other.

The Mac pipeline drops stale frames rather than queueing them, so a slow
renderer degrades smoothness, never correctness.

When the bridge is slower than the drop threshold the Mac logs
`Blender bridge unavailable ... using software` only when the connection actually
fails; a slow-but-connected bridge just shows up as dropped frames. Run
`vrlink-bridge-check` before blaming the pipeline.

### B6. If you do not start Blender

Nothing breaks. The Mac logs, **per frame**:

```
WARNING vrlink.renderer.blender: Blender bridge unavailable ([Errno 61] Connection refused); using software
```

…and renders with the CPU rasteriser. That is a supported fallback, not an error.

---

## Part C — the phone

### C1. Prerequisites

```bash
# Java 17 is required by AGP 8.5.2
/usr/libexec/java_home -v 17

# the phone must be visible, with USB debugging enabled and the prompt accepted
~/Library/Android/sdk/platform-tools/adb devices
```

If `adb` is not on your `PATH`, use the full path shown above (or
`export PATH="$HOME/Library/Android/sdk/platform-tools:$PATH"`).

### C2. Build the APK

```bash
cd /path/to/orbitals/android
JAVA_HOME=$(/usr/libexec/java_home -v 17) ./gradlew assembleDebug
```

Output: `android/app/build/outputs/apk/debug/app-debug.apk` (~1.7 MB).

Use the **pinned wrapper** (`./gradlew`, Gradle 8.7), not a system `gradle`.

If you hit `Cannot access output property 'blameLogOutputFolder'` or similar
stale-build errors:

```bash
cd /path/to/orbitals/android
rm -rf app/build build .gradle      # preferred
# ./gradlew clean                   # also works, but may exit 1 on a daemon race
```

### C3. Install it — two equivalent ways

```bash
# a) plain adb (works from any directory)
adb install -r /path/to/orbitals/android/app/build/outputs/apk/debug/app-debug.apk

# b) let Gradle build + install in one step
cd /path/to/orbitals/android
JAVA_HOME=$(/usr/libexec/java_home -v 17) ./gradlew installDebug
```

Other Gradle tasks that exist: `uninstallDebug`, `uninstallAll`.

### C4. Prove the APK is valid (no phone needed)

```bash
~/Library/Android/sdk/build-tools/34.0.0/aapt2 dump badging \
    /path/to/orbitals/android/app/build/outputs/apk/debug/app-debug.apk
```

Expect: `package: name='com.vrlink.phone'`, `sdkVersion:'26'`,
`targetSdkVersion:'34'`, permissions `INTERNET`, `ACCESS_NETWORK_STATE`,
`CAMERA`, `WAKE_LOCK`; required features `android.hardware.sensor.gyroscope` and
`android.hardware.sensor.accelerometer`; launcher
`com.vrlink.phone.MainActivity`.

### C5. Watch the phone's log — the main debugging tool

The app logs under six tags, so the shorter filter only shows you one of them:

| Tag | Source |
| --- | --- |
| `VrLink` | `LinkClient` — pairing, connection, frames |
| `VrLink.Main` | `MainActivity` — UI, connect/disconnect |
| `VrLink.Sensors` | `SensorStreamer` — IMU |
| `VrLink.Camera` | `CameraStreamer` — camera capture |
| `VrLink.Display` | `StereoRenderer` — GL surface |
| `VrLink.ARCore` | **Removed** — ARCore dependency eliminated |

```bash
# everything from this app (recommended)
adb logcat -s VrLink VrLink.Main VrLink.Sensors VrLink.Camera VrLink.Display VrLink.ARCore

# just the connection/pairing traffic
adb logcat -s VrLink

# clear the buffer first, then watch
adb logcat -c && adb logcat -s VrLink VrLink.Main VrLink.Sensors
```

### C6. Uninstall

```bash
adb uninstall com.vrlink.phone
```

### C7. Using the app

1. Put the phone in the headset, **landscape**.
2. Open the **VRLink** app.
3. Field 1 — *Mac address (host or host:port)*: type the Mac's IP and port, e.g.
   `192.168.1.42:47777`. It is prefilled with the placeholder
   `192.168.1.10:47777` — **replace it**.
4. Field 2 — *Pairing code from the Mac*: the 6 digits printed in Part A5.
5. Tap **Connect & enter VR**.
6. Grant the **camera** permission when asked (hand gestures only).
7. Tap the screen any time to bring the setup panel back: **Calibrate**,
   **Recenter**, **Disconnect**.

---

## Part D — the full session, in order

```bash
# ── terminal 1: Blender (optional) ──────────────────────────────────────────
open -a Blender
#   N panel > "VR Link" > Start server          → 127.0.0.1:47790

# ── terminal 2: the Mac ─────────────────────────────────────────────────────
cd /path/to/orbitals
ipconfig getifaddr en0                            # e.g. 192.168.1.42
.venv/bin/vrlink-server --config config/mac.blender-30fps.json   # or mac.blender.json for quality
#   → PAIRING CODE: 481920

# ── terminal 3: the phone ───────────────────────────────────────────────────
cd /path/to/orbitals/android
JAVA_HOME=$(/usr/libexec/java_home -v 17) ./gradlew installDebug
adb logcat -s VrLink VrLink.Main VrLink.Sensors   # watch it connect

# then on the phone: VRLink → 192.168.1.42:47777 + 481920 → Connect & enter VR
```

**The 6DoF check:** move your head **sideways and lean forward**. The world must
slide with you on all three axes. If it only rotates, tracking fell back to
3DoF — see `docs/TROUBLESHOOTING.md`.

### A pre-flight checklist, cheapest first

| # | Command | Where | Expected |
| --- | --- | --- | --- |
| 1 | `.venv/bin/python -m pytest` | `${ROOT}` | `407 passed` |
| 2 | `.venv/bin/vrlink-sim --frames 30 --render-size 320` | `${ROOT}` | `30/30 received`, `missed 0`, latency p50 ~38 ms |
| 3 | `.venv/bin/vrlink-sim --real-socket --frames 10 --render-size 320` | `${ROOT}` | `phone missed: 0` |
| 4 | `.venv/bin/vrlink-bench --renderer software --eye-size 320` | `${ROOT}` | `ok True` |
| 5 | `.venv/bin/vrlink-server --simulate --frames 30` | `${ROOT}` | 30 frames, exit 0 |
| 6 | `nc -z 127.0.0.1 47790`, then `.venv/bin/vrlink-bridge-check` | any | `bridge up`, then `PASS: 6 poses rendered fresh ...` (only if using Blender) |
| 7 | `adb devices` | any | your M06 listed as `device` |
| 8 | `aapt2 dump badging .../app-debug.apk` | any | `package: name='com.vrlink.phone'` |

---

## Part E — exit codes and where output lands

| Command | Success | Artifacts it writes |
| --- | --- | --- |
| `pytest` | exit 0, `407 passed` | none |
| `vrlink-sim --out F` | exit 0 | report JSON at `F` |
| `vrlink-bench --json` | exit 0 | JSON to stdout |
| `vrlink-calib --out F` | exit 0 | calibration JSON at `F` |
| `vrlink-server --report F --save-frame P` | exit 0 when `--frames`/`--seconds` ends it | session JSON at `F`, image at `P` — PNG with `pillow`, otherwise `P` with the extension swapped to `.ppm` |
| `./gradlew assembleDebug` | exit 0, `BUILD SUCCESSFUL` | `android/app/build/outputs/apk/debug/app-debug.apk` |
| `aapt2 dump badging` | exit 0 | text listing to stdout |

A running `vrlink-server` with no `--frames`/`--seconds` never exits on its own —
that is the session. Stop it with `Ctrl-C`.
