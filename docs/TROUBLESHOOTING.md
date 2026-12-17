# Troubleshooting

Start with JSON logs and the built-in tools:

```bash
vrlink-server --log-level DEBUG --json-logs | tee session.log
vrlink-sim --frames 25 --render-size 320        # is the Mac side healthy?
vrlink-sim --real-socket --frames 10            # is real UDP healthy?
```

---

## The phone shows a black screen

Work down this list in order; it is ordered by how often each happens.

**1. Frames are too big for one datagram (historically the #1 cause).**
A raw 1280x720 composite is 2.77 MB. If you are running an older build, or a
renderer that bypasses `send_frame`, the send fails with `EMSGSIZE` and nothing
arrives. Symptom: the Mac reports frames rendered, the phone reports 0 received.
The current code fragments; confirm with:

```bash
vrlink-sim --real-socket --render-size 320   # must report 10/10, not 0/10
```

If your Mac log shows `send error: Message too long`, you are on the old path.

**2. Raw RGB at full resolution cannot fit the Wi-Fi link.**
2.77 MB/frame at 30 FPS is ~665 Mbps. Fragmenting fixes *correctness*, not
*bandwidth*. Symptom: frames arrive but late, so the phone reports increasing
loss or huge latency. Fix: use a smaller `render.eye_width`/`eye_height`, or enable
H.264 (needs Blender or `av`).

**3. The right IP or port.**
`ipconfig getifaddr en0`, then `host:47777`. Ports must differ between Mac and
phone; `AppConfig.validate()` enforces that.

**4. Pairing never completes.**
The phone status should say `paired`. If it says `Pairing failed`, the code is
wrong — codes are single-use per session, so re-read the Mac's printed code.

**5. Firewall.**
macOS may prompt on first bind. Allow incoming UDP for `python`, or the phone's
packets are dropped silently.

---

## It rotates but never translates (3DoF instead of 6DoF)

This is the failure that matters most, and it is almost always the **pose** path.

* The phone status line must name a 6DoF source: `6DoF: ARCore on the phone` or
  `6DoF: Mac-side VIO`.
* If it says `ARCore unsupported` / `not installed`, the Mac must be running VIO,
  which needs the **camera stream**. Check the phone granted the camera
  permission, and that the Mac has `av` installed (`pip install av`) — without a
  decoder the Mac logs `H.264 decode unavailable` and VIO gets no images.
* Test the tracker in isolation: `vrlink-server --simulate` produces a synthetic
  6DoF orbit. If that translates, the tracking code is fine and the problem is
  the phone's data reaching it.
* Confirm pose packets arrive: `--log-level DEBUG` and look for pose updates. If
  IMU arrives but no poses, ARCore is not producing them.

**Never** accept a 3DoF downgrade as a workaround. The system deliberately has no
orientation-only mode on the normal path.

---

## Hand tracking does nothing / gestures never fire

* Is `gesture.source` set to `mediapipe`? `mock` is the scripted no-camera hand;
  if you see grabs in `--simulate` but not on hardware, the source is the issue.
* Install MediaPipe: `.venv/bin/python -m pip install mediapipe`. Without it the
  tracker falls back to mock and logs it.
* The Mac needs decoded camera frames. Install `av`.
* Check camera permission on the phone (`adb logcat -s VrLink.Camera VrLink.Main`
  for `camera permission not granted`).
* **If pinch detection feels unreliable**, the thresholds are palm-width
  normalised. A hand at the edge of frame, or partially occluded, distorts the
  palm-width estimate. Tune `gesture.pinch_on_threshold` /
  `pinch_off_threshold` (defaults 0.35 / 0.55 — the gap is the hysteresis, keep it
  wide).

---

## `ARCore session failed to start`

Expected on an uncertified device — and possibly on the M06, whose ARCore status
is unresolved (see [HARDWARE.md](HARDWARE.md)). The app falls back to Mac-side VIO
automatically; nothing is broken.

If you want ARCore and it is merely *not installed*, the app calls
`requestInstall`, which shows a Play Store prompt. Complete it and reconnect.

Check what the device actually reports:

```bash
adb logcat -s VrLink.ARCore
```

---

## Camera never starts

* Permission denied: the app logs it and continues without camera. Re-grant in
  Android settings.
* No H.264 encoder: the app logs `no H.264 encoder`. The Dimensity 6300 has one,
  so this indicates a configuration problem rather than hardware.
* `adb logcat -s VrLink.Camera` shows the encoder/session state.

---

## The Blender view is frozen, or the first frame is a pose I never sent

Both are bridge problems, not pipeline problems: the Mac side can be perfectly
healthy while Blender returns an image that does not match the pose. Ask the
bridge directly instead of guessing from the video:

```bash
cd /path/to/orbitals
.venv/bin/vrlink-bridge-check                # port 47790 by default
.venv/bin/vrlink-bridge-check --port 49000 --json
```

It uploads the demo scene and renders six poses (the last repeats the first), so
the failure is named rather than described:

* **exit 2** — nothing is listening, the bridge is listening but not dispatching
  (`is not dispatching`), or the scene upload was rejected. Check
  `lsof -nP -iTCP:47790 -sTCP:LISTEN` and `tail -f ~/Library/Logs/vrlink/addon.log`. The log
  names the rejected request; a scene the add-on cannot build answers with a
  JSON `error` instead of an image.

  `is not dispatching` is the one to know: Blender accepts the connection, the
  log shows the request being queued (the last line is something like
  `job 141: op=ping queued`), and then nothing — no answer, no error, no CPU.
  The port is open, so `nc -z` and the panel both look healthy, but the
  main-thread render timer is gone (Blender deletes non-persistent
  `bpy.app.timers` callbacks when a `.blend` is loaded). Press **Stop server**
  then **Start server** in the VR Link panel; if the panel still reports
  `timer lost`, reload the add-on (F3 → *Reload Scripts*) so the persistent-timer
  fix is actually running. Nothing needs to be restarted.
* **`stale frame`** — two different poses came back byte-identical. Rendering the
  same pose twice *is* bit-identical, so this can only be a reused frame. Look for
  a client that sends the same `view` matrix twice, or a second process serving
  the port (the GUI add-on and a background worker cannot both own it).
* **`no usable disparity`** — the eyes agree on essentially every pixel. Either
  `display.ipd_mm` is 0, or both eyes were rendered from one pose. The demo
  scene's real disparity is 0.6%-6.5% of pixels; the check requires 0.2%.
* **`flat image`** — the view is empty sky. This was a real bug: node positions
  got the Y-up → Z-up basis change but the camera matrix did not, so the camera
  sat at the wrong height looking at space. See `docs/COORDINATES.md`.
* **`not reproducible`** — the repeated pose did not return the first pose's
  pixels. Something non-deterministic is in the render (animated noise, a moving
  object) and every other check on that run is suspect.

**The first frame after a scene upload is wrong by design.** It lands between the
requested pose and the previous one, so the add-on renders once and throws that
result away. If the *first* frame is correct but every later frame is frozen, that
is `stale frame` above, not this.

**A bridge that answers once and then never again** is the lost-timer case above,
not a render problem: the timer is removed (a `.blend` load, before the fix) while
the already-open connection keeps working until it is closed. `vrlink-bridge-check`
says so in ~5 s, which is why it pings before it renders.

And distinguish it from the Mac deliberately **dropping** frames whose pose is
older than `render.drop_stale_ms` (90 ms). Dropped frames never reach the phone,
so the view stutters; it never shows the wrong pose.

---

## Everything is slow / the frame rate is bad

Measure before guessing:

```bash
vrlink-bench --all
vrlink-bench --renderer software --eye-size 320 --lens
```

* **The CPU renderer misses 30 FPS at 640x720 (~43 ms).** That is known and
  documented; it is not a bug you can configure away. Use Blender/Eevee, or lower
  the resolution.
* **The lens warp is the other large cost** (~27 ms at 640x720 after
  optimisation). If you see a much larger number, you are on an older build.
  `--lens` off is the diagnostic: `null` with and without it isolates the warp.
* Reduce `render.eye_width` / `eye_height`. 320x320 is roughly the CPU renderer's
  practical ceiling.
* Make sure the renderer actually fell back the way you expect: the Mac logs
  `Blender bridge unavailable; using software` **per frame** when it degrades.

---

## Latency is high

`vrlink-sim --real-socket` reports p50/p95 end-to-end. Break it down:

* `mac pipeline p50` — render cost. Lower it as above.
* `network rtt_ms` — round trip. Wi-Fi contention or a distant access point.
* `loss_ratio` — if non-zero, poses are being lost and the predictor is doing
  extra work. Move closer to the AP, or use 5 GHz.

A frame is deliberately **dropped** when its pose is older than
`render.drop_stale_ms` (90 ms). A high `drops` count is the system protecting you
from showing a stale view, not a rendering failure.

---

## `ModuleNotFoundError: No module named 'vrlink'`

You are invoking `python -m vrlink...` without the package on the path. Either
install it (`.venv/bin/python -m pip install -e .`) or use the console scripts.
`pytest` works regardless because `pyproject.toml` sets `pythonpath = ["src"]`.

---

## Android build failures

| Message | Fix |
| --- | --- |
| `SDK location not found` | set `sdk.dir` in `android/local.properties`, or `ANDROID_HOME` |
| `Unsupported class file major version` | use JDK 17 (`JAVA_HOME=$(/usr/libexec/java_home -v 17)`) |
| `Could not resolve com.android.tools.build:gradle` | first build needs network |
| `Cannot access output property 'blameLogOutputFolder'` | stale build dir: `rm -rf app/build build .gradle`, rebuild |
| `Unable to delete directory .../app/build` on `clean` | the Gradle daemon was still writing; it is benign. Use `rm -rf app/build build .gradle` instead of `clean` |
| `The string "--" is not permitted within comments` | an XML comment contains `--`; rephrase it |

---

## "It works in `--simulate` but not on the phone"

That is the expected shape of every remaining problem, because simulation bypasses
exactly the parts that need hardware: real Wi-Fi, the camera, the codec, ARCore,
and the optics. Compare the two:

```bash
vrlink-server --simulate --seconds 5 --report sim.json
vrlink-server --report real.json          # with the phone connected
```

Diff `mac.tracking`, `mac.network`, and `phone.frames_received`. The first field
that differs is where to look.
