# Testing

## Run it

```bash
.venv/bin/python -m pytest          # 407 tests, ~18 s
.venv/bin/python -m pytest -q -k protocol
.venv/bin/vrlink-sim                # whole pipeline end to end
.venv/bin/vrlink-sim --real-socket  # same, over real UDP sockets
.venv/bin/vrlink-bench --all        # every renderer at every resolution
.venv/bin/vrlink-calib              # calibration path
vrlink-bridge-check                 # does the running Blender render fresh frames?
.venv/bin/python tools/audit_frames.py 47790 60 --config config/mac.blender-30fps.json
                                    # complete stereo frames -> sustained FPS
.venv/bin/vrlink-sim --real-socket --encrypt --codec h264 --frames 24 --render-size 640
                                    # H.264 over real UDP: bytes, loss, encode cost
```

`tools/audit_frames.py` is the only tool that measures what the user experiences:
scene update, both eyes, lens warp, composite, serialise, fragment and send to a
local sink, all inside the timed region, with its own verification (payload
hashing, stereo disparity) timed outside it. It prints the per-stage breakdown,
p50/p95, sustained FPS, distinct-frame count and a verdict against the budget.
Without `--config` it accepts explicit flags (`--engine`, `--eye-size`,
`--samples`, `--no-shadows`, `--no-compress`), which is how the individual knobs
were priced.

## What is covered — 407 tests

Verified with `.venv/bin/python -m pytest --collect-only | grep '^tests/' | sed 's/::.*//' | sort | uniq -c`:

| File | Tests | Covers |
| --- | --- | --- |
| `test_math.py` | 24 | quaternion/Euler round-trips, matrix helpers, YPR |
| `test_tracking.py` | 36 | AHRS convergence, gyro bias, dead reckoning, Harris/NCC, essential matrix, cheirality, RANSAC, prediction, calibration, every backend |
| `test_protocol.py` | 29 | 32-byte header, round-trips, malformed input, every payload, **fragmentation and reassembly including out-of-order and same-size-frame boundaries** |
| `test_networking.py` | 43 | transports, pairing, key derivation, encryption round-trip, tampering, replay, session lifecycle, loss accounting, **the full handshake including a phone that learns encryption from the wire**, the **sealed-datagram size invariant**, and that a **frame that cannot fit in one datagram is fragmented below the platform limit** (9216 B on macOS) instead of being refused with `EMSGSIZE` |
| `test_gestures.py` | 26 | landmark model, pinch hysteresis, all gesture events, trackers |
| `test_spatial.py` | 37 | scene graph, transforms, raycast, grab/move/rotate/scale, physics |
| `test_vr.py` | 24 | stereo geometry, projections, lens maps, distortion limits |
| `test_pipeline.py` | 24 | frame loop, stale-frame dropping, statistics, and the **parallel lens warp** (two eyes on two threads: output byte-identical to sequential, no thread started for an identity lens) |
| `test_video.py` | 20 | the **H.264 display stream**: Annex-B output with SPS/PPS inside every IDR, first frame is a keyframe and forced keyframes work mid-stream, a single keyframe decodes with no encoder state (MAE < 20/255), steady-state payloads are <1/10 of raw, odd sizes and wrong shapes are refused, missing PyAV degrades to raw instead of raising, and the app's header names the codec it actually sent |
| `test_end_to_end.py` | 28 | the **integrated** system: Mac + simulated phone over the real protocol, including **real UDP sockets** and the **sealed channel** |
| `test_blender_addon.py` | 53 | the Blender add-on against **stubbed `bpy`**: the N-panel operator must pass host and port separately, engine selection prefers Eevee, register/unregister lifecycle, the background worker's argument parsing and blocking loop, that **exactly one render is discarded** after a scene upload and none without one, that **objects are built at the Mac's size** (`_node_extents`), that the per-frame `transforms` op moves/rotates/resizes/hides existing objects **without** a rebuild or a discarded render, that the log path is stable, that the render tick is registered **persistent** (a `.blend` load deletes non-persistent timers), that **Start server repairs** a live server whose timer was dropped, that a request to a bridge with no ticking timer is answered with the repair **in milliseconds** instead of the long job timeout, that a job in flight is *not* mistaken for a dead timer, and that the default port agrees with `BlenderRenderer` and `config/mac.blender.json` |
| `test_blender_bridge.py` | 27 | what the Mac puts on the wire and when: node **extents** for boxes/spheres/planes, scene-upload caching by **scene identity + revision** (two scenes at revision 1 must both upload), the **transform sync** that makes animation and grabbing visible (nothing sent when still, one message when something moves, a move immediately after an upload still goes out, each animation step produces a *different* payload, and no retry against an older add-on), and the **bounded scene upload**: a real socket that reads the request and never replies must return `False` in under a second with the repair in `status.last_error`, drop the dead connection, restore the render timeout, and not cache the failed upload as sent |
| `test_bridge_check.py` | 30 | `vrlink-bridge-check` against a **fake bridge**: stale frames (identical pixels for different poses), missing stereo disparity, empty views, non-reproducible repeats, and the refusal to fall back to the software renderer. Plus the **pre-flight ping** over a real socket — a listener that accepts and never answers is reported in ~0.3 s, and the CLI exits 2 with `is not dispatching` before a renderer is even built — and that logic, not Blender |
| **total** | **407** | |

The end-to-end tests are the ones that matter most: they drive the same
`MacApplication` and `PhoneSimulator` classes the hardware path uses. A pass there
is not unit-test theatre.

## Integration results

Over the real protocol, 25 frames, 320px, with pairing and authentication
(`vrlink-sim --frames 25 --render-size 320`). **These are single-run medians on
this machine and move by a few ms between runs** — treat them as a shape, not a
specification:

```
frames rendered      : 25
phone frames received: 25 (missed 0)
e2e latency          : p50 38.4 ms, p95 39.2 ms, mean 38.7 ms
bandwidth            : 15.36 MB received          <- deterministic
mac pipeline         : p50 37.9 ms, mean 38.1 ms
tracking             : arcore (TRACKING)
gesture events       : {'open_palm': 25}
```

Bandwidth is deterministic (it is payload size), so that figure is exact. Latency
is not.

Over **real UDP sockets on localhost**, at 320px — a 600 KB composite, ten
datagrams per frame, which is the case that used to deliver nothing:

```
phone frames received: 8 (missed 0)      <- 6-10 depending on timing
```

Real sockets make the harness racy, which is why the exact-count assertions live on
the deterministic loopback transport and the real-socket test asserts the property
that must hold: fragmented frames arrive complete or not at all.

Gesture → interaction, end to end: grabs 1, releases 1, moves 391, rotations 132,
with the cube reaching `[-0.003, 1.001, -1.0]` and roll reaching 0.89 rad before
release.

## Performance — measured, not claimed

`vrlink-bench --all`, per-frame pipeline cost at a 33.3 ms (30 FPS) budget.
Installed-today numbers on an Apple-silicon Mac:

| renderer | eye | lens | p50 ms | fps | p95 vs 33.3 ms budget |
| --- | --- | --- | --- | --- | --- |
| null | 640x720 | no | 0.25 | 3937 | passes (this is just overhead) |
| null | 640x720 | **yes** | **26.6** | 36.8 | **passes** |
| null | 320x320 | yes | 5.7 | 172 | passes |
| software | 320x320 | no | 32.5 | 30.7 | **borderline** (p95 33.0) |
| software | 320x320 | yes | 38.1 | 26.2 | fails |
| software | 640x640 | no | 41.8 | 24.0 | fails |
| software | **640x720** | no | **42.9** | 23.3 | **fails** |
| software | 640x720 | yes | 68.7 | 14.5 | fails |

Run-to-run variance is a few percent, and the `software 320x320` row genuinely
straddles the budget: it has been observed both passing (p95 33.0 ms) and failing
(p95 33.5 ms) against a 33.3 ms budget. It is labelled borderline because that is
what it is, not because the number is unknown.

Two conclusions, stated plainly:

1. **The CPU rasteriser does not reach 30 FPS at 640x720.** ~43 ms against a
   33.3 ms budget, and it is the rasteriser, not the pipeline around it. It is a
   correctness and testing renderer; Blender/Eevee is the full-resolution path.
2. **The lens warp now fits the budget on its own** (26.6 ms) after the flat-`take`
   optimisation, which took it from ~42.7 ms. Before that change the warp alone
   could not meet the target at full resolution. The `null` row isolates it: with
   the renderer doing nothing at all, 640x720 still cost 42.7 ms.

The `blender-loopback` rows in the benchmark are the CPU rasteriser wearing
Blender's name: with no Blender listening, `make_renderer("blender")` degrades to
software and says so in the log. They are not Eevee timings.

## H.264 display stream

The encoder is `src/vrlink/networking/video.py` (libx264 through PyAV, the
`video` extra). It is optional on purpose: without PyAV, `make_encoder` logs and
returns `None`, and the app keeps sending raw RGB.

Verified without a phone, by decoding the encoder's own output back to RGB in a
fresh decoder (the state the phone would be in when it joins mid-stream), and by
running the whole session over **real UDP with the sealed channel**:

| what | measured |
| --- | --- |
| wire format | Annex-B, start code `00 00 00 01`, SPS (type 7) + PPS (type 8) in every IDR |
| first frame / forced keyframe | IDR; later frames are non-IDR until `gop` or a forced request |
| round trip, one keyframe | decodes with no encoder state, MAE < 20/255 against the source |
| payload, 1280x640 composite | **0.33 MB for 24 frames** (~14 KB/frame) vs 24.6 MB raw |
| delivery | 24/24 frames received, 0 missed, encryption on |
| encode cost | 1.6 ms/frame at 1280x640 in that run; 8-14 ms at 1280x720 measured separately |

What that does **not** prove: that the Galaxy M06's `MediaCodec` decoder accepts
the stream. `StereoRenderer.kt` configures an AVC decoder with no `csd-0`/`csd-1`
and expects in-band parameter sets, which is exactly what the encoder emits — but
that code has never run on the device.

## Blender verification

Blender 5.1 is installed on this machine, so the bridge is exercised against the
real thing. The automated runs use `--background` on a **separate port** (47811),
never the live 47790, so nothing here can disturb a session you have open. The
GUI's own in-process timer path is verified separately, over TCP against the
running server — see *The GUI's in-process path* below.

```bash
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \
    --python blender/vrlink_render_worker.py -- --port 47811
vrlink-bridge-check --port 47811          # different port: never the live one
```

What that proves, with the numbers it measured:

* the scene upload is accepted and renders real content (std 30-44 of 255, not
  flat sky);
* stereo disparity is real: 0.6%-6.5% of pixels differ by more than 8 levels
  between the eyes, and a rig with no baseline scores 0.00%;
* renders are **reproducible**: the same pose twice is bit-identical (0.0/255),
  which is what makes "different pose, identical pixels" proof of a stale frame;
* renders are **fresh**: six distinct poses return six distinct checksums, and a
  20-frame moving-head soak produced 20 distinct stereo pairs, including across a
  mid-run scene re-upload;
* **the first render after a scene upload does not match the request.** It lands
  between the new pose and the previous one (~12/255 mean absolute difference from
  the correct frame). Moving the camera writes ahead of the depsgraph flush and
  tagging the camera datablock changed nothing, so the add-on spends one render
  and discards it rather than guessing at the mechanism;
* per-eye cost at 640x720 measured 51-143 ms across runs on this laptop **on the
  original PNG + 8 samples + shadows path**; BMP readback and the per-request
  `samples`/`shadows` knobs brought the same eye down to 27-44 ms (see the frame
  rate table below). That older spread is machine state, not pose: the same
  scene measured 65 ms per eye when cool and 105-143 ms later in the same
  session.

**The GUI's in-process path, driven over its socket.** The timer path only
exists in a GUI session, so it cannot be reached from `--background`. It was
therefore driven the way the Mac drives it: `open -a Blender` (add-on loaded by
the startup script on port 47790), then the real client over TCP. Measured
2026-10-23 on Blender 5.1:

* `vrlink-bridge-check` — **PASS**, 6 fresh poses, 3.9-6.5% inter-eye disparity,
  the repeated pose byte-identical (p50 120 ms/eye at 640x720 then, with the
  original PNG/8-sample/shadow settings);
* `tools/audit_geometry.py` — 13 checks against the pinhole model: a 0.28 m cube
  at 5 m measured 22 px against a predicted 21, a 4 m plane 481 px against 480,
  yaw/pitch/roll/translation all within ~5 px, stereo parallax 5.00 px against
  4.54 predicted, an object behind the camera invisible;
* `tools/audit_protocol.py` — 19 abuse cases (bad magic, 4 GB header length,
  invalid JSON, truncated request, zero/negative sizes, mid-render disconnect,
  three pipelined renders, two concurrent clients, unknown geometry kind): all
  rejected or served correctly, and a fresh ping succeeded after every one;
* `tools/audit_perf.py` and a 300-eye soak: p50 127 ms per eye, zero errors, RSS
  393 → 398 MB over the soak (see the memory note below).

**A `.blend` load used to kill the bridge, and now cannot.** The render tick was
registered with `bpy.app.timers.register(...)` and the default `persistent=False`,
and Blender *deletes* non-persistent timers when a file is loaded (the flag is
documented as "Don't remove timer when a new file is loaded"). Measured on the
live 5.1 GUI session: the add-on log stopped at `job 141: op=ping queued`, the
port kept accepting connections, the panel still said *Listening*, every request
queued unanswered, and `sample` of the process shows the main thread idle in the
`WM_main` event loop, nowhere near the render code — so this was a lost timer,
not a wedged render. Proven on the same Blender build, in a separate headless
process: register one plain and one persistent callback, `wm.open_mainfile`,
and `plain=False, persistent=True`. The add-on now registers persistent, repairs
a missing timer when *Start server* is pressed, and answers a request queued to a
dead timer with that instruction after 5 s instead of the 180 s job timeout.
`vrlink-bridge-check` pings first, so the same session now reports
`is not dispatching` in 5 s instead of hanging in the scene upload.

**Scene updates on the live session.** `tools/audit_scene_updates.py` answers
the questions the frame loop depends on, in pixels, on the running GUI bridge:

* **a second `Scene` replaces the first.** Both are given revision 7 on purpose,
  because the client caches uploads by identity *and* revision — the first scene
  stayed on screen when only the number was compared. Measured after the fix:
  cube at −0.9 m → centroid 209.8 px (predicted 212), then a *different* scene
  with the same revision → 429.2 px (predicted 428), **0** lit pixels left on the
  first scene's side.
* **object transforms move the object, with no rebuild.** Setting a node's
  position and sending the per-frame `transforms` op moved the centroid
  320 → 246 → 393 px against predictions 320 / 248 / 392; each step changed the
  frame by 1.08–1.14/255 and every step was acknowledged (`sync_transforms()`
  True 3/3). The add-on's `op=scene` count did not move.
* **animation is not frozen.** Two renders at the same scene clock are
  **bit-identical** (0.000/255), each 0.5 s step changed the frame
  (0.26–0.36/255), and returning the clock to 0 restored the frame **exactly**
  (0.000/255). An isolated animated node tracked its predicted screen position to
  **−0.5 px** at 0 / 0.5 / 1.0 / 1.5 s (320 → 338 → 354 → 364 px).

**Frame rate, measured end to end.** `tools/audit_frames.py` measures complete
stereo frames — scene update, both eyes, lens warp, composite, serialise, UDP
fragmentation and send to a local sink — and reports sustained FPS from the
summed per-frame work. Its own verification (hashing the payload, measuring
disparity) is timed outside that region, so it cannot flatter the numbers. This
is what the 30 FPS milestone rests on:

| configuration | p50 | p95 | sustained |
| --- | --- | --- | --- |
| as found: PNG readback, 8 samples, shadows, zlib bridge | 276.9 ms | 291.4 ms | 3.6 FPS |
| `config/mac.blender.json`: Eevee 2 samples, no shadows, BMP, no zlib | 104.6 ms (83.7 ms on a cooler run) | 119.2 ms | 9.9-11.9 FPS |
| `config/mac.blender-30fps.json`: Workbench, 400x400, no zlib | **29.9 ms** | **30.8 ms** | **33.4 FPS** |

Where the milliseconds went, measured inside Blender 5.1 on this machine (one
eye, 640x720, full render + readback path): 8 samples with shadows 106 ms;
8 without shadows 57 ms; 2 samples without shadows 37 ms; same settings with BMP
instead of PNG 37 ms (PNG's encoder alone was ~20 ms); Workbench 12 ms.
`use_shadows=False` alone halved the frame (54 -> 27 ms at 2 samples). A render
costs ~30 ms at **any** resolution (320x360 measured 34.9 ms, 1280x1440 111.9
ms), and each extra Eevee sample adds ~7.8 ms, so 640x720 cannot reach 33.3 ms
in this architecture: two renders alone exceed it. Resolutions between the two
profiles were measured too: 448x448 sustains 29.5 FPS, 480x480 26.5 FPS.

All five take the port as `argv[1]` and need a running bridge:

```bash
.venv/bin/python tools/audit_geometry.py 47790
.venv/bin/python tools/audit_protocol.py 47790
.venv/bin/python tools/audit_perf.py 47790 60        # 60 stereo frames
.venv/bin/python tools/audit_scene_updates.py 47790   # scenes, transforms, animation
.venv/bin/python tools/audit_frames.py 47790 30       # full frame rate, both eyes
```

What is still hand-only: **clicking the panel's buttons** and seeing the sidebar
itself. This machine grants neither accessibility nor screen-recording
permission to the shell, so `osascript` UI scripting and `screencapture` both
fail; the panel's existence is covered by the stubbed-`bpy` test that asserts
`register()` installs the class in the N-shelf.

## Bugs found by testing, and fixed

Each of these was a real defect, each has a regression test or a re-run as proof.

| # | Bug | How it showed up |
| --- | --- | --- |
| 1 | `Quaternion.from_euler` composed in the reverse order to `to_euler` | round-trip failed; fixed, now exact |
| 2 | AHRS assumed gravity along **-Z**, the phone reports **+Y** | horizon tilted with yaw; rewritten as an explicit complementary filter |
| 3 | `decode_hello` was off by one byte | device name came back as `"imulated-M06"` |
| 4 | `AUTH_RESULT` was truncated, dropping the status byte | pairing never confirmed |
| 5 | The phone sealed its `AUTH` before the Mac had keys | split into `authenticated` / `can_seal` |
| 6 | Frame timestamp rode in a float32 slot | measured latency was garbage (−42 s); moved to the int64 header field |
| 7 | Circular import `renderer.base` ↔ `vr.stereo` | import error; `TYPE_CHECKING` |
| 8 | `Node.add` did not detach from a previous parent | double render / corrupted transforms |
| 9 | Pinch thresholds normalised by the wrong distance | mock hand never triggered a grab |
| 10 | `Calibration.finalize` applied yaw twice | double rotation on recenter |
| 11 | `estimate_essential` lacked Hartley normalisation | failed on well-textured pairs |
| 12 | RANSAC settled on mediocre models | ~33 inliers vs ~152; non-minimal hypotheses + local optimisation |
| 13 | **A real UDP single-datagram send cannot carry a 600 KB frame** | `--real-socket` delivered **0 of 10 frames**; now fragmented, delivers 10 of 10 |
| 14 | Kotlin IMU batch buffer was 28 bytes/sample but writes 33 | would throw `BufferOverflowException` on the first batch — caught by hand-review, not by a test |
| 15 | Kotlin gesture header wrote 1 byte too many when the name was full length | payload misalignment |
| 16 | Kotlin phone could not learn the Mac's encryption state | encrypted links could never connect; the Mac now advertises it |
| 17 | Sealed fragments exceeded the UDP datagram limit | a 65,475-byte chunk becomes 65,547 once sealed; the chunker now reserves `SEAL_OVERHEAD` |
| 18 | The lens warp cost 42.7 ms for both eyes at 640×720 — the budget alone is 33.3 ms | missed 30 FPS with the renderer doing nothing; flat-`take` rewrite gives 27.1 ms, bit-identical |
| 19 | The Blender add-on's **Start server** button passed the port as the `host` argument | `bind((47790, 47790))` — the button could never start a server; found while writing the runbook, now pinned by `test_blender_addon.py` |
| 20 | Blender scene nodes got the Y-up → Z-up basis change but the **camera matrix did not** | the rig rendered empty sky with zero disparity; `vrlink-bridge-check` now pins both (real disparity 3.9%-6.5% of pixels) |
| 21 | The Mac never sent **object sizes**; the add-on built a unit cube/sphere/8 m plane from `kind` alone | a 0.28 m cube at 5 m rendered 82 px tall — exactly the same as a 1 m cube, four times its true size. `extents` now travels with each node; the same cube measures 22 px against 21 predicted |
| 22 | Scene uploads were cached by **revision number only**, and every `Scene` starts at revision 0 | a second scene at the same revision was never uploaded: a cube placed at x=+1 rendered dead centre (centroid 320 px, expected 392). Caching is now by scene identity **and** revision |
| 23 | Nothing sent **per-frame transforms**, so the add-on re-rendered a frozen scene | advancing the demo scene by 2 s (the spinner) produced a byte-identical frame (mean |diff| 0.000); animation and grabbed objects never moved in Blender. The `transforms` op now moves them (measured 0.2/255 for animation, 2.7/255 for a 0.5 m cube shift) |
| 24 | The add-on logged to `tempfile.gettempdir()`, which on macOS is a per-user `/var/folders/...` path, while every doc said `/tmp/vrlink_addon.log` | `tail /tmp/vrlink_addon.log` found nothing for every GUI session — the documented first diagnostic step silently failed. Now `~/Library/Logs/vrlink/addon.log` |
| 25 | The per-eye scratch still (`write_still=True`) was only deleted when the pixels were read back from it | one 400 KB `vrlink_eye_*.png` orphan per frame on the Render-Result path, and on every failed render; one was found in the temp directory after a soak. `render_eye` now removes it in a `finally` |

Items 14–16 are caught by review only: **there is no Android test suite**, because
running one needs an emulator and a device matrix. This is a real gap and is
listed as such below.

Item 18 is a performance defect rather than a correctness one: the lens warp cost
42.7 ms for both eyes at 640×720, which alone missed the 33.3 ms budget, and is now
27.1 ms with bit-identical output. It was found by `vrlink-bench`, not by a test —
which is the point of having the benchmark.

Item 19 is the opposite case: the add-on's panel code was only ever exercised
against a stubbed `bpy`, so a button that could never start a server survived
until a stub-`bpy` test asked what host and port it actually passed. That is why
the add-on has its own test module rather than only a stub in a scratch
directory.

Item 20 is the first one found *with* Blender: `vrlink-bridge-check` against a
headless instance showed the rig rendering empty sky at zero disparity, which no
unit test could have seen.

Items 21-24 came from driving a **live GUI Blender** with purpose-built scenes
and raw sockets (the `tools/audit_*.py` scripts above). Each was measured before
it was touched — the 0.28 m cube that rendered like a 1 m one, the cube at x=+1
that rendered dead centre, the animated frame that came back byte-identical, and
the log file that was not where four documents said it was. None of them was
reachable from the unit suite, because a stubbed `bpy` has no opinion about
sizes, caching or event loops.

## What is *not* tested here, and why

| Untested | Why | How to test it |
| --- | --- | --- |
| Android app on a device | no phone attached | `adb install`, then `adb logcat -s VrLink VrLink.Main VrLink.Sensors VrLink.Camera VrLink.Display VrLink.ARCore` (all six tags — see §C5 of [docs/RUNBOOK.md](RUNBOOK.md)) |
| Camera capture and hardware H.264 encode | no phone camera | connect and watch for `camera streaming 640x480 @30` |
| ARCore 6DoF | needs a certified device | the app logs its probe result at startup |
| Blender/Eevee rendering **inside the GUI add-on** | the in-process timer path is now verified over TCP against a live GUI Blender (above); what remains untested is the **panel UI itself** — no accessibility permission for GUI automation on this machine | click *Start server* in your own Blender, then `vrlink-bridge-check` |
| Long-session memory behaviour | 300 eyes grew Blender's RSS by 5 MB with no plateau yet; a multi-hour session was not run | watch `ps -o rss= -p <blender>` during a long session |
| H.264 decode on the Mac | `av` is not installed | `pip install av`, then hand tracking + VIO get images |
| Real Wi-Fi latency and loss | needs two devices | `vrlink-sim --real-socket` is the closest proxy and is tested |
| Optics: IPD, FOV, distortion | needs eyes | tune `display.*` by looking through the lenses |
| Scale accuracy (1 virtual metre = 1 real metre) | needs a measured baseline | `vrlink-calib --baseline-m 1.0` |

Nothing in that table is a claim of success. The Android code compiles and
packages into a valid APK — verified with `aapt2 dump badging`, which confirms the
package name, min/target SDK, declared permissions, required sensors, and the
launcher activity — but "it builds" is not "it runs on your phone".

## Verifying the Android build yourself

```bash
cd android && ./gradlew assembleDebug
~/Library/Android/sdk/build-tools/34.0.0/aapt2 dump badging \
    app/build/outputs/apk/debug/app-debug.apk
```

Expected: `package: name='com.vrlink.phone'`, `sdkVersion:'26'`,
`targetSdkVersion:'34'`, permissions `INTERNET`, `ACCESS_NETWORK_STATE`, `CAMERA`,
`WAKE_LOCK`; required features `android.hardware.sensor.gyroscope` and
`android.hardware.sensor.accelerometer`; optional `android.hardware.camera.ar`;
launchable activity `com.vrlink.phone.MainActivity`.
