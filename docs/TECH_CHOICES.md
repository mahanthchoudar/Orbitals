# Technology choices

Each entry states the decision, the reason, and what was rejected. Where a
measurement decided it, the number is given.

## Python 3.9 on the Mac for tracking and control

**Chosen** because the hard parts are numerical (quaternion fusion, RANSAC,
essential-matrix estimation) and numpy expresses them in a page instead of a
thousand lines of C++. The latency-critical loop is not Python-bound: it is ~43 ms/frame of *numpy* work, with the
interpreter overhead in the tens of microseconds.

**Rejected**: C++/Rust for the Mac side. Better constant factors, but the whole
system is a research prototype where iteration speed matters more than 2x on a
path that is already dominated by array maths. If the CPU renderer ever becomes
the production path, that calculus changes — which is why the renderer is an
interface.

## Blender + Eevee for real rendering

**Chosen** because the user asked for it, and because it is the only practical way
to get lit, shadowed, high-quality scenes at 640x720 on a CPU-only Mac. Eevee on a
Metal-backed Blender is orders of magnitude faster than a hand-written numpy
rasteriser, and it means scene authoring is Blender's problem, not ours.

The integration is a **TCP bridge** rather than a Python module import, because
Blender must own its own main loop. `renderer/blender_bridge.py` speaks a tiny
framing protocol (`b"RENDER\n"`, u32 length, JSON header, payload) and
`blender/vrlink_addon.py` is the server.

**Fallback, not failure**: `make_renderer("blender")` degrades to the CPU
rasteriser when Blender is absent, and logs a warning every frame it does so. A
missing Blender costs image quality, not the session.

## A hand-written CPU rasteriser, kept as a first-class renderer

**Chosen** so the entire system is runnable and testable with no Blender, no GPU,
and no external dependency — which is also what makes 407 tests possible in ~17 s.
It is z-buffered with near-plane clipping, which is enough for the demo scene.

**Measured cost**: ~43 ms/frame at 640x720, against a 33.3 ms budget (single-run
medians, a few percent of run-to-run variance). Below-nominal 320x320 sits right on
the boundary at ~33 ms. So the CPU path does **not** meet 30 FPS at full resolution.
That is stated in the README and in the benchmark output; it is not hidden behind a
"meets target" claim.

## A Mahony-style complementary filter, not Madgwick

**Chosen after a measured failure.** The first implementation was a Madgwick port
that assumed gravity points down **-Z**. The phone reports gravity along **+Y**,
so pitch and roll drifted and the horizon tilted with yaw. The fix was to take an
explicit `world_up` and correct against it:

```
error = accel_measured × world_up   (in body frame)
omega = gyro + kp * error + ki * integral(error)
```

Verified properties (each a test): 10 s of 1 rad/s yaw produces exactly the
expected wrap value with pitch and roll staying at 0; an injected 0.6 rad roll
converges to 0; at-rest position drift is 0.

**Rejected**: feeding a magnetometer by default. Indoors it is dominated by
structural steel and buzzing electronics; it is `use_magnetometer: false` by
default and opt-in.

## Real numpy VIO rather than a stub

**Chosen** because "6DoF" means nothing if the position is a decaying integrator.
`tracking/vio.py` is Harris corners (strided convolution), NCC matching with
mutual-best + ratio tests, a **Hartley-normalised** 8-point essential matrix,
Sampson error, 4-fold decomposition resolved by cheirality, and DLT triangulation.

Two findings worth recording:

* **Hartley normalisation is not optional.** Without it the essential matrix was
  ill-conditioned enough to fail on well-textured synthetic pairs.
* **Non-minimal RANSAC hypotheses are much better.** 8-point-on-8-sample
  hypotheses averaged ~33 inliers; sampling `m = clamp(n // 12, 8, 16)` points with
  local optimisation (refit/recount, ≥6 rounds) gives a stable **0.76** inlier
  ratio across seeds. Default iterations are `max(400, 40 * (n // 8))`.

**Honest caveat**: the synthetic test pair has a small baseline/depth ratio
(~0.075), which makes the rotation ill-conditioned. Rotation agreement is
therefore asserted to a few degrees, not to 1e-6. That is a property of the test
data, and pretending otherwise would be encoding a lie.

## Loosely-coupled VIO rather than a full MSCKF/VINS

**Chosen** because a tightly-coupled estimator is a research project with a long
tuning tail, while a loosely-coupled design is debuggable: IMU runs at high rate
for smooth orientation, visual updates anchor position, and the correction is
**slewed** in (0.25 new / 0.75 old) instead of snapped, which is the difference
between a correction you can see and a visible jerk.

## UDP, with reliability layered only where it pays

**Chosen** for pose, IMU, gestures and frames. TCP would stall the whole stream on
one lost datagram; for data that is superseded every few milliseconds, losing it is
strictly better than waiting for it.

Reliability is not absent — it is *targeted*: a heartbeat, ping/pong RTT, loss and
jitter statistics, session timeout, and exponential reconnect backoff. Only the
handshake and calibration care about delivery.

## Custom standard-library security rather than a crypto library

**Chosen** so the whole project installs with one dependency (numpy) and every
security property is unit-testable. 6-digit pairing code, HMAC-SHA256
challenge/response, HKDF-style key expansion, SHA256-CTR keystream with
encrypt-then-MAC, replay rejection via a counter set.

**Rejected**: AES-GCM via `cryptography`. Fewer lines and a better-audited
primitive, at the cost of a C-extension dependency and an unverifiable claim (no
AES in the standard library). The documentation states plainly that this is not
AES-GCM rather than implying equivalent assurance. For a LAN threat model with a
human-shared secret, it is proportionate.

**The cost, measured.** Sealing is pure Python, so its throughput is bounded by
`hashlib`. At ~600 KB per raw frame that is roughly **30–50 ms/frame**, which is
why `--encrypt` is off by default and why raw-RGB streaming is a development path.
At the real 720p H.264 frame size (~50 KB) the same work is ~2 ms, so encryption is
affordable on the path that actually ships — but this is a genuine reason not to
encrypt a raw-RGB 720p stream rather than a stylistic preference.

The effect is visible and was traced rather than assumed. An encrypted
`--real-socket` run at 320px reports 3 of 6 frames, and the accounting shows
**`rendered 3 + drops 3 = 6`** with all 30 datagrams sent and
**`phone missed: 0`**. So every fragment arrived and reassembled: the Mac was
deliberately *dropping* frames whose pose had gone stale (past
`render.drop_stale_ms`) because the sealing CPU cost stretched the frame loop.
That is the stale-frame guard working, not loss or corruption. Encryption is not
the problem; sealing 600 KB in pure Python is.

## Fragmenting frames in the protocol rather than reducing frame size

**Chosen** because it is the only option that works at any resolution. The bug it
fixes was found by measurement: `vrlink-sim --real-socket --render-size 320`
delivered **0 of 10 frames** while the loopback path delivered 25 of 25. A 640x320
composite is 600 KB, ten datagrams, and a single `sendto` of it fails with
`EMSGSIZE` — silently, because the transport catches `OSError`.

The fix rides in the frame header's four reserved float slots, so the 40-byte
layout and both implementations were unchanged. **The existing real-UDP test had
not caught it because it used 96px, where a frame is 55 KB and fits in one
datagram.** That test now uses a size that requires fragmentation.

**Rejected**: forcing small resolutions. That would "fix" the symptom by making
the product worse, and it would still break the moment a keyframe grew.

## Flat `np.take` for the lens warp

**Chosen on measurement.** The lens warp is the largest single per-frame cost on
the CPU path. Four 2-D fancy-index operations per channel became four gathers from
one flattened interleaved plane, with indices scaled by the channel stride. This
avoids copying each channel out first and is **bit-identical**:

| | before | after |
| --- | --- | --- |
| 640x720, per eye | 21.3 ms | **13.6 ms** |
| 640x720, both eyes | 42.7 ms | **27.1 ms** |
| 320x320, both eyes | 10.1 ms | **6.2 ms** |

At 640x720 the warp alone now fits the 33.3 ms budget (it did not before).

## Running hand tracking on the Mac by default

**Chosen** because the phone is already busy capturing, encoding, and decoding
frames, while the Mac has idle CPU — and the camera stream is crossing the link
anyway, so one encode feeds both VIO and hand tracking. `PhoneSideHandTracker`
exists behind the same interface for when bandwidth matters more than phone CPU.

**Notable decision**: pinch thresholds are normalised by **palm width** (index MCP ↔
pinky MCP), not by wrist distance, plus hysteresis (`pinch_on = 0.35`,
`pinch_off = 0.55`). Normalising by image size made a hand near the camera and a
hand far away produce different decisions.

## Platform views on the phone, no AndroidX UI stack

**Chosen** to keep the APK and the build simple: platform views, a platform
Material theme, and no AppCompat. AndroidX is enabled only because ARCore's AAR
needs its annotations. The stereo display is a `SurfaceView` — for H.264 the
decoder writes straight onto the display surface and frames never round-trip
through system memory.

**Explicitly not done here**: lens warp on the phone. The Mac already warped each
eye, and correcting twice would look worse, not better. One place applies the
correction.

## Prediction as constant-velocity in position *and* orientation

**Chosen** because at 30 FPS a frame is presented ~16-33 ms after its pose was
sampled, and that lag is perceivable during head turns. Angular velocity comes
from the quaternion log. Two guards: the horizon is clamped
(`prediction_horizon_ms = 25`), and pose gaps longer than 0.5 s are **ignored** —
otherwise a stale pose implies an enormous velocity and the predictor throws the
view across the room.
