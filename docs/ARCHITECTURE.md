# Architecture

## The one rule

**Dependencies point downward, and only downward.**

```
        app / tools            (wiring, CLIs)
              │
           vr, renderer        (stereo, pipeline | rasteriser, Blender bridge)
              │
   networking, tracking, gestures, spatial
              │
            shared             (math, pose, protocol, config, logging)
```

Consequences, each of which is enforced by the imports:

* `tracking` and `gestures` never import a renderer. You can run all the tracking
  maths and the gesture recogniser on a machine with no display code at all.
* `renderer` never imports sensors. A renderer takes a `RenderRequest` and returns
  pixels; it does not know where the pose came from.
* `shared` imports nothing from the project. It is safe to unit-test in isolation.
* `app` and `tools` are the only places that know everything. They are glue, and
  deliberately thin.

The payoff is testability. 413 tests run in ~17 s with no network, no phone, no
GPU, and no Blender, because every layer can be instantiated with the layer below
it faked.

## Layer by layer

### `shared/` — the vocabulary

| Module | Owns |
| --- | --- |
| `mathx.py` | `Vec3`, `Quaternion`, 4x4 matrix helpers, and the Euler-order helpers. The only place rotation composition order is decided. |
| `pose.py` | `Pose` (position + orientation + frame + timestamp) and **the one** frame conversion, `android_arc_to_vr_world`. |
| `protocol.py` | The 32-byte wire header, message types, every payload encoder/decoder, and `FrameAssembler` for reassembling fragmented frames. |
| `config.py` | Dataclass config with the verified M06 defaults, JSON loading, and `validate()` which refuses impossible geometry. |
| `logging_setup.py` | JSON logging, `LatencyHistogram`, `RateMeter`. |

### `networking/` — the link

| Module | Owns |
| --- | --- |
| `transport.py` | `Transport` interface, `SocketTransport` (real UDP), `LoopbackTransport` (in-memory, with a loss rate). |
| `security.py` | Pairing code, HKDF-style key expansion, directional keys, encrypt-then-MAC, replay rejection, and the `Handshake` state machine. |
| `session.py` | Liveness, timeouts, RTT/jitter/loss statistics, reconnect backoff. |
| `link.py` | `VrLink`: datagram → typed authenticated event. Fragments outgoing frames, reassembles incoming ones. **No application logic.** |

`VrLink` is the seam that makes the system testable end to end: the simulator and
the real Android app both speak to it, so the protocol is exercised for real in
tests.

### `tracking/` — where 6DoF comes from

| Module | Owns |
| --- | --- |
| `imu.py` | `ComplementaryAHRS` (Mahony-style explicit complementary filter, gravity-referenced against **world up**, plus gyro-bias integration), and `ImuIntegrator` (dead reckoning + zero-velocity updates). |
| `vio.py` | Genuine numpy computer vision: Harris corners, NCC matching with mutual-best and ratio tests, Hartley-normalised 8-point essential matrix, Sampson error, 4-fold cheirality resolution, DLT triangulation, and RANSAC with non-minimal hypotheses plus local optimisation. |
| `predictor.py` | Constant-velocity prediction in position **and** orientation, with a horizon clamp and a refusal to extrapolate across pose gaps longer than 0.5 s. |
| `calibration.py` | Origin removal, floor shift, scale, and drift measurement. |
| `backends.py` | `TrackingBackend` interface plus `MacVIOBackend`, `SimulatedBackend`, and the `make_backend` factory. ARCore backend has been removed. |

Everything downstream sees only `TrackingBackend.update() -> Pose`. Whether ARCore
or the Mac produced the pose is invisible.

### `gestures/` — what the hand did

* `hands.py` — the 21-landmark MediaPipe topology, a canonical open hand, and
  palm-width normalisation.
* `recognizer.py` — a hysteresis state machine producing `PINCH`, `GRAB_BEGIN`,
  `GRAB_MOVE`, `GRAB_ROTATE`, `GRAB_END`, `POINT`, `OPEN_PALM`, `TWO_HAND_SCALE`.
  It answers *what did the hand just do*, never *which cube moved*.
* `trackers.py` — `MockHandTracker` (scripted, deterministic), `MediaPipeHandTracker`,
  `PhoneSideHandTracker`.

### `spatial/` — what that means for the world

* `scene.py` — node graph, transforms, primitives, frustum-aware raycast.
* `interaction.py` — `HandRayMapper` (normalised camera space → world ray),
  `GrabState`, `InteractionManager` (grab / move / rotate / scale).
* `physics.py` — lightweight rigid bodies; grabbed objects become kinematic so
  the physics step cannot fight the hand.

### `vr/` — the two eyes

* `stereo.py` — eye poses from a pure IPD offset, per-eye projection from the lens
  FOV, and the side-by-side composite the phone displays.
* `lens.py` — barrel pre-distortion with chromatic offsets, precomputed as flat
  gather indices.
* `pipeline.py` — the frame loop: predict the pose forward to when the frame will
  actually be shown, render both eyes, warp, composite, and drop frames whose pose
  is stale.

### `renderer/` — pixels

`Renderer.render_eye(RenderRequest) -> (H, W, 3) uint8` is the entire contract.

* `software.py` — z-buffered rasteriser with near-plane clipping. No dependencies.
* `blender_bridge.py` — TCP bridge to a Blender add-on that renders with Eevee.
* `NullRenderer`, `LoopbackRenderer` — for tests and for measuring overhead.

`make_renderer("blender")` **falls back** to software when Blender is absent
rather than failing, so a missing Blender costs quality, not the session.

### `app/` — the frame loop

`MacApplication.step()` does exactly one thing in one order:

1. **track** — get a calibrated 6DoF pose,
2. **gestures** — recognise events from the local tracker,
3. **physics** — step rigid bodies,
4. **animate** — advance the scene (the Blender renderer then receives the moved
   nodes as a per-frame `transforms` message, so motion and grabbed objects are
   visible instead of frozen),
5. **render** — predict, render both eyes, warp, composite,
6. **send** — fragment the composite onto the link.

The order is deterministic and therefore reproducible, which is why the
gesture→interaction test can assert exact grab/release counts.

## Threading

| Thread | Runs |
| --- | --- |
| Mac main (or `run()` loop) | tracking, gestures, physics, render, send |
| Mac UDP receiver | inside `VrLink.poll()`, called from the frame loop — single-threaded by design, so no locking is needed anywhere on the Mac |
| Phone link RX thread | socket reads, unsealing, reassembly |
| Phone IMU HandlerThread | sensor callbacks, batching |
| Phone ARCore thread | Removed - ARCore dependency eliminated |
| Phone encoder thread | `MediaCodec` drain |
| Phone GPU/UI thread | display |

Keeping the whole Mac side single-threaded is a deliberate latency decision: no
locks on the hot path, and one place where a frame's inputs are sampled.

## Why the split is where it is

The phone owns what it has dedicated silicon for — sensor acquisition, camera
capture, and hardware H.264 encode/decode. The Mac owns everything that needs a
real CPU: tracking mathematics, the scene, physics, gestures, and rendering.

That is also why the camera stream exists at all: it feeds **two** consumers on the
Mac (VIO and hand tracking) from one 2 Mbps encode.

## Extension points for AR / VFX later

* **Tracking** — implement `TrackingBackend`; register a name in `make_backend`.
* **Rendering** — implement `Renderer`; the open/scene graph is already abstract.
* **Gestures** — the recogniser is scene-free, so new gestures are new events, not
  new scene code.
* **Scene content** — see `app/scene_builder.py`; it composes `Geometry` nodes and
  returns the interactive targets.
* **Wire format** — reserved header bytes, a `flags` byte, and four float slots in
  the frame header (already used for fragment metadata) are the room to grow.
