# Contributing to VRLink

Thanks for helping. VRLink is a phone-as-headset 6DoF VR system: a Mac renders,
a phone displays, and everything in between is measured.

## Before you start

Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and the invariants in
[docs/HANDOFF.md](docs/HANDOFF.md). The one architectural rule is that
dependencies point **downward only** (`app/tools → vr/renderer → networking/
tracking/gestures/spatial → shared`). A pull request that makes `tracking`
import a renderer will be asked to change.

Two promises the project keeps, and reviewers check:

1. **No silent downgrade.** Tracking may fall back from ARCore to Mac VIO, and
   rendering from Blender to the CPU rasteriser, but each fallback is logged and
   visible in `report()`. Never make a fallback quiet.
2. **No unverified claims.** If you could not run it on hardware, say so in the
   PR and in the docs. "Builds" is not "works".

## Setup

```bash
git clone <your fork>
cd prototype-2
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,video]'
.venv/bin/python -m pytest          # 407 tests, no hardware needed
```

Optional pieces: `mediapipe` for real hand tracking (`.[hand]`), Blender 5.x for
the Eevee renderer, Android SDK 34 + JDK 17 for the phone app.

## What to run before opening a PR

```bash
.venv/bin/python -m pytest                       # must pass
.venv/bin/vrlink-sim --frames 12 --render-size 320
cd android && JAVA_HOME=$(/usr/libexec/java_home -v 17) ./gradlew assembleDebug
```

If you touched rendering and have Blender, also run
`vrlink-bridge-check` against a live worker; if you touched the phone app, state
which device/OS you installed it on, or that you only compiled it.

## Code style

* Python: 4 spaces, type hints on public functions, no new runtime dependencies
  without a reason in the PR. Standard library + numpy only in `shared/`.
* Kotlin: match the existing files; no new AndroidX dependency for something
  `Activity`/`SurfaceView` already does. All UI updates on the main thread.
* Keep the wire format in `shared/protocol.py` and `android/.../Protocol.kt` in
  step. A layout change needs both sides and a test.

## Tests

Add a test with every behavioural fix. Prefer a real seam (a loopback socket,
the actual encoder, a temp file) over a mock. Hardware-dependent behaviour must
be marked skipped with a reason rather than faked.

## Commits and pull requests

* One logical change per commit; imperative subject, then why in the body.
* Describe what you ran, and what you could not run.
* Do not commit pairing codes, IP addresses, keystores, `.env` files or build
  outputs (`dist/`, `*.apk`).
* By contributing you agree your work is licensed under the MIT license in
  [LICENSE](LICENSE).
