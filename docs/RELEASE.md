# Release process

## Readiness classification

**Current classification: beta for the Mac + Blender path, experimental for the
phone path.**

* *Beta* means the Mac package, simulator, Blender bridge, protocol, tests and
  docs are exercised; the phone side compiles and its APK is valid, but it has
  not been run on a device in this build.
* It is not *stable*: no phone has decoded the H.264 stream here, the Cipher is
  home-grown, and ARCore dependency has been removed (tracking is Mac-side VIO only).
* It is not *experimental* across the board: 413 automated tests and measured
  frame rates back the Mac/Blender half.

Move the classification only with evidence: an M06 (or listed device) run with
`adb logcat` showing pairing, decode and sustained frames, plus measured
end-to-end latency. Record the device, OS build, Wi-Fi band and numbers in
[docs/COMPATIBILITY.md](COMPATIBILITY.md).

## Versioning

`0.MINOR.PATCH` until 1.0. MINOR for behaviour changes, PATCH for fixes.
Update `pyproject.toml`, `CHANGELOG.md`, and the APK `versionName` in
`android/app/build.gradle` together.

## Checklist

1. `git status` clean; no `.env`, keystore, `dist/` or APK committed.
2. `.venv/bin/python -m pytest` → all pass (record the count).
3. `.venv/bin/vrlink-sim --real-socket --encrypt --codec h264 --frames 12 --render-size 320`
   → 12/12 received, `missed 0`.
4. `cd android && ./gradlew assembleDebug` → `BUILD SUCCESSFUL`.
5. `aapt2 dump badging` shows the expected package, SDK levels and permissions.
6. If Blender is available: worker → `vrlink-bridge-check` → `tools/audit_frames.py`
   at the shipped profile.
7. Run `tools/release.sh`, then record `dist/SHA256SUMS`.
8. Write the changelog entry, including **what was not tested**.
9. Tag `vX.Y.Z` locally. Pushing tags/releases is a human decision.
10. Update the compatibility table with anything newly verified.

## Artifacts

| File | Produced by |
| --- | --- |
| `dist/vrlink-<version>-py3-none-any.whl` | `python -m build` |
| `dist/vrlink-<version>.tar.gz` | `python -m build` |
| `dist/app-debug.apk` | `./gradlew assembleDebug` (debug-signed, not for stores) |
| `dist/SHA256SUMS` | `tools/release.sh` |

The wheel does not include PyAV; users install `vrlink[video]`. A store-ready
APK needs a signing config and `assembleRelease` with the maintainer's keystore,
which is deliberately not in the repository.

## What must not be published

Pairing codes, session logs from a live run, `android/local.properties`,
keystores, private IP addresses in screenshots, and benchmark numbers that were
not measured on the machine named in the docs.
