# Building

Everything builds from the repository root; no generated sources are checked in.

## Python package

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest
```

A wheel and sdist (requires the `build` package):

```bash
.venv/bin/python -m pip install build
.venv/bin/python -m build
# dist/vrlink-0.1.0-py3-none-any.whl, dist/vrlink-0.1.0.tar.gz
```

The package contains no compiled extensions; `av` (H.264) is an optional extra
and is *not* bundled.

## Android APK

Requirements: JDK **17**, Android SDK with build-tools 34.0.0 and platform 34.
`android/local.properties` must point at the SDK (`sdk.dir=…`); Android Studio
writes it for you, or set `ANDROID_HOME`.

```bash
cd android
JAVA_HOME=$(/usr/libexec/java_home -v 17) ./gradlew assembleDebug
```

Output: `android/app/build/outputs/apk/debug/app-debug.apk` (debug-signed,
installable, not for distribution). A release build needs your own keystore:

```bash
JAVA_HOME=$(/usr/libexec/java_home -v 17) ./gradlew assembleRelease
# unsigned unless signingConfig is configured in android/app/build.gradle.kts
```

Verify the APK without a device:

```bash
~/Library/Android/sdk/build-tools/34.0.0/aapt2 dump badging \
    app/build/outputs/apk/debug/app-debug.apk
```

## Blender add-on

No build step: `blender/vrlink_addon.py` is installed through Blender's
Preferences. It must remain a single file because Blender loads it directly.
Python syntax is checked by the test suite, and its render path is exercised by
`tests/test_blender_addon.py`.

## One-shot release artifacts

```bash
tools/release.sh
```

Produces `dist/` with the wheel, sdist and a copy of the debug APK, plus
`dist/SHA256SUMS`. See [RELEASE.md](RELEASE.md).

## Reproducibility notes

* The Android build pins Gradle 8.7 via the wrapper, AGP 8.5.2 and Kotlin 2.0.21
  in `android/build.gradle` (Groovy, no version catalog).
* Python builds are pure-Python and deterministic apart from timestamps.
* Blender output depends on the Blender version; the tested version is 5.1.0.
