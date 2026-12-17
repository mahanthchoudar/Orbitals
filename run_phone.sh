#!/bin/bash
# Orbitals (VRLink) - Android Phone Launcher

set -e

cd "$(dirname "$0")/android"

# Check for Android SDK
if [ -z "$ANDROID_HOME" ]; then
    echo "Error: ANDROID_HOME not set. Please set ANDROID_HOME to your Android SDK path."
    exit 1
fi

if [ ! -d "$ANDROID_HOME" ]; then
    echo "Error: ANDROID_HOME points to non-existent directory: $ANDROID_HOME"
    exit 1
fi

# Check for connected device
if ! adb devices | grep -q "device$"; then
    echo "No Android device connected. Connect your Samsung Galaxy M06 via USB-C."
    exit 1
fi

echo "Building and installing Orbitals Phone App..."

# Build debug APK
JAVA_HOME=$(/usr/libexec/java_home -v 17) ./gradlew assembleDebug

# Install
adb install -r app/build/outputs/apk/debug/app-debug.apk

# Launch app
adb shell am start -n com.vrlink.phone/.MainActivity

echo "App launched. Enter Mac's IP:port and pairing code on phone, then tap Connect."