#!/bin/bash
# Orbitals Installation Script
# Sets up the development environment for Orbitals (VRLink) on macOS

set -e

echo "=== Orbitals (VRLink) Installation ==="
echo ""

# Check Python version
PYTHON_VERSION=$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)
REQUIRED_VERSION="3.9"
if ! python3 -c "import sys; exit(0 if sys.version_info >= (3,9) else 1)"; then
    echo "Error: Python 3.9+ required, found $PYTHON_VERSION"
    exit 1
fi
echo "✓ Python $PYTHON_VERSION found"

# Create virtual environment
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi
echo "✓ Virtual environment ready"

# Activate venv and install dependencies
source .venv/bin/activate
echo "Installing dependencies..."
pip install -e .
pip install -e .[video]  # PyAV for H.264
pip install pytest
echo "✓ Python dependencies installed"

# Check for Blender
if command -v blender &> /dev/null; then
    BLENDER_VERSION=$(blender --version | head -n1)
    echo "✓ Blender found: $BLENDER_VERSION"
else
    echo "⚠ Blender not found. Install from blender.org for GPU rendering."
fi

# Check for Android SDK
if [ -n "$ANDROID_HOME" ] && [ -d "$ANDROID_HOME" ]; then
    echo "✓ Android SDK found at $ANDROID_HOME"
else
    echo "⚠ ANDROID_HOME not set. Set it for Android builds."
fi

# Check Java
if command -v java &> /dev/null; then
    JAVA_VERSION=$(java -version 2>&1 | head -n1)
    echo "✓ Java found: $JAVA_VERSION"
else
    echo "⚠ Java not found. Required for Android builds."
fi

echo ""
echo "=== Installation Complete ==="
echo ""
echo "Next steps:"
echo "  1. Activate environment:  source .venv/bin/activate"
echo "  2. Run tests:            python -m pytest"
echo "  3. Run simulator:        python -m vrlink.tools.simulator --frames 30 --render-size 320"
echo "  4. Build Android APK:    cd android && ./gradlew assembleDebug"
echo "  5. Run server:           python -m vrlink.app.mac_server --simulate --frames 30"
echo ""
echo "For detailed instructions, see README.md"