#!/bin/bash
# Orbitals (VRLink) - Mac Server Launcher

set -e

cd "$(dirname "$0")"

# Activate virtual environment
if [ ! -d ".venv" ]; then
    echo "Virtual environment not found. Run ./install.sh first."
    exit 1
fi

source .venv/bin/activate

echo "Starting Orbitals Mac Server..."

# Default to simulation mode if no phone connected
if [ "$1" = "--phone" ]; then
    echo "Starting with phone connection..."
    python -m vrlink.app.mac_server --config config/mac.json
else
    echo "Starting in simulation mode (no phone required)..."
    python -m vrlink.tools.simulator --frames 60 --render-size 320
fi