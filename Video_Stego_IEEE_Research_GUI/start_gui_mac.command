#!/bin/bash
# Launch the six-page IEEE video steganography research GUI on macOS.
set -e
cd "$(dirname "$0")"

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "FFmpeg is required. On macOS with Homebrew: brew install ffmpeg"
  read -r -p "Press Enter to close this window..." _
  exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 is required: install Python 3.11+ first."
  read -r -p "Press Enter to close this window..." _
  exit 1
fi

if ! python3 -c 'import tkinter' >/dev/null 2>&1; then
  echo "Your Python does not have Tkinter."
  echo "With Homebrew Python 3.12, for example: brew install python-tk@3.12"
  echo "Or install a Python release that includes Tkinter from python.org."
  read -r -p "Press Enter to close this window..." _
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "Creating a Python environment in .venv ..."
  python3 -m venv .venv
fi
PYTHON="./.venv/bin/python"
if ! "$PYTHON" -c 'import tkinter, numpy, scipy, skimage' >/dev/null 2>&1; then
  echo "Installing required scientific Python packages (first launch only)..."
  "$PYTHON" -m pip install -r requirements_gui.txt || {
    echo "Package installation failed. Check your internet connection and Python setup."
    read -r -p "Press Enter to close this window..." _
    exit 1
  }
fi

echo "Starting Video Steganography Research Studio..."
"$PYTHON" video_stego_gui.py || {
  echo "The GUI closed with an error."
  read -r -p "Press Enter to close this window..." _
  exit 1
}
