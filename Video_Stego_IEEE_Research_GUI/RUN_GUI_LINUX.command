#!/bin/bash
set -e
cd "$(dirname "$0")"
python3 -m pip install -r requirements_gui.txt
python3 video_stego_gui.py
