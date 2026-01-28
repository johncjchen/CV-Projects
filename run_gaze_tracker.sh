#!/bin/bash
# Run Eye Gaze Tracker
# Shows where on screen you're looking (requires calibration)

cd "$(dirname "$0")"
python3 eye_gaze_tracker/main.py "$@"
