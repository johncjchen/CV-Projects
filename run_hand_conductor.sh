#!/bin/bash
# Run Hand Conductor
# Track hands/fingers for spatial control and effects

cd "$(dirname "$0")"
python3 hand_conductor/main.py "$@"
