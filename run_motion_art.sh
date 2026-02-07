#!/bin/bash
# Run Motion Art
cd "$(dirname "$0")"
python3 motion_art/main.py "$@"
