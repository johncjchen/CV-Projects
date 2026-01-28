#!/bin/bash
# Run AR Boids - Flocking simulation that reacts to your hands

cd "$(dirname "$0")"
python3 ar_boids/main.py "$@"
