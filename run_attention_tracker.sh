#!/bin/bash
# Run Eye Attention Tracker
# Monitors if you're looking at the screen, counts look-aways > 2 seconds

cd "$(dirname "$0")"
python3 eye_attention_tracker/main.py "$@"
