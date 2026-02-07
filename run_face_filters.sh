#!/bin/bash
# Run Face Filters
cd "$(dirname "$0")"
python3 face_filters/main.py "$@"
