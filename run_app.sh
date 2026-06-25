#!/usr/bin/env bash
set -euo pipefail
python scripts/generate_sample_data.py
python scripts/run_calibration.py
python app.py
