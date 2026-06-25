$ErrorActionPreference = "Stop"
python scripts/generate_sample_data.py
python scripts/run_calibration.py
python app.py
