from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leap.calibration import run_full_calibration


def main() -> None:
    input_csv = ROOT / "data" / "sample" / "sample_predictions.csv"
    output_dir = ROOT / "outputs" / "calibration_v1"
    result = run_full_calibration(input_csv, output_dir)
    print("LEAP_CALIBRATION_COMPLETE")
    print(f"weights={result.weights}")
    print(f"threshold={result.threshold:.6f}")
    print(f"calibration_overall_accuracy={result.calibration_overall_accuracy:.6f}")


if __name__ == "__main__":
    main()
