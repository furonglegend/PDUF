"""Fit sensitivity surrogates on calibration and evaluate once on development."""

from __future__ import annotations

import argparse
import json

from budgeted_pref.sensitivity_surrogate import fit_sensitivity_surrogates


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze four calibration-only sensitivity surrogates and evaluate them on disjoint development records."
    )
    parser.add_argument("--calibration-records", required=True)
    parser.add_argument("--calibration-summary", required=True)
    parser.add_argument("--development-records", required=True)
    parser.add_argument("--development-summary", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    result = fit_sensitivity_surrogates(
        calibration_records_path=args.calibration_records,
        calibration_summary_path=args.calibration_summary,
        development_records_path=args.development_records,
        development_summary_path=args.development_summary,
        output_dir=args.output_dir,
    )
    print(json.dumps({
        "status": result["status"],
        "split": result["split"],
        "feature_modes": list(result["models"]),
        "development_pair_count": result["development"]["pair_count"],
        "evaluation_path": result["evaluation_path"],
    }, indent=2))


if __name__ == "__main__":
    main()
