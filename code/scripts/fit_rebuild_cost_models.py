"""Fit both frozen deployment cost models from completed calibration collections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from budgeted_pref.deployment_cost_model import (
    fit_offline_batch_deployment_cost_model,
    fit_online_single_request_deployment_cost_model,
)
from budgeted_pref.io_utils import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    calibration_votes = root / "artifacts/vote_collection/helpsteer3_calibration1024/final_votes.jsonl"
    calibration_labels = (
        root / "artifacts/prepared/g1/helpsteer3_calibration1024/historical_human_labels.jsonl"
    )
    offline_path = (
        root / "artifacts/g1/deployment_cost/helpsteer3_calibration1024"
        / "offline_batch_frozen_cost_model.json"
    )
    online_path = (
        root / "artifacts/g1/deployment_cost/helpsteer3_online_cost_calibration128"
        / "frozen_cost_model.json"
    )
    fit_offline_batch_deployment_cost_model(
        calibration_votes, calibration_labels, offline_path,
    )
    fit_online_single_request_deployment_cost_model(
        root / "artifacts/vote_collection/helpsteer3_online_cost_calibration128/raw_votes.jsonl",
        root / "code/configs/rebuild/collect_votes.helpsteer3.online_cost_calibration128.server.json",
        calibration_votes,
        calibration_labels,
        online_path,
    )
    print(json.dumps({
        "status": "completed",
        "offline_cost_model_sha256": sha256_file(offline_path),
        "online_cost_model_sha256": sha256_file(online_path),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
