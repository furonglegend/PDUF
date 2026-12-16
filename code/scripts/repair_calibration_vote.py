"""Run or merge the frozen one-shot calibration vote repair."""

from __future__ import annotations

import argparse
import json

from budgeted_pref.calibration_repair import merge_calibration_repair, run_calibration_repair


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "merge"):
        item = subparsers.add_parser(command)
        item.add_argument("--policy", required=True)
    args = parser.parse_args()
    if args.command == "run":
        result = run_calibration_repair(args.policy)
        summary = {
            "status": result["status"],
            "valid": result["valid"],
            "merge_eligible": result["merge_eligible"],
            "repair_id": result["repair_id"],
            "repair_run_id": result["repair_run_id"],
            "repair_record_sha256": result["repair_record_sha256"],
            "calibration_human_labels_used_by_repair": False,
            "test_labels_read": False,
            "test_results_read_or_modified": False,
        }
    else:
        result = merge_calibration_repair(args.policy)
        summary = {
            "status": result["status"],
            "valid_panel_ready": result["valid_panel_ready"],
            "added_valid_vote_count": result["added_valid_vote_count"],
            "post_repair_valid_vote_count": result["post_repair_valid_vote_count"],
            "final_votes_sha256": result["final_votes_sha256"],
            "calibration_human_labels_used_by_repair": False,
            "test_labels_read": False,
            "test_results_read_or_modified": False,
        }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
