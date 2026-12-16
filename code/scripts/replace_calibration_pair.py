"""Freeze, materialize, or finalize the approved single calibration replacement."""

from __future__ import annotations

import argparse
import json

from budgeted_pref.calibration_replacement import (
    finalize_calibration_replacement,
    make_replacement_collection_config,
    prepare_replacement_selection,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Single deterministic calibration pair replacement; collection is a separate reviewed step"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare-selection")
    prepare.add_argument("--root", required=True)
    prepare.add_argument("--request", required=True)
    for command in ("make-collection-config", "finalize"):
        item = subparsers.add_parser(command)
        item.add_argument("--policy", required=True)
    args = parser.parse_args()
    if args.command == "prepare-selection":
        result = prepare_replacement_selection(args.root, args.request)
        summary = {
            "status": result["status"],
            "candidate_rank": result["candidate_rank"],
            "removed_pair_id": result["removed_pair_id"],
            "replacement_pair_id": result["replacement_pair_id"],
            "policy_sha256": result["policy_sha256"],
            "replacement_config_sha256": result["replacement_config"]["sha256"],
            "single_replacement_only": True,
            "no_second_candidate": True,
            "test_labels_read": False,
            "test_results_read_or_modified": False,
        }
    elif args.command == "make-collection-config":
        result = make_replacement_collection_config(args.policy)
        summary = result
    else:
        result = finalize_calibration_replacement(args.policy)
        summary = {
            "status": result["status"],
            "finalization_id": result["finalization_id"],
            "removed_pair_id": result["removed_pair_id"],
            "replacement_pair_id": result["replacement_pair_id"],
            "post_replacement_valid_vote_count": result["post_replacement_valid_vote_count"],
            "final_votes_sha256": result["final_votes_sha256"],
            "combined_total_gpu_hours": result["cost"]["combined_total_gpu_hours"],
            "downstream_rule": result["downstream_rule"],
        }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
