"""Run one frozen test512 online allocation after the confirmation gate."""

from __future__ import annotations

import argparse
import json

from budgeted_pref import RANDOM_STRONG_CAP2_METHOD, RANDOM_STRONG_VOTE_METHOD
from budgeted_pref.test512_online import TEST512_FORMAL_SEEDS, run_test512_online


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/97/fr/human-synthetic-ext")
    parser.add_argument("--seed", required=True, type=int, choices=TEST512_FORMAL_SEEDS)
    parser.add_argument(
        "--only", required=True, dest="method",
        choices=(RANDOM_STRONG_CAP2_METHOD, RANDOM_STRONG_VOTE_METHOD),
    )
    parser.add_argument("--budget-id", required=True, choices=("0.5B0", "1B0"))
    parser.add_argument("--allow-online-test512", action="store_true")
    args = parser.parse_args()
    result = run_test512_online(
        args.root, seed=args.seed, method=args.method, budget_id=args.budget_id,
        allow_online_test512=args.allow_online_test512,
    )
    print(json.dumps({
        "status": result["status"],
        "invocation_status": result["invocation_status"],
        "experiment_id": result["experiment_id"],
        "completed_run_count": result["completed_run_count"],
        "expected_run_count": result["expected_run_count"],
        "test_labels_read": result["test_labels_read"],
    }, indent=2))


if __name__ == "__main__":
    main()
