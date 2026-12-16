"""Run and action-audit test512 offline replays without reading test labels."""

from __future__ import annotations

import argparse
import json

from budgeted_pref.test512_confirmation import run_test512_confirmation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/97/fr/human-synthetic-ext")
    args = parser.parse_args()
    result = run_test512_confirmation(args.root)
    print(json.dumps({
        "status": result["status"],
        "experiment_id": result["experiment_id"],
        "confirmation_status": result["confirmation_status"],
        "completed_run_count": result["completed_run_count"],
        "test_labels_read": result["test_labels_read"],
    }, indent=2))


if __name__ == "__main__":
    main()
