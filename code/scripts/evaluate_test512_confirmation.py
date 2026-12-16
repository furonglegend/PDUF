"""Apply the pre-frozen test512 confirmation rule after complete validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from budgeted_pref.test512_confirmation import evaluate_test512_confirmation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/97/fr/human-synthetic-ext")
    parser.add_argument("--human-labels", default="")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    result = evaluate_test512_confirmation(
        args.root,
        human_labels_path=args.human_labels or None,
        output_path=Path(args.output) if args.output else None,
    )
    print(json.dumps({
        "status": result["status"],
        "experiment_id": result["experiment_id"],
        "point_estimate_replicated": result["point_estimate_replicated"],
        "point_estimate_replication_status": result["point_estimate_replication_status"],
        "test_labels_read": result["test_labels_read"],
    }, indent=2))


if __name__ == "__main__":
    main()
