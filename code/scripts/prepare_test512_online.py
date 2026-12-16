"""Pre-freeze test512 online tokens, B0, and twelve configs without test labels."""

from __future__ import annotations

import argparse
import json

from budgeted_pref.test512_online import prepare_test512_online


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/97/fr/human-synthetic-ext")
    args = parser.parse_args()
    result = prepare_test512_online(args.root)
    print(json.dumps({
        "status": result["status"],
        "experiment_id": result["experiment_id"],
        "b0_gpu_hours": result["b0_gpu_hours"],
        "run_count": len(result["runs"]),
        "formal_seeds": result["formal_seeds"],
        "test_labels_read": result["test_labels_read"],
    }, indent=2))


if __name__ == "__main__":
    main()
