#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from budgeted_pref.test512_repair import (
    merge_test512_repair,
    prepare_test512_repair,
    run_test512_repair,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare, run, or merge the frozen one-shot test512 vote repair")
    parser.add_argument("command", choices=("prepare", "run", "merge"))
    parser.add_argument("--root", default="/home/fr/human-synthetic-ext-rebuild")
    parser.add_argument("--request", default="code/configs/rebuild/repair_test512_vote.helpsteer3.json")
    parser.add_argument("--policy", default="artifacts/vote_collection/helpsteer3_test512_repair/repair_policy.json")
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare_test512_repair(args.root, args.request)
    elif args.command == "run":
        result = run_test512_repair(args.policy)
    else:
        result = merge_test512_repair(args.policy)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
