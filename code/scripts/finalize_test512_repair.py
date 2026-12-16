#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from budgeted_pref.test512_finalization import finalize_test512_repair


def main() -> None:
    parser = argparse.ArgumentParser(description="Finalize complete measured costs for the frozen test512 repair")
    parser.add_argument(
        "--policy",
        default="artifacts/vote_collection/helpsteer3_test512_repair/repair_policy.json",
    )
    args = parser.parse_args()
    result = finalize_test512_repair(args.policy)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
