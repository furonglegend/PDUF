"""Create a deterministic group-isolated panel from one existing split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from budgeted_pref.io_utils import read_jsonl, sha256_file, write_json
from budgeted_pref.prepare import deterministic_slices, write_pair_set


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--split", required=True, choices=("calibration", "development", "test"))
    args = parser.parse_args()
    pairs = list(read_jsonl(args.pairs))
    labels = {row["pair_id"]: row for row in read_jsonl(args.labels)}
    if len(labels) != len(pairs) or set(labels) != {row["pair_id"] for row in pairs}:
        raise ValueError("Labels must cover exactly the input split")
    selected = deterministic_slices(pairs, args.seed, {"panel": args.count})["panel"]
    output = Path(args.output)
    paths = write_pair_set(output, f"helpsteer3_{args.split}_{args.count}", selected, labels=True)
    metadata = {
        "status": "planned_panel",
        "source_split": args.split,
        "source_pairs": str(Path(args.pairs).resolve()),
        "source_pairs_sha256": sha256_file(args.pairs),
        "source_labels_sha256": sha256_file(args.labels),
        "pair_count": len(selected),
        "group_count": len({row["group_id"] for row in selected}),
        "selection_seed": args.seed,
        "selection_rule": "deterministic_slices/grouped-slice/v1",
        "outputs": {name: {"path": path, "sha256": sha256_file(path)} for name, path in paths.items()},
    }
    write_json(output / "panel_manifest.json", metadata)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
