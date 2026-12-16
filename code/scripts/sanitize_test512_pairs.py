"""Create the deterministic test512 unlabeled copy without reading historical labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from budgeted_pref.test512_confirmation import sanitize_test512_pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/97/fr/human-synthetic-ext")
    args = parser.parse_args()
    result = sanitize_test512_pairs(args.root)
    print(json.dumps({
        "status": result["status"],
        "experiment_id": result["experiment_id"],
        "row_count": result["row_count"],
        "removed_human_label_count": result["removed_human_label_count"],
        "removed_fields": result["removed_fields"],
        "source_pairs_sha256": result["source_pairs_sha256"],
        "output_pairs_sha256": result["output_pairs_sha256"],
        "output_canonical_content_sha256": result["output_canonical_content_sha256"],
        "historical_human_labels_read": result["historical_human_labels_read"],
        "label_values_recorded": result["label_values_recorded"],
    }, indent=2))


if __name__ == "__main__":
    main()
