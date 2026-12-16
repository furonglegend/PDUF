"""Evaluate audited offline development allocation labels against isolated human references."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from budgeted_pref.allocation_evaluation import evaluate_development_allocations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/97/fr/human-synthetic-ext")
    parser.add_argument(
        "--experiment-id",
        choices=("development512", "development512_improvement1", "development512_improvement2"),
        default="development512",
    )
    parser.add_argument("--validation-report", default="")
    parser.add_argument("--generated-configs", default="")
    parser.add_argument("--human-labels", default="")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    root = Path(args.root)
    allocation_dir = root / "artifacts/g1/allocations" / args.experiment_id
    validation_path = Path(args.validation_report) if args.validation_report else allocation_dir / "offline_allocation_validation.json"
    configs_path = Path(args.generated_configs) if args.generated_configs else allocation_dir / "generated_configs.json"
    labels_path = Path(args.human_labels) if args.human_labels else (
        root / "artifacts/prepared/g1/helpsteer3_development512/historical_human_labels.jsonl"
    )
    output_path = Path(args.output) if args.output else allocation_dir / "allocation_label_evaluation.json"
    result = evaluate_development_allocations(
        validation_path, configs_path, labels_path, output_path,
    )
    print(json.dumps({
        "status": result["status"],
        "primary_run_count": len(result["completed_primary_run_ids"]),
        "oracle_diagnostic_run_count": sum(
            group["run_count"] for group in result["oracle_diagnostic_groups"]
        ),
        "output_path": str(output_path),
    }, indent=2))


if __name__ == "__main__":
    main()
