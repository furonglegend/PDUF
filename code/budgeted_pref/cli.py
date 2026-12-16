"""Command-line entry points; all experimental inputs come from JSON configs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .allocation import run_allocation
from .calibration import evaluate_calibrator_file, fit_calibrator_file
from .data import audit_pairs
from .io_utils import read_json
from .matrix import build_matrix
from .plotting import plot_cost_quality, plot_reliability
from .prepare import prepare_data, write_engineering_smoke_labels
from .remote import render_remote_commands
from .results import summarize_results
from .vote_collection import collect_votes
from .votes import validate_vote_file


def _print(value) -> None:
    if isinstance(value, list):
        value = {"count": len(value)}
    elif isinstance(value, dict):
        value = {k: v for k, v in value.items() if k in {"status", "rows_read", "valid_rows", "vote_count", "raw_vote_count", "valid_vote_count", "invalid_vote_count", "valid_panel_ready", "measured_total_gpu_hours", "spent", "remaining_budget", "method", "pair_count", "training_pair_count", "evaluation_pair_count", "pair_overlap_count", "evaluation_split"}}
    print(json.dumps(value, indent=2, sort_keys=True))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="budgeted-pref")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("audit-data", "validate-votes", "fit-calibrator", "evaluate-calibrator", "allocate", "matrix", "summarize", "plot", "reliability", "g1"):
        item = sub.add_parser(name)
        item.add_argument("config", help="JSON configuration")
        item.add_argument("--output", help="Override configured output directory")
    for name in ("prepare-data", "smoke-labels", "collect-votes"):
        item = sub.add_parser(name)
        item.add_argument("config", help="JSON configuration")
    remote = sub.add_parser("remote-plan")
    remote.add_argument("config")
    remote.add_argument("--output", required=True)
    remote.add_argument("--execute", action="store_true", help="Actually run SSH commands; default is plan only")
    args = parser.parse_args(argv)

    if args.command == "allocate":
        _print(run_allocation(args.config, args.output or read_json(args.config)["output_dir"]))
        return
    if args.command == "matrix":
        _print(build_matrix(args.config, args.output or read_json(args.config)["output_dir"]))
        return
    if args.command == "g1":
        from .g1 import run_g1_analysis
        _print(run_g1_analysis(args.config, args.output or read_json(args.config)["output_dir"]))
        return
    if args.command == "remote-plan":
        _print(render_remote_commands(args.config, args.output, args.execute))
        return
    if args.command == "prepare-data":
        _print(prepare_data(args.config))
        return
    if args.command == "smoke-labels":
        _print(write_engineering_smoke_labels(args.config))
        return
    if args.command == "collect-votes":
        _print(collect_votes(args.config))
        return
    config = read_json(args.config)
    if args.command == "audit-data":
        _print(audit_pairs(config["input_path"], args.output or config["output_dir"], config.get("metadata")))
    elif args.command == "validate-votes":
        _print(validate_vote_file(config["input_path"], args.output or config["output_dir"], config.get("require_balanced", True)))
    elif args.command == "fit-calibrator":
        _print(fit_calibrator_file(
            config["votes_path"], config["labels_path"], config["output_path"],
            config.get("method", "logistic"), config.get("min_pairs", 20),
            config.get("history_vote_counts", (2, 4, 8)), config.get("l2", 1e-3),
        ))
    elif args.command == "evaluate-calibrator":
        _print(evaluate_calibrator_file(config["calibrator_path"], config["votes_path"], config["labels_path"], config["output_path"], config.get("evaluation_split", "development"), config.get("bins", 10)))
    elif args.command == "summarize":
        _print(summarize_results(config["results_path"], config["matrix_path"], args.output or config["output_dir"]))
    elif args.command == "plot":
        _print(plot_cost_quality(config["summary_path"], args.output or config["output_dir"], config.get("cost_field", "total_cost")))
    elif args.command == "reliability":
        _print(plot_reliability(config["calibrator_path"], args.output or config["output_dir"]))


if __name__ == "__main__":
    main()
