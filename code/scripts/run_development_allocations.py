"""Run and independently audit prepared offline development allocations."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from budgeted_pref.allocation import run_allocation
from budgeted_pref.allocation_action_audit import audit_offline_actions
from budgeted_pref.allocation_evaluation import generated_allocation_run_id
from budgeted_pref.io_utils import read_json, sha256_file, write_json
from budgeted_pref.online_allocation import run_online_allocation


def _copy_online_engine_config(original: dict) -> dict:
    """Freeze real engine parameters from development collection, never its votes."""
    config_path = original.get("vote_collection_config_path")
    if not config_path:
        raise ValueError("Online execution requires vote_collection_config_path from preparation")
    collection = read_json(config_path)
    configured_hash = original.get("vote_collection_config_sha256")
    actual_hash = sha256_file(config_path)
    if configured_hash not in {None, actual_hash}:
        raise ValueError("Development vote-collection config hash does not match preparation")
    if "pairs_path" not in collection or "pairs_path" not in original:
        raise ValueError("Collection and allocation configs must identify their pairs")
    if sha256_file(collection["pairs_path"]) != sha256_file(original["pairs_path"]):
        raise ValueError("Development vote-collection pairs do not match allocation pairs")
    online = dict(original)
    for field in (
        "task", "seed", "sampling", "max_model_len", "gpu_memory_utilization",
        "chat_template_kwargs",
    ):
        if field not in collection:
            raise ValueError(f"Development vote-collection config is missing {field}")
        online[field] = collection[field]
    original_judges = original.get("judges", {})
    collection_judges = collection.get("judges", {})
    if set(original_judges) != set(collection_judges) or not collection_judges:
        raise ValueError("Collection and allocation judge IDs must match")
    online["judges"] = {}
    for judge_id in sorted(original_judges):
        engine_fields = {}
        for field in ("model", "revision", "tensor_parallel_size"):
            if field not in collection_judges[judge_id]:
                raise ValueError(f"Collection judge {judge_id} is missing {field}")
            engine_fields[field] = collection_judges[judge_id][field]
        online["judges"][judge_id] = {**original_judges[judge_id], **engine_fields}
    online["vote_collection_config_path"] = str(Path(config_path).resolve())
    online["vote_collection_config_sha256"] = actual_hash
    return online


def _apply_online_lineage(
    online: dict, run: dict, input_tokens: str, input_tokens_manifest: str,
) -> dict:
    """Apply only prepare-frozen online lineage; never inherit offline budget fields."""
    required = (
        "online_cost_model_path", "online_cost_model_sha256", "online_cost_model_scope",
        "online_budget", "online_b0_gpu_hours", "online_b0_name",
        "online_budget_fingerprint", "online_input_tokens_path",
        "online_input_tokens_sha256", "online_input_tokens_manifest_path",
        "online_input_tokens_manifest_sha256",
    )
    for field in required:
        if field not in run or online.get(field) != run[field]:
            raise ValueError(f"Prepared config and manifest online lineage mismatch: {field}")
    model_path = Path(online["online_cost_model_path"])
    if sha256_file(model_path) != online["online_cost_model_sha256"]:
        raise ValueError("Prepared online cost-model hash does not match its frozen file")
    token_path = Path(input_tokens).resolve()
    token_manifest_path = Path(input_tokens_manifest).resolve()
    if (
        token_path != Path(online["online_input_tokens_path"]).resolve()
        or token_manifest_path != Path(online["online_input_tokens_manifest_path"]).resolve()
        or sha256_file(token_path) != online["online_input_tokens_sha256"]
        or sha256_file(token_manifest_path) != online["online_input_tokens_manifest_sha256"]
    ):
        raise ValueError("Online token inputs must exactly match the paths and hashes frozen by prepare")
    budget = float(online["online_budget"])
    b0 = float(online["online_b0_gpu_hours"])
    if not math.isfinite(budget) or budget <= 0 or not math.isfinite(b0) or b0 <= 0:
        raise ValueError("Prepared online budget and B0 must be finite and positive")
    online.update({
        "cost_model_path": str(model_path),
        "cost_model_sha256": online["online_cost_model_sha256"],
        "cost_model_scope": online["online_cost_model_scope"],
        "budget": budget,
        "b0_gpu_hours": b0,
        "b0_name": online["online_b0_name"],
        "b0_measurement_scope": online["online_cost_model_scope"],
        "budget_fingerprint": online["online_budget_fingerprint"],
        "input_tokens_path": str(token_path),
        "input_tokens_manifest_path": str(token_manifest_path),
        "input_tokens_manifest_sha256": online["online_input_tokens_manifest_sha256"],
    })
    online["run_metadata"] = {
        **online.get("run_metadata", {}),
        "budget": budget,
        "b0_gpu_hours": b0,
        "b0_name": online["online_b0_name"],
        "budget_fingerprint": online["online_budget_fingerprint"],
        "cost_model_sha256": online["online_cost_model_sha256"],
        "cost_model_scope": online["online_cost_model_scope"],
        "input_tokens_sha256": online["online_input_tokens_sha256"],
        "input_tokens_manifest_sha256": online["online_input_tokens_manifest_sha256"],
    }
    return online


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/97/fr/human-synthetic-ext")
    parser.add_argument(
        "--experiment-id",
        choices=("development512", "development512_improvement1", "development512_improvement2"),
        default="development512",
    )
    parser.add_argument("--only", default="", help="Comma-separated method names")
    parser.add_argument("--budget-id", default="", help="Run only this prepared budget variant")
    parser.add_argument("--cost-mode", default="", help="Run only this frozen cost mode")
    parser.add_argument("--information-weight-mode", default="", help="Run only this frozen weight mode")
    parser.add_argument("--execution-mode", choices=("offline_replay", "online"), default="offline_replay")
    parser.add_argument("--input-tokens", default="", help="Known pair/judge/order input-token JSONL for online mode")
    parser.add_argument("--input-tokens-manifest", default="", help="Frozen manifest binding token rows, pairs, collection, and tokenizers")
    parser.add_argument("--allow-online-development", action="store_true", help="Explicitly permit real development judge calls")
    args = parser.parse_args()
    if args.execution_mode == "online" and (
        not args.allow_online_development or not args.input_tokens or not args.input_tokens_manifest
        or not args.only or not args.budget_id or args.cost_mode != "non_oracle_calibrated"
        or not args.information_weight_mode
    ):
        raise ValueError(
            "Online mode requires --allow-online-development, --input-tokens, "
            "--input-tokens-manifest, --only, --budget-id, --information-weight-mode, "
            "and --cost-mode non_oracle_calibrated"
        )
    root = Path(args.root)
    allocation_dir = root / "artifacts/g1/allocations" / args.experiment_id
    manifest_path = allocation_dir / "generated_configs.json"
    manifest = read_json(manifest_path)
    if manifest.get("status") != "prepared_offline_replay":
        raise ValueError("Prepared offline allocation manifest is required")
    selected = {value for value in args.only.split(",") if value}
    online = args.execution_mode == "online"
    output_path = allocation_dir / (
        "online_development_validation.json" if online else "offline_allocation_validation.json"
    )

    def stable_run_id(run: dict) -> str:
        return generated_allocation_run_id(run, args.execution_mode)

    # Only primary runs gate the shortlist. Non-oracle and oracle diagnostics
    # are tracked separately and never enter its denominator.
    expected_runs = [
        run for run in manifest["runs"]
        if run["cost_mode"] == "non_oracle_calibrated"
        and run.get("screening_role", "primary_development_screening") == "primary_development_screening"
    ]
    diagnostic_expected_runs = [
        run for run in manifest["runs"]
        if run["cost_mode"] == "non_oracle_calibrated"
        and run.get("screening_role") == "offline_diagnostic_only"
    ]
    expected_ids = [stable_run_id(run) for run in expected_runs]
    diagnostic_expected_ids = [stable_run_id(run) for run in diagnostic_expected_runs]
    selected_runs = []
    for run in manifest["runs"]:
        if selected and run["method"] not in selected:
            continue
        if args.budget_id and run["budget_id"] != args.budget_id:
            continue
        if args.cost_mode and run["cost_mode"] != args.cost_mode:
            continue
        if args.information_weight_mode and run["information_weight_mode"] != args.information_weight_mode:
            continue
        selected_runs.append(run)
    selected_ids = [stable_run_id(run) for run in selected_runs]
    current_manifest_ids = {stable_run_id(run) for run in manifest["runs"]}
    history = {}
    ignored_lineage_run_ids = []
    if output_path.exists():
        previous = read_json(output_path)
        if previous.get("execution_mode") != args.execution_mode:
            raise ValueError("Existing allocation validation report belongs to another execution mode")
        for row in previous.get("runs", []):
            run_id = row.get("run_id")
            if not run_id:
                continue
            if run_id in history or run_id in ignored_lineage_run_ids:
                raise ValueError(f"Existing allocation validation report has duplicate run_id {run_id}")
            if run_id not in current_manifest_ids:
                ignored_lineage_run_ids.append(run_id)
                continue
            history[run_id] = row
    invocation_completed = []
    invocation_error = None

    def write_report(invocation_status: str) -> dict:
        completed_ids = sorted(
            run_id for run_id in expected_ids
            if history.get(run_id, {}).get("validation_status") == "passed"
        )
        failed_ids = sorted(
            run_id for run_id in expected_ids
            if history.get(run_id, {}).get("validation_status") == "failed"
        )
        missing_ids = sorted(set(expected_ids) - set(completed_ids) - set(failed_ids))
        diagnostic_completed_ids = sorted(
            run_id for run_id in diagnostic_expected_ids
            if history.get(run_id, {}).get("validation_status") == "passed"
        )
        diagnostic_failed_ids = sorted(
            run_id for run_id in diagnostic_expected_ids
            if history.get(run_id, {}).get("validation_status") == "failed"
        )
        diagnostic_missing_ids = sorted(
            set(diagnostic_expected_ids) - set(diagnostic_completed_ids) - set(diagnostic_failed_ids)
        )
        if failed_ids:
            shortlist_status = "failed"
        elif expected_ids and not missing_ids:
            shortlist_status = "validated"
        else:
            shortlist_status = "incomplete"
        if shortlist_status == "validated" and invocation_status == "completed":
            status = "completed_online_development_validated" if online else "completed_offline_action_validated"
        elif invocation_status == "failed":
            status = "failed_online_development_validation" if online else "failed_offline_action_validation"
        else:
            status = "completed_online_development_not_validated" if online else "completed_offline_action_not_validated"
        payload = {
            "status": status,
            "invocation_status": invocation_status,
            "shortlist_validation_status": shortlist_status,
            "runs": [history[run_id] for run_id in sorted(history)],
            "expected_run_ids": sorted(expected_ids),
            "completed_run_ids": completed_ids,
            "missing_run_ids": missing_ids,
            "failed_run_ids": failed_ids,
            "expected_run_count": len(expected_ids),
            "completed_run_count": len(completed_ids),
            "missing_run_count": len(missing_ids),
            "expected_diagnostic_run_ids": sorted(diagnostic_expected_ids),
            "completed_diagnostic_run_ids": diagnostic_completed_ids,
            "missing_diagnostic_run_ids": diagnostic_missing_ids,
            "failed_diagnostic_run_ids": diagnostic_failed_ids,
            "invocation_run_ids": selected_ids,
            "invocation_completed_run_ids": list(invocation_completed),
            "ignored_lineage_run_ids": sorted(ignored_lineage_run_ids),
            "execution_mode": args.execution_mode, "online_execution": online,
            "model_quality_evidence": False,
            "warning": (
                "Measured on-demand development execution only; not test-set or downstream quality evidence."
                if online else
                "These are paired controller diagnostics on a prerecorded vote bank, not online savings or downstream quality results."
            ),
        }
        if invocation_error:
            payload["invocation_error"] = invocation_error
        write_json(output_path, payload)
        return payload

    if len(set(expected_ids)) != len(expected_ids):
        invocation_error = "Prepared allocation manifest contains duplicate stable run IDs"
        write_report("failed")
        raise ValueError(invocation_error)
    if not selected_runs:
        invocation_error = "No prepared allocation runs matched the requested filters"
        write_report("failed")
        raise ValueError(invocation_error)

    for run in selected_runs:
        run_id = stable_run_id(run)
        original_config_path = Path(run["config_path"])
        output_dir = Path(run["output_dir"]) / "online" if online else Path(run["output_dir"])
        base_report = {
            "run_id": run_id, "method": run["method"], "budget_id": run["budget_id"],
            "variant_id": run["variant_id"], "config_path": str(original_config_path),
            "output_dir": str(output_dir), "execution_mode": args.execution_mode,
        }
        if online:
            base_report.update({
                "cost_model_sha256": run["online_cost_model_sha256"],
                "cost_model_scope": run["online_cost_model_scope"],
                "budget_fingerprint": run["online_budget_fingerprint"],
                "budget": run["online_budget"],
                "b0_gpu_hours": run["online_b0_gpu_hours"],
                "b0_name": run["online_b0_name"],
            })
        elif run.get("cost_model_sha256") is not None:
            base_report["cost_model_sha256"] = run["cost_model_sha256"]
            for field in ("cost_model_scope", "budget_fingerprint"):
                if run.get(field) is not None:
                    base_report[field] = run[field]
        previous = history.get(run_id)
        if previous and any(previous.get(field) != base_report[field] for field in (
            "method", "budget_id", "variant_id", "config_path", "output_dir",
        ) if field in previous):
            invocation_error = f"Refusing to overwrite a different run with run_id {run_id}"
            write_report("failed")
            raise ValueError(invocation_error)
        summary = None
        audit = None
        try:
            original_config = read_json(original_config_path)
            if online:
                if run["cost_mode"] != "non_oracle_calibrated":
                    raise ValueError("Online development validation rejects oracle cost-mode variants")
                online_config = _copy_online_engine_config(original_config)
                online_config = _apply_online_lineage(
                    online_config, run, args.input_tokens, args.input_tokens_manifest,
                )
                for forbidden in ("votes_path", "collection_manifest_path", "output_dir"):
                    online_config.pop(forbidden, None)
                online_config.update({
                    "split": "development", "online_validation_allowed": True,
                    "run_id": run_id,
                })
                config_path = output_dir / "online_execution_config.json"
                write_json(config_path, online_config)
                run_online_allocation(config_path, output_dir)
                summary_path = output_dir / "allocation_summary.json"
                trace_path = output_dir / "allocation_trace.jsonl"
                ledger_path = output_dir / "cost_ledger.json"
                summary = read_json(summary_path)
                if summary.get("status") != "completed_online":
                    raise ValueError(f"Online run {run_id} did not complete successfully")
                if summary.get("method") != run["method"]:
                    raise ValueError(f"Online run {run_id} summary method does not match preparation")
                report = {
                    **base_report, "status": summary["status"], "validation_status": "passed",
                    "spent": summary["spent"], "revealed_vote_count": summary["revealed_vote_count"],
                    "raw_attempt_count": summary["raw_attempt_count"],
                    "invalid_attempt_count": summary["invalid_attempt_count"],
                    "labels_sha256": sha256_file(output_dir / "labels.jsonl"),
                    "trace_sha256": sha256_file(trace_path),
                    "summary_sha256": sha256_file(summary_path),
                    "cost_ledger_sha256": sha256_file(ledger_path),
                }
            else:
                summary_path = output_dir / "allocation_summary.json"
                trace_path = output_dir / "allocation_trace.jsonl"
                run_allocation(original_config_path, output_dir)
                summary = read_json(summary_path)
                if summary.get("status") != "completed_offline_replay":
                    raise ValueError(f"Offline run {run_id} did not complete successfully")
                if summary.get("method") != run["method"]:
                    raise ValueError(f"Offline run {run_id} summary method does not match preparation")
                audit = audit_offline_actions(original_config_path, summary_path, trace_path)
                audit_path = output_dir / "action_audit.json"
                write_json(audit_path, audit)
                if audit.get("status") != "passed":
                    raise ValueError(f"Offline run {run_id} action audit did not pass")
                report = {
                    **base_report, "status": summary["status"], "action_audit": audit["status"],
                    "validation_status": "passed", "spent": summary["spent"],
                    "revealed_vote_count": summary["revealed_vote_count"],
                    "labels_sha256": sha256_file(output_dir / "labels.jsonl"),
                    "trace_sha256": sha256_file(trace_path),
                    "summary_sha256": sha256_file(summary_path),
                    "action_audit_sha256": sha256_file(audit_path),
                }
            history[run_id] = report
            invocation_completed.append(run_id)
        except Exception as error:
            failure = {
                **base_report, "status": summary.get("status", "failed") if summary else "failed",
                "validation_status": "failed", "error": f"{type(error).__name__}: {error}",
            }
            if audit is not None:
                failure["action_audit"] = audit.get("status")
            history[run_id] = failure
            invocation_error = failure["error"]
            write_report("failed")
            raise
    report = write_report("completed")
    print(json.dumps({
        "status": report["status"], "run_count": len(invocation_completed),
        "shortlist_validation_status": report["shortlist_validation_status"],
    }, indent=2))


if __name__ == "__main__":
    main()
