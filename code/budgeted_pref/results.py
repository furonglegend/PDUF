"""Validate real runs and aggregate only over common paired seeds.

Formal-freeze completed records additionally reauthenticate every frozen file,
adapter-only SFT bundle and deterministic identity. Incomplete formal matrices
are reported as incomplete with all partial means and paired conclusions
suppressed; legacy partial common-seed behavior is unchanged.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .cost_ledger import validate_run_ledger
from .io_utils import read_json, read_jsonl, sha256_file, write_csv, write_json
from .matrix import (
    FORMAL_EVIDENCE_REFERENCE_FIELDS,
    FORMAL_FREEZE_MODE,
    FORMAL_LINEAGE_FIELDS,
    FORMAL_RESULT_IDENTITY_FIELDS,
    FORMAL_SEEDS,
    formal_run_id,
    formal_shared_sft_id,
    validate_formal_freeze_artifacts,
    validate_formal_matrix,
)

MATRIX_FIELDS = {
    "run_id", "task", "model", "budget_id", "seed", "method",
    "budget", "cost_unit", "training_token_budget",
}
IDENTITY_FIELDS = (
    "task", "model", "budget_id", "seed", "method", "budget", "cost_unit",
    "training_token_budget", "dpo_beta", "active_dpo_lambda",
)
MEASURED_FIELDS = ("win_rate", "allocation_cost", "judging_cost", "total_cost", "training_tokens")
TRAINING_EVIDENCE_FIELDS = (
    "candidate_pair_ids_sha256", "epoch_pair_order_sha256", "training_response_tokens_per_epoch",
)
PAIRED_TRAINING_FIELDS = ("training_tokens", *TRAINING_EVIDENCE_FIELDS)
FORMAL_EXPLICIT_RESULT_FIELDS = (
    "run_id", "status", *IDENTITY_FIELDS, *FORMAL_RESULT_IDENTITY_FIELDS,
    *MEASURED_FIELDS, *TRAINING_EVIDENCE_FIELDS, *FORMAL_EVIDENCE_REFERENCE_FIELDS,
    "cost_ledger_path", "cost_ledger_sha256",
)


def _load_matrix(matrix_path: str | Path) -> list[dict[str, Any]]:
    rows = list(read_jsonl(matrix_path))
    seen = set()
    for line, row in enumerate(rows, 1):
        missing = MATRIX_FIELDS - set(row)
        if missing:
            raise ValueError(f"Matrix line {line} lacks required fields {sorted(missing)}")
        if row["run_id"] in seen:
            raise ValueError(f"Duplicate matrix run_id {row['run_id']}")
        seen.add(row["run_id"])
        for field in ("budget", "training_token_budget"):
            value = float(row[field])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Matrix run {row['run_id']} has invalid {field}")
    if any(row.get("matrix_mode") == FORMAL_FREEZE_MODE for row in rows):
        validate_formal_matrix(rows)
    return rows


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _validate_completed_training_evidence(record: dict[str, Any]) -> None:
    run_id = record["run_id"]
    for field in TRAINING_EVIDENCE_FIELDS:
        if field not in record:
            raise ValueError(f"Completed run {run_id} lacks {field}")
    if not _is_sha256(record["candidate_pair_ids_sha256"]):
        raise ValueError(f"Completed run {run_id} has invalid candidate_pair_ids_sha256")
    epoch_hashes = record["epoch_pair_order_sha256"]
    epoch_tokens = record["training_response_tokens_per_epoch"]
    if (
        not isinstance(epoch_hashes, list) or not epoch_hashes
        or any(not _is_sha256(value) for value in epoch_hashes)
    ):
        raise ValueError(f"Completed run {run_id} has invalid epoch_pair_order_sha256")
    if (
        not isinstance(epoch_tokens, list) or len(epoch_tokens) != len(epoch_hashes)
        or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in epoch_tokens)
    ):
        raise ValueError(f"Completed run {run_id} has invalid training_response_tokens_per_epoch")
    if sum(epoch_tokens) != record["training_tokens"]:
        raise ValueError(f"Completed run {run_id} training_tokens does not equal per-epoch response tokens")


def _read_formal_reference(reference: Any, label: str) -> dict[str, Any]:
    if (
        not isinstance(reference, dict) or set(reference) != {"path", "sha256"}
        or not isinstance(reference.get("path"), str) or not _is_sha256(reference.get("sha256"))
    ):
        raise ValueError(f"Formal freeze {label} requires exactly an actual path and SHA256")
    path = Path(reference["path"])
    if not path.is_absolute() or path.resolve() != path:
        raise ValueError(f"Formal freeze {label} path must be absolute and resolved")
    if sha256_file(path) != reference["sha256"]:
        raise ValueError(f"Formal freeze {label} SHA256 does not match the actual file")
    return read_json(path)


def _expect_formal_identity(
    payload: dict[str, Any], planned: dict[str, Any], label: str, *, method_field: str = "method",
) -> None:
    for field in ("run_id", "task", "model", "budget_id", method_field):
        expected = planned["method"] if field == method_field else planned[field]
        if payload.get(field) != expected:
            raise ValueError(f"Formal freeze {label} has mismatched {field}")
    if type(payload.get("seed")) is not int or payload["seed"] != int(planned["seed"]):
        raise ValueError(f"Formal freeze {label} has mismatched seed")


def _pair_ids_sha256(pair_ids: list[str]) -> str:
    payload = json.dumps(pair_ids, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _formal_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Formal freeze {label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Formal freeze {label} must be a finite number")
    return result


def _formal_reference(planned: dict[str, Any], prefix: str) -> dict[str, str]:
    return {"path": planned[f"{prefix}_path"], "sha256": planned[f"{prefix}_sha256"]}


def _validate_formal_result_evidence(
    row: dict[str, Any], planned: dict[str, Any], ledger: dict[str, Any],
) -> None:
    """Authenticate formal measurements from files, never from row assertions alone."""
    run_id = planned["run_id"]
    if row["shared_sft_id"] != formal_shared_sft_id(row) or row["run_id"] != formal_run_id(row):
        raise ValueError(f"Formal completed run {run_id} identity does not match its authenticated lineage")
    artifacts = {
        field: _read_formal_reference(row[field], field)
        for field in FORMAL_EVIDENCE_REFERENCE_FIELDS
    }
    sources = ledger.get("sources")
    if not isinstance(sources, dict):
        raise ValueError(f"Formal completed run {run_id} ledger lacks sources")
    for field in ("training_metrics", "allocation_summary", "final_evaluation"):
        if field not in sources:
            raise ValueError(f"Formal completed run {run_id} ledger lacks {field} source")
        _read_formal_reference(sources[field], f"ledger {field}")
    if sources["training_metrics"] != row["training_metrics"]:
        raise ValueError(f"Formal completed run {run_id} training_metrics source differs from its result reference")
    if sources["final_evaluation"] != row["final_evaluation"]:
        raise ValueError(f"Formal completed run {run_id} final_evaluation source differs from its result reference")

    metrics = artifacts["training_metrics"]
    _expect_formal_identity(metrics, planned, "training_metrics", method_field="matrix_method")
    if (
        metrics.get("schema_version", 1) != 1 or metrics.get("status") != "completed"
        or metrics.get("method") != "soft_label_dpo"
        or metrics.get("beta") != planned["dpo_beta"]
        or metrics.get("active_dpo_lambda") != planned["active_dpo_lambda"]
        or metrics.get("lora_random_state") != int(planned["seed"])
        or metrics.get("cost_unit") != planned["cost_unit"]
    ):
        raise ValueError(f"Formal completed run {run_id} training_metrics schema or training identity mismatch")
    for field in ("candidate_pool_manifest", "shared_sft_manifest", "shared_sft_metadata"):
        if metrics.get(field) != _formal_reference(planned, field):
            raise ValueError(f"Formal completed run {run_id} training_metrics {field} lineage mismatch")
    initialization = metrics.get("model_initialization")
    if (
        metrics.get("shared_sft_adapter") != planned["shared_sft_adapter_path"]
        or metrics.get("sft_adapter_sha256") != planned["shared_sft_adapter_sha256"]
        or not isinstance(initialization, dict)
        or initialization.get("adapter_metadata_path") != planned["shared_sft_metadata_path"]
        or initialization.get("sft_adapter_sha256") != planned["shared_sft_adapter_sha256"]
    ):
        raise ValueError(f"Formal completed run {run_id} training_metrics shared SFT/adapter mismatch")
    for field in ("candidate_pair_manifest", "epoch_pair_order_manifest"):
        if metrics.get(field) != row[field]:
            raise ValueError(f"Formal completed run {run_id} training_metrics {field} reference mismatch")

    candidate = artifacts["candidate_pair_manifest"]
    _expect_formal_identity(candidate, planned, "candidate_pair_manifest")
    candidate_ids = candidate.get("candidate_pair_ids")
    if (
        candidate.get("schema_version") != 1 or candidate.get("status") != "completed"
        or candidate.get("manifest_type") != "soft_dpo_candidate_pair_ids"
        or not isinstance(candidate_ids, list) or not candidate_ids
        or any(not isinstance(pair_id, str) or not pair_id for pair_id in candidate_ids)
        or len(set(candidate_ids)) != len(candidate_ids)
    ):
        raise ValueError(f"Formal completed run {run_id} has an invalid candidate pair-ID manifest")
    candidate_hash = _pair_ids_sha256(candidate_ids)
    if candidate.get("candidate_pair_ids_sha256") != candidate_hash:
        raise ValueError(f"Formal completed run {run_id} candidate pair-ID hash does not recompute")

    epochs = artifacts["epoch_pair_order_manifest"]
    _expect_formal_identity(epochs, planned, "epoch_pair_order_manifest")
    epoch_rows = epochs.get("epochs")
    if (
        epochs.get("schema_version") != 1 or epochs.get("status") != "completed"
        or epochs.get("manifest_type") != "soft_dpo_epoch_pair_orders"
        or epochs.get("candidate_pair_ids_sha256") != candidate_hash
        or not isinstance(epoch_rows, list) or not epoch_rows
    ):
        raise ValueError(f"Formal completed run {run_id} has an invalid epoch pair-order manifest")
    epoch_hashes, epoch_tokens = [], []
    for index, epoch in enumerate(epoch_rows, 1):
        order = epoch.get("pair_ids") if isinstance(epoch, dict) else None
        tokens = epoch.get("training_response_tokens") if isinstance(epoch, dict) else None
        if (
            not isinstance(order, list)
            or any(not isinstance(pair_id, str) or not pair_id for pair_id in order)
            or sorted(order) != sorted(candidate_ids)
            or type(tokens) is not int or tokens < 0 or epoch.get("epoch") != index
        ):
            raise ValueError(f"Formal completed run {run_id} has invalid epoch {index} pair order or tokens")
        order_hash = _pair_ids_sha256(order)
        if epoch.get("epoch_pair_order_sha256") != order_hash:
            raise ValueError(f"Formal completed run {run_id} epoch {index} pair-order hash does not recompute")
        epoch_hashes.append(order_hash)
        epoch_tokens.append(tokens)
    if (
        epochs.get("epoch_pair_order_sha256") != epoch_hashes
        or epochs.get("training_response_tokens_per_epoch") != epoch_tokens
    ):
        raise ValueError(f"Formal completed run {run_id} epoch manifest summaries do not recompute")
    training_tokens = sum(epoch_tokens)
    recomputed_evidence = {
        "candidate_pair_ids_sha256": candidate_hash,
        "epoch_pair_order_sha256": epoch_hashes,
        "training_response_tokens_per_epoch": epoch_tokens,
    }
    for field, actual in recomputed_evidence.items():
        if row[field] != actual or metrics.get(field) != actual:
            raise ValueError(f"Formal completed run {run_id} {field} does not match its pair manifests")
    if (
        type(row["training_tokens"]) is not int or row["training_tokens"] != training_tokens
        or type(metrics.get("training_tokens")) is not int
        or metrics["training_tokens"] != training_tokens
        or metrics.get("training_response_tokens") != training_tokens
        or metrics.get("unique_pairs") != len(candidate_ids)
        or metrics.get("pair_forward_count") != sum(len(epoch["pair_ids"]) for epoch in epoch_rows)
    ):
        raise ValueError(f"Formal completed run {run_id} training_tokens do not recompute from epoch manifests")

    allocation = _read_formal_reference(sources["allocation_summary"], "allocation_summary")
    allocation_ledger = allocation.get("cost_ledger")
    if (
        allocation.get("schema_version") != 1 or allocation.get("status") != "completed_online"
        or allocation.get("execution_mode") != "online"
        or allocation.get("run_id") != run_id or allocation.get("method") != planned["method"]
        or allocation.get("cost_unit") != planned["cost_unit"]
        or allocation.get("budget") != planned["budget"]
        or not isinstance(allocation_ledger, dict)
        or allocation_ledger.get("run_id") != run_id
        or allocation_ledger.get("method") != planned["method"]
        or allocation_ledger.get("execution_mode") != "online"
        or allocation_ledger.get("run_metadata", {}).get("seed") != int(planned["seed"])
        or allocation_ledger.get("run_metadata", {}).get("model") != planned["model"]
    ):
        raise ValueError(f"Formal completed run {run_id} allocation summary identity mismatch")
    allocation_cost = _formal_number(
        allocation_ledger.get("totals", {}).get("allocation_cost"), "allocation summary cost",
    )
    allocation_spent = _formal_number(allocation.get("spent"), "allocation summary spent")
    if (
        not math.isclose(allocation_cost, ledger["totals"]["allocation_cost"], rel_tol=1e-9, abs_tol=1e-9)
        or not math.isclose(allocation_spent, ledger["totals"]["allocation_cost"], rel_tol=1e-9, abs_tol=1e-9)
    ):
        raise ValueError(f"Formal completed run {run_id} allocation cost does not reconcile")

    evaluation = artifacts["final_evaluation"]
    _expect_formal_identity(evaluation, planned, "final_evaluation")
    outcomes = evaluation.get("pair_outcomes")
    if (
        evaluation.get("schema_version") != 1 or evaluation.get("status") != "completed"
        or evaluation.get("execution_mode") != "online"
        or evaluation.get("cost_unit") != planned["cost_unit"]
        or evaluation.get("evaluation_manifest") != _formal_reference(planned, "evaluation_manifest")
        or not isinstance(outcomes, list) or not outcomes
    ):
        raise ValueError(f"Formal completed run {run_id} final evaluation schema or lineage mismatch")
    if evaluation.get("protocol") == "independent_gpt_oss_pairwise_v1":
        # Keep legacy/generic formal fixtures unchanged; the independent protocol
        # additionally authenticates its 2048-pair evidence and trained adapter.
        from .formal_gpt_oss_evaluation import validate_final_evaluation

        validate_final_evaluation(evaluation)
        expected_sft = {
            "path": planned["shared_sft_adapter_path"],
            "sha256": planned["shared_sft_adapter_sha256"],
        }
        if evaluation.get("shared_sft_adapter") != expected_sft:
            raise ValueError(f"Formal completed run {run_id} GPT-OSS shared SFT adapter differs from the matrix")
        if evaluation.get("trained_response_generation", {}).get("dpo_adapter") != metrics.get("dpo_adapter"):
            raise ValueError(f"Formal completed run {run_id} GPT-OSS DPO adapter differs from training metrics")
        if evaluation.get("matrix_seed") != int(planned["seed"]):
            raise ValueError(f"Formal completed run {run_id} GPT-OSS matrix seed differs from the matrix")
        expected_sft_metadata = _formal_reference(planned, "shared_sft_metadata")
        response_costs = {name: [] for name in ("model_load_gpu_hours", "generation_gpu_hours", "model_unload_gpu_hours")}
        for side in ("trained", "base"):
            source_field = f"{side}_response_generation"
            evidence_reference = evaluation.get(f"{source_field}_evidence")
            if sources.get(source_field) != evidence_reference:
                raise ValueError(f"Formal completed run {run_id} lacks the hashed {source_field} source")
            evidence = _read_formal_reference(evidence_reference, source_field)
            if evidence.get("training_metrics") != row["training_metrics"]:
                raise ValueError(f"Formal completed run {run_id} response generation training metrics differ")
            if evidence.get("shared_sft_metadata") != expected_sft_metadata:
                raise ValueError(f"Formal completed run {run_id} response generation SFT metadata differs")
            for cost_field in response_costs:
                response_costs[cost_field].append(_formal_number(
                    evidence.get("generation_costs", {}).get(cost_field), f"{source_field} {cost_field}",
                ))
        component_fields = {
            "model_load_gpu_hours": "response_model_loading",
            "generation_gpu_hours": "response_generation",
            "model_unload_gpu_hours": "response_model_unloading",
        }
        response_total = 0.0
        for cost_field, component_field in component_fields.items():
            measured = math.fsum(response_costs[cost_field])
            response_total += measured
            if not math.isclose(ledger["components"].get(component_field, -1), measured, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"Formal completed run {run_id} response-generation {cost_field} does not reconcile")
        if not math.isclose(
            _formal_number(ledger["totals"].get("response_generation_cost"), "response generation total"),
            response_total, rel_tol=1e-9, abs_tol=1e-9,
        ):
            raise ValueError(f"Formal completed run {run_id} response-generation total does not reconcile")
    outcome_values, judging_costs = [], []
    seen_pairs = set()
    for outcome in outcomes:
        if not isinstance(outcome, dict):
            raise ValueError(f"Formal completed run {run_id} has an invalid final pair outcome")
        pair_id = outcome.get("pair_id")
        value = outcome.get("outcome")
        cost = outcome.get("judging_cost")
        if (
            not isinstance(pair_id, str) or not pair_id or pair_id in seen_pairs
            or isinstance(value, bool) or not isinstance(value, (int, float)) or value not in {0, 0.5, 1}
            or isinstance(cost, bool) or not isinstance(cost, (int, float))
            or not math.isfinite(float(cost)) or cost < 0
        ):
            raise ValueError(f"Formal completed run {run_id} has an invalid final pair outcome")
        seen_pairs.add(pair_id)
        outcome_values.append(float(value))
        judging_costs.append(float(cost))
    win_rate = math.fsum(outcome_values) / len(outcome_values)
    judging_cost = math.fsum(judging_costs)
    reported_win_rate = _formal_number(evaluation.get("win_rate"), "final evaluation win_rate")
    reported_judging_cost = _formal_number(
        evaluation.get("measured_final_judging_gpu_hours"), "final evaluation judging cost",
    )
    row_win_rate = _formal_number(row["win_rate"], "result win_rate")
    if (
        evaluation.get("pair_count") != len(outcomes)
        or not math.isclose(reported_win_rate, win_rate, rel_tol=1e-9, abs_tol=1e-12)
        or not math.isclose(reported_judging_cost, judging_cost, rel_tol=1e-9, abs_tol=1e-12)
        or not math.isclose(row_win_rate, win_rate, rel_tol=1e-9, abs_tol=1e-12)
        or not math.isclose(ledger["components"]["final_judging"], judging_cost, rel_tol=1e-9, abs_tol=1e-9)
    ):
        raise ValueError(f"Formal completed run {run_id} win_rate or final judging cost does not recompute")


def load_run_records(results_path: str | Path, matrix_path: str | Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    matrix_rows = _load_matrix(matrix_path)
    matrix = {row["run_id"]: row for row in matrix_rows}
    records, seen = [], set()
    statuses = Counter()
    for line, row in enumerate(read_jsonl(results_path), 1):
        run_id = row.get("run_id")
        if run_id not in matrix:
            raise ValueError(f"Unknown run_id at results line {line}: {run_id}")
        if run_id in seen:
            raise ValueError(f"Duplicate result for {run_id}")
        seen.add(run_id)
        planned = matrix[run_id]
        for field in IDENTITY_FIELDS:
            if field in row and row[field] != planned.get(field):
                raise ValueError(f"Run {run_id} changed planned field {field}")
        status = row.get("status", "pending")
        statuses[status] += 1
        if status != "completed":
            continue
        record = {**planned, **row}
        formal = planned.get("matrix_mode") == FORMAL_FREEZE_MODE
        if formal:
            for field in FORMAL_EXPLICIT_RESULT_FIELDS:
                if field not in row:
                    raise ValueError(f"Formal completed run {run_id} lacks explicit {field}")
            for field in (*IDENTITY_FIELDS, *FORMAL_RESULT_IDENTITY_FIELDS):
                if row[field] != planned.get(field):
                    raise ValueError(f"Formal completed run {run_id} changed {field}")
            if "cost_ledger" in row:
                raise ValueError(f"Formal completed run {run_id} requires an external hashed cost ledger")
            ledger_path = Path(row["cost_ledger_path"])
            if not ledger_path.is_absolute() or ledger_path.resolve() != ledger_path:
                raise ValueError(f"Formal completed run {run_id} cost ledger path must be absolute and resolved")
            if not _is_sha256(row["cost_ledger_sha256"]):
                raise ValueError(f"Formal completed run {run_id} lacks a valid cost ledger SHA256")
            validate_formal_freeze_artifacts(record)
        ledger = row.get("cost_ledger")
        if ledger is None and row.get("cost_ledger_path"):
            ledger = read_json(row["cost_ledger_path"])
            ledger_hash = sha256_file(row["cost_ledger_path"])
            if row.get("cost_ledger_sha256") not in {None, ledger_hash}:
                raise ValueError(f"Run {run_id} cost ledger hash does not match its result record")
            record["cost_ledger_sha256"] = ledger_hash
        if ledger is None:
            raise ValueError(f"Completed run {run_id} lacks a run-level cost ledger")
        ledger_totals = validate_run_ledger(
            ledger, expected_run_id=str(run_id), expected_method=planned["method"],
            expected_cost_unit=planned["cost_unit"],
        )
        if ledger.get("execution_mode") != "online":
            raise ValueError(f"Completed run {run_id} requires measured online execution; offline replay is not an online result")
        if ledger["components"]["dpo_training"] <= 0 or ledger["components"]["final_judging"] <= 0:
            raise ValueError(f"Completed run {run_id} lacks measured DPO training or final judging cost")
        record["cost_ledger"] = ledger
        for field in ("allocation_cost", "judging_cost", "total_cost"):
            if field in record and not math.isclose(float(record[field]), ledger_totals[field], rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"Run {run_id} {field} does not match its cost ledger")
            record[field] = ledger_totals[field]
        for field in ("win_rate", "training_tokens", *("allocation_cost", "judging_cost", "total_cost")):
            if field not in record:
                raise ValueError(f"Completed run {run_id} lacks {field}")
            record[field] = float(record[field])
            if not math.isfinite(record[field]):
                raise ValueError(f"Run {run_id} has nonfinite {field}")
        if not 0 <= record["win_rate"] <= 1:
            raise ValueError(f"Run {run_id} win_rate must be in [0, 1]")
        if any(record[field] < 0 for field in MEASURED_FIELDS[1:]):
            raise ValueError(f"Run {run_id} has negative cost or token count")
        _validate_completed_training_evidence(record)
        if formal:
            _validate_formal_result_evidence(row, planned, ledger)
        if record["allocation_cost"] > float(planned["budget"]) + 1e-12:
            raise ValueError(f"Run {run_id} allocation_cost exceeds planned budget")
        if record["training_tokens"] > float(planned["training_token_budget"]) + 1e-12:
            raise ValueError(f"Run {run_id} training_tokens exceeds training_token_budget")
        if record["total_cost"] + 1e-12 < record["judging_cost"] + record["allocation_cost"]:
            raise ValueError(f"Run {run_id} total_cost omits allocation or judging cost")
        if record["cost_unit"] != planned["cost_unit"]:
            raise ValueError(f"Run {run_id} changed cost_unit relative to its planned budget")
        records.append(record)
    return records, dict(statuses)


def _cell(row: dict[str, Any]) -> tuple:
    return row["task"], row["model"], row["budget_id"], row["cost_unit"]


def _method_cell(row: dict[str, Any]) -> tuple:
    return (*_cell(row), row["method"])


def _validate_paired_training_evidence(
    paired_records: list[dict[str, Any]], *, formal: bool = False,
) -> None:
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in paired_records:
        groups[(*_cell(row), int(row["seed"]))].append(row)
    fields = PAIRED_TRAINING_FIELDS
    if formal:
        fields = (
            *fields, "shared_sft_adapter_sha256", "evaluation_manifest_sha256",
        )
    for key, rows in groups.items():
        reference = rows[0]
        for row in rows[1:]:
            for field in fields:
                if row[field] != reference[field]:
                    raise ValueError(
                        f"Common-seed paired cell {key} has inconsistent {field} across methods"
                    )


def summarize_results(results_path: str | Path, matrix_path: str | Path, output_dir: str | Path) -> list[dict[str, Any]]:
    records, statuses = load_run_records(results_path, matrix_path)
    matrix = _load_matrix(matrix_path)
    formal = bool(matrix) and matrix[0].get("matrix_mode") == FORMAL_FREEZE_MODE
    planned_cells: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    completed_cells: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in matrix:
        planned_cells[_method_cell(row)].append(row)
    for row in records:
        completed_cells[_method_cell(row)].append(row)

    comparison_methods: dict[tuple, set[str]] = defaultdict(set)
    for row in matrix:
        comparison_methods[_cell(row)].add(row["method"])
    common_seeds: dict[tuple, set[int]] = {}
    for cell, methods in comparison_methods.items():
        seed_sets = [
            {int(row["seed"]) for row in completed_cells.get((*cell, method), [])}
            for method in sorted(methods)
        ]
        common_seeds[cell] = set.intersection(*seed_sets) if seed_sets else set()

    coverage = []
    for key in sorted(planned_cells):
        cell, method = key[:-1], key[-1]
        planned_seeds = {int(row["seed"]) for row in planned_cells[key]}
        completed_seeds = {int(row["seed"]) for row in completed_cells.get(key, [])}
        common = common_seeds[cell]
        missing = sorted(planned_seeds - completed_seeds)
        coverage.append({
            "task": cell[0], "model": cell[1], "budget_id": cell[2], "cost_unit": cell[3], "method": method,
            "planned_seeds": ";".join(map(str, sorted(planned_seeds))),
            "completed_seeds": ";".join(map(str, sorted(completed_seeds))),
            "common_seeds": ";".join(map(str, sorted(common))),
            "excluded_noncommon_seeds": ";".join(map(str, sorted(completed_seeds - common))),
            "missing_seeds": ";".join(map(str, missing)),
            "missing_run_ids": ";".join(sorted(row["run_id"] for row in planned_cells[key] if int(row["seed"]) in missing)),
            "status": "complete" if not missing else "missing_matrix_cells",
        })
    missing_coverage = [row for row in coverage if row["status"] != "complete"]
    matrix_complete = not missing_coverage
    if formal:
        matrix_complete = matrix_complete and {
            int(row["seed"]) for row in matrix
        } == set(FORMAL_SEEDS)

    paired_records = [row for row in records if int(row["seed"]) in common_seeds[_cell(row)]]
    # Formal cells must agree across every completed method, even when the
    # overall matrix is incomplete and no paired formal summary is permitted.
    _validate_paired_training_evidence(records if formal else paired_records, formal=formal)
    suppress_formal_partial = formal and not matrix_complete
    if suppress_formal_partial:
        paired_records = []
    summary = []
    for key in ([] if suppress_formal_partial else sorted(planned_cells)):
        cell, method = key[:-1], key[-1]
        seeds = sorted(common_seeds[cell])
        if not seeds:
            continue
        rows = [row for row in completed_cells.get(key, []) if int(row["seed"]) in seeds]
        task, model, budget_id, unit = cell
        planned_seeds = {int(row["seed"]) for row in planned_cells[key]}
        item = {
            "task": task, "model": model, "budget_id": budget_id, "method": method, "cost_unit": unit,
            "n_seeds": len(seeds), "n_planned_seeds": len(planned_seeds), "paired_common_seeds": True,
            "seeds": ";".join(map(str, seeds)), "matrix_complete": matrix_complete,
            "comparison_status": "complete_paired" if matrix_complete else "partial_common_seed_intersection",
        }
        for field in MEASURED_FIELDS:
            values = np.asarray([row[field] for row in rows], dtype=float)
            item[f"{field}_mean"] = float(values.mean())
            item[f"{field}_std"] = float(values.std(ddof=1)) if len(values) > 1 else None
            item[f"{field}_min"] = float(values.min())
            item[f"{field}_max"] = float(values.max())
        item["run_ids"] = ";".join(sorted(row["run_id"] for row in rows))
        summary.append(item)

    output_dir = Path(output_dir)
    fields = [
        "task", "model", "budget_id", "method", "cost_unit", "n_seeds", "n_planned_seeds",
        "paired_common_seeds", "seeds", "matrix_complete", "comparison_status",
    ]
    fields += [f"{metric}_{stat}" for metric in MEASURED_FIELDS for stat in ("mean", "std", "min", "max")]
    fields.append("run_ids")
    write_csv(output_dir / "summary.csv", summary, fields)
    paired_fields = [
        "task", "model", "budget_id", "cost_unit", "seed", "method", "run_id",
        *MEASURED_FIELDS, *TRAINING_EVIDENCE_FIELDS,
    ]
    if formal:
        paired_fields += [
            "matrix_mode", "shared_sft_id", "active_dpo_lambda", *FORMAL_LINEAGE_FIELDS,
            *FORMAL_EVIDENCE_REFERENCE_FIELDS, "cost_ledger_path", "cost_ledger_sha256",
        ]
    write_csv(output_dir / "paired_results.csv", sorted(
        paired_records, key=lambda row: (*_cell(row), int(row["seed"]), row["method"])
    ), paired_fields)
    write_csv(output_dir / "matrix_coverage.csv", coverage)
    metadata = {
        "completed_result_count": len(records), "paired_result_count": len(paired_records),
        "observed_statuses": statuses, "planned_run_count": len(matrix),
        "summary_row_count": len(summary), "matrix_complete": matrix_complete,
        "missing_matrix_cell_count": len(missing_coverage),
        "aggregation_rule": "Per task/model/budget, intersect completed seeds across every planned method before calculating any mean.",
        "paired_results_grain": "task/model/budget/cost_unit/seed/method",
        "budget_rule": "0 <= allocation_cost <= planned budget; all cost fields are read from or exactly match the validated run ledger.",
        "cost_ledger_rule": "Completed records require online execution, positive measured DPO/final-judging costs, explicit controller pricing, and total_cost equal to all itemized components including common-cost amortization.",
        "training_token_rule": "Completed: 0 <= training_tokens == sum(training_response_tokens_per_epoch) <= training_token_budget.",
        "paired_training_rule": "Within each common-seed task/model/budget/cost-unit cell, methods require exactly equal training_tokens, candidate_pair_ids_sha256, epoch_pair_order_sha256, and training_response_tokens_per_epoch; labels_sha256 is not a pairing field.",
        "training_evidence_fields": list(TRAINING_EVIDENCE_FIELDS),
        "note": "Only common-seed completed records are summarized; missing cells are explicitly marked. Offline replay is never accepted as measured online execution.",
    }
    if formal:
        metadata.update({
            "matrix_mode": FORMAL_FREEZE_MODE,
            "formal_seeds": list(FORMAL_SEEDS),
            "comparison_status": "complete_paired" if matrix_complete else "incomplete",
            "partial_means_suppressed": suppress_formal_partial,
            "resolved_matrix_config_path": matrix[0]["resolved_matrix_config_path"],
            "resolved_matrix_config_sha256": matrix[0]["resolved_matrix_config_sha256"],
            "evaluation_manifest_path": matrix[0]["evaluation_manifest_path"],
            "evaluation_manifest_sha256": matrix[0]["evaluation_manifest_sha256"],
            "formal_evidence_reference_fields": list(FORMAL_EVIDENCE_REFERENCE_FIELDS),
            "formal_evidence_rule": "Recompute pair hashes, epoch tokens, run identity, win rate and stage costs from hashed training, pair-order, allocation, evaluation and external ledger files; row assertions alone are not evidence.",
            "formal_paired_rule": "complete_paired requires the full resolved matrix, every method, and exactly seeds 13/37/101; otherwise no means or paired formal records are emitted.",
        })
    write_json(output_dir / "summary_metadata.json", metadata)
    if missing_coverage:
        write_json(output_dir / "missing_matrix_cells.json", {"count": len(missing_coverage), "cells": missing_coverage})
    if not records:
        write_json(output_dir / "missing_inputs.json", {"reason": "No completed real run records; no research figures may be generated."})
    elif suppress_formal_partial:
        write_json(output_dir / "missing_inputs.json", {
            "reason": "Formal freeze matrix is incomplete; partial means and paired formal conclusions are suppressed.",
        })
    return summary
