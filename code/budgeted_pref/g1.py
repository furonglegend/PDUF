"""Independent G1 evidence: calibration, local proxies, and measured costs."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .calibration import calibration_metrics, load_calibrators
from .cost_ledger import validate_run_ledger
from .history_calibration import build_history_states
from .io_utils import read_json, read_jsonl, sha256_file, write_json
from .risk import sharp_acquisition, update_risk
from .votes import load_votes, validate_complete_panel

G1_SCHEMA_VERSION = 1
PROXY_METHODS = (
    "uncertainty", "sensitivity_only", "sharp_adapted", "w_sharp_adapted",
    "active_dpo_strong_vote_adapted", "update_risk", "projected_static_update_risk",
)


def true_soft_label_gradient_error(q: float, y: int, sensitivity: float) -> float:
    """(y-q)^2 * ||grad_LoRA DPO_logit||^2 for the actual soft-label target."""
    q, sensitivity = float(q), float(sensitivity)
    if y not in (0, 1) or not math.isfinite(q) or not 0 <= q <= 1:
        raise ValueError("G1 error requires y in {0,1} and q in [0,1]")
    if not math.isfinite(sensitivity) or sensitivity < 0:
        raise ValueError("G1 sensitivity must be finite and nonnegative")
    return (y - q) ** 2 * sensitivity ** 2


def predicted_local_risk(q: float, sensitivity: float) -> float:
    return update_risk(q, sensitivity)


def _average_ranks(values: list[float]) -> np.ndarray:
    order = sorted(range(len(values)), key=lambda index: (values[index], index))
    ranks = np.empty(len(values), dtype=float)
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and values[order[end]] == values[order[position]]:
            end += 1
        average = (position + 1 + end) / 2.0
        for index in order[position:end]:
            ranks[index] = average
        position = end
    return ranks


def spearman_correlation(scores: dict[str, float], errors: dict[str, float]) -> float | None:
    if set(scores) != set(errors) or not scores:
        raise ValueError("Spearman inputs require identical nonempty pair sets")
    pairs = sorted(scores)
    score_values = [float(scores[pair]) for pair in pairs]
    error_values = [float(errors[pair]) for pair in pairs]
    if len(set(score_values)) < 2 or len(set(error_values)) < 2:
        return None
    score_ranks = _average_ranks(score_values)
    error_ranks = _average_ranks(error_values)
    return float(np.corrcoef(score_ranks, error_ranks)[0, 1])


def top_decile_metrics(scores: dict[str, float], errors: dict[str, float]) -> dict[str, Any]:
    """Select exactly ceil(N/10), with deterministic pair-id tie breaking."""
    if set(scores) != set(errors) or not scores:
        raise ValueError("Top-decile inputs require identical nonempty pair sets")
    if any(not math.isfinite(float(value)) for value in [*scores.values(), *errors.values()]):
        raise ValueError("Top-decile scores and errors must be finite")
    count = len(scores)
    k = max(1, math.ceil(count * 0.1))
    proxy_top = sorted(scores, key=lambda pair: (-float(scores[pair]), pair))[:k]
    error_top = set(sorted(errors, key=lambda pair: (-float(errors[pair]), pair))[:k])
    total_error = sum(float(value) for value in errors.values())
    return {
        "pair_count": count,
        "top_decile_count": k,
        "selected_pair_ids": proxy_top,
        "error_top_decile_pair_ids": sorted(error_top),
        "top_decile_total_error_capture_rate": (
            sum(float(errors[pair]) for pair in proxy_top) / total_error if total_error > 0 else None
        ),
        "top_decile_overlap_rate": len(set(proxy_top) & error_top) / k,
        "spearman_correlation": spearman_correlation(scores, errors),
    }


def _json_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_labels(path: str | Path) -> dict[str, int]:
    labels = {}
    for row in read_jsonl(path):
        pair_id = str(row["pair_id"])
        label = row["human_label"]
        if pair_id in labels or label not in (0, 1):
            raise ValueError("G1 labels require unique pair_id and human_label 0/1")
        labels[pair_id] = int(label)
    if not labels:
        raise ValueError("G1 requires nonempty real historical human labels")
    return labels


def _group_votes(votes: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped = defaultdict(list)
    for vote in votes:
        grouped[vote["pair_id"]].append(vote)
    return dict(grouped)


def _validate_evaluation(
    spec: dict[str, Any],
    votes_path: str | Path,
    labels_path: str | Path,
    split: str,
) -> tuple[dict[str, Any], set[str]]:
    evaluation_path = spec.get("evaluation_path")
    calibrator_path = spec.get("calibrator_path")
    if not evaluation_path or not calibrator_path:
        raise ValueError("Nonidentity G1 calibration requires evaluation_path and calibrator_path")
    evaluation = read_json(evaluation_path)
    if (
        evaluation.get("status") != "completed"
        or evaluation.get("evaluation_split") != split
        or evaluation.get("pair_ids_disjoint") is not True
        or evaluation.get("pair_overlap_count") != 0
    ):
        raise ValueError(f"G1 evaluation for {spec['name']} is not a completed disjoint {split} evaluation")
    if evaluation.get("evaluation_votes_sha256") != sha256_file(votes_path):
        raise ValueError("G1 evaluation vote hash does not match analysis votes")
    if evaluation.get("evaluation_labels_sha256") != sha256_file(labels_path):
        raise ValueError("G1 evaluation label hash does not match analysis labels")
    if evaluation.get("calibrator_sha256") != sha256_file(calibrator_path):
        raise ValueError("G1 evaluation calibrator hash does not match analysis calibrator")
    pair_ids = evaluation.get("evaluation_pair_ids")
    if not isinstance(pair_ids, list) or not pair_ids or len(set(pair_ids)) != len(pair_ids):
        raise ValueError("G1 evaluation lacks a valid evaluation_pair_ids manifest")
    return evaluation, set(pair_ids)


def _calibration_evidence(
    config: dict[str, Any],
    votes: list[dict[str, Any]],
    labels: dict[str, int],
    votes_path: str | Path,
    labels_path: str | Path,
) -> tuple[dict[str, Any], dict[str, dict[str, float]], dict[str, dict[str, dict[str, Any]]]]:
    calibration = config.get("calibration")
    specs = calibration.get("methods") if isinstance(calibration, dict) else None
    if not isinstance(specs, list) or not specs:
        raise ValueError("G1 calibration.methods must be a nonempty list")
    names = [spec.get("name") for spec in specs]
    if len(set(names)) != len(names) or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("G1 calibration method names must be unique nonempty strings")
    kinds = {spec.get("type") for spec in specs}
    if not {"identity", "per_judge", "history"} <= kinds:
        raise ValueError("G1 calibration requires identity, per_judge, and history methods")
    split = config.get("split")
    if split not in {"development", "test"}:
        raise ValueError("G1 split must be development or test")
    bins = int(config.get("bins", 10))
    if bins <= 0:
        raise ValueError("G1 bins must be positive")
    grouped = _group_votes(votes)
    labeled_vote_pairs = set(labels) & set(grouped)
    method_pairs = {}
    evaluations = {}
    for spec in specs:
        available = set(labeled_vote_pairs)
        if spec["type"] != "identity":
            evaluation, evaluation_pairs = _validate_evaluation(spec, votes_path, labels_path, split)
            evaluations[spec["name"]] = evaluation
            available &= evaluation_pairs
        method_pairs[spec["name"]] = available
    common_pairs = set.intersection(*method_pairs.values())
    if not common_pairs:
        raise ValueError("G1 calibration methods have no common unseen pairs")
    common_pairs = set(sorted(common_pairs))

    panel = [vote for vote in votes if vote["pair_id"] in common_pairs]
    if {vote["judge_id"] for vote in panel} != {"cheap", "strong"}:
        raise ValueError("G1 static analysis requires exactly cheap/strong judges")
    audit = validate_complete_panel(panel, common_pairs, {"cheap", "strong"})
    if audit["votes_per_pair_judge"] != 8:
        raise ValueError("G1 static analysis requires exactly 8 balanced votes per pair/judge")
    full_votes_by_pair = {
        pair: sorted(grouped[pair], key=lambda vote: vote["vote_id"])
        for pair in sorted(common_pairs)
    }
    full_vote_ids_by_pair = {
        pair: [vote["vote_id"] for vote in pair_votes]
        for pair, pair_votes in full_votes_by_pair.items()
    }
    common_vote_ids_hash = _json_hash(full_vote_ids_by_pair)
    states_by_pair = {
        pair: {state["state_id"]: state for state in build_history_states(panel, pair, (2, 4, 8))}
        for pair in sorted(common_pairs)
    }

    predictions: dict[str, dict[str, float]] = {}
    method_reports = []
    method_vote_id_hashes = {}
    input_hashes = {}
    for spec in specs:
        name, kind = spec["name"], spec["type"]
        calibrators = None
        if kind != "identity":
            calibrator_path = spec["calibrator_path"]
            calibrator_payload = read_json(calibrator_path)
            actual_kind = "history" if calibrator_payload.get("calibrator_type") == "history_aware_joint_logistic" else "per_judge"
            if actual_kind != kind:
                raise ValueError(f"G1 method {name} declares {kind} but its calibrator is {actual_kind}")
            calibrators = load_calibrators(calibrator_path)
            input_hashes[f"{name}_calibrator"] = sha256_file(calibrator_path)
            input_hashes[f"{name}_evaluation"] = sha256_file(spec["evaluation_path"])
        values = {}
        method_vote_ids = {}
        for pair in sorted(common_pairs):
            pair_votes = full_votes_by_pair[pair]
            method_vote_ids[pair] = [vote["vote_id"] for vote in pair_votes]
            if kind == "identity":
                values[pair] = sum(vote["canonical_choice"] == "A" for vote in pair_votes) / len(pair_votes)
            else:
                values[pair] = calibrators.predict(pair, pair_votes)
        method_vote_ids_hash = _json_hash(method_vote_ids)
        if method_vote_ids != full_vote_ids_by_pair or method_vote_ids_hash != common_vote_ids_hash:
            raise RuntimeError(f"G1 method {name} did not consume the common full_n16 vote IDs")
        method_vote_id_hashes[name] = method_vote_ids_hash
        predictions[name] = values
        y = [labels[pair] for pair in sorted(common_pairs)]
        q = [values[pair] for pair in sorted(common_pairs)]
        report = {
            "name": name, "type": kind,
            "input_pair_count": len(method_pairs[name]),
            "common_pair_count": len(common_pairs),
            "excluded_pair_ids": sorted(method_pairs[name] - common_pairs),
            "evaluation_state_id": "full_n16",
            "judge_vote_counts": {"cheap": 8, "strong": 8},
            "common_input_vote_ids_sha256": method_vote_ids_hash,
            "common_pair_metrics": calibration_metrics(q, y, bins=bins),
            "predictions": [{"pair_id": pair, "q": values[pair], "y": labels[pair]} for pair in sorted(common_pairs)],
        }
        if name in evaluations:
            report["source_evaluation_metrics"] = evaluations[name]["evaluation_metrics"]
            report["source_evaluation_metrics_scope"] = "Source-manifest diagnostic only; may contain other vote states and is never used as a main full_n16 comparison metric."
        method_reports.append(report)
    if set(method_vote_id_hashes.values()) != {common_vote_ids_hash}:
        raise RuntimeError("G1 calibration methods have inconsistent common input vote IDs")
    evidence = {
        "status": "completed", "split": split,
        "common_pair_count": len(common_pairs),
        "common_pair_ids": sorted(common_pairs),
        "common_pair_ids_sha256": _json_hash(sorted(common_pairs)),
        "comparison_state": {
            "state_id": "full_n16", "judge_vote_counts": {"cheap": 8, "strong": 8},
            "votes_per_pair": 16, "same_vote_ids_for_every_method": True,
        },
        "common_full_n16_vote_ids_by_pair": full_vote_ids_by_pair,
        "common_full_n16_vote_ids_sha256": common_vote_ids_hash,
        "method_common_input_vote_ids_sha256": method_vote_id_hashes,
        "pair_intersection_rule": "Intersect labeled vote pairs with every nonidentity evaluation_pair_ids manifest; recompute every method on identical full_n16 votes (8 cheap + 8 strong) from that intersection.",
        "methods": method_reports,
        "input_hashes": {
            "votes": sha256_file(votes_path), "labels": sha256_file(labels_path), **input_hashes,
        },
    }
    return evidence, predictions, states_by_pair


def _score_bins(
    scores: dict[str, float],
    rows: list[dict[str, Any]],
    risk_field: str = "predicted_local_risk",
) -> list[dict[str, Any]]:
    by_pair = {row["pair_id"]: row for row in rows}
    ordered = sorted(scores, key=lambda pair: (-scores[pair], pair))
    bins = []
    for index, indices in enumerate(np.array_split(np.arange(len(ordered)), min(10, len(ordered)))):
        pairs = [ordered[int(position)] for position in indices]
        selected = [by_pair[pair] for pair in pairs]
        bins.append({
            "bin": index, "count": len(pairs), "pair_ids": pairs,
            "score_min": min(scores[pair] for pair in pairs),
            "score_max": max(scores[pair] for pair in pairs),
            "score_mean": float(np.mean([scores[pair] for pair in pairs])),
            "true_error_sum": sum(row["true_soft_label_gradient_error"] for row in selected),
            "true_error_mean": float(np.mean([row["true_soft_label_gradient_error"] for row in selected])),
            "predicted_local_risk_mean": float(np.mean([row["predicted_local_risk"] for row in selected])),
            "score_risk_input_field": risk_field,
            "score_risk_mean": float(np.mean([row[risk_field] for row in selected])),
        })
    return bins


def _proxy_evidence(
    config: dict[str, Any],
    common_pair_ids: list[str],
    predictions: dict[str, dict[str, float]],
    labels: dict[str, int],
) -> dict[str, Any]:
    proxy = config.get("proxy", {})
    sensitivity_path = proxy.get("sensitivities_path")
    summary_path = proxy.get("sensitivity_summary_path")
    pairs_path = proxy.get("pairs_path")
    calibration_method = proxy.get("calibration_method")
    if not sensitivity_path or not summary_path or not pairs_path or calibration_method not in predictions:
        raise ValueError(
            "G1 proxy requires sensitivities_path, sensitivity_summary_path, pairs_path, "
            "and an available calibration_method"
        )
    summary = read_json(summary_path)
    if summary.get("status") != "completed" or summary.get("mode") not in {"exact", "projected"}:
        raise ValueError("G1 sensitivity summary must certify completed exact or projected extraction")
    if summary.get("records_sha256") != sha256_file(sensitivity_path):
        raise ValueError("G1 sensitivity records do not match their extraction summary")
    if summary.get("pairs_sha256") != sha256_file(pairs_path):
        raise ValueError("G1 sensitivity pairs do not match their extraction summary")
    if summary.get("cost_unit") != "gpu_hour":
        raise ValueError("G1 sensitivity summary must use measured GPU-hour costs")
    sensitivity_rows = {}
    for row in read_jsonl(sensitivity_path):
        pair = str(row["pair_id"])
        if pair in sensitivity_rows:
            raise ValueError(f"Duplicate sensitivity pair {pair}")
        if row.get("mode") != summary["mode"]:
            raise ValueError(f"G1 sensitivity mode mismatch for {pair}")
        if summary["mode"] == "projected" and (
            row.get("projection_dim") != summary.get("projection_dim")
            or row.get("projection_seed") != summary.get("projection_seed")
        ):
            raise ValueError(f"G1 projection provenance mismatch for {pair}")
        sensitivity_rows[pair] = row
    if summary.get("pair_count") != len(sensitivity_rows):
        raise ValueError("G1 sensitivity summary pair count does not match its records")
    missing = sorted(set(common_pair_ids) - set(sensitivity_rows))
    if missing:
        raise ValueError(f"G1 sensitivity is missing common pairs: {missing}")
    rows = []
    for pair in common_pair_ids:
        record = sensitivity_rows[pair]
        exact_sensitivity = float(record.get("exact_norm", "nan"))
        dpo_logit = float(record.get("dpo_logit", "nan"))
        if not math.isfinite(exact_sensitivity) or exact_sensitivity < 0 or not math.isfinite(dpo_logit):
            raise ValueError(f"G1 pair {pair} lacks finite exact_norm and dpo_logit")
        has_projection = record.get("mode") == "projected" or record.get("projection") is not None
        projected_raw = record.get("sensitivity") if has_projection else None
        projected_sensitivity = None if projected_raw is None else float(projected_raw)
        if projected_sensitivity is not None and (
            not math.isfinite(projected_sensitivity) or projected_sensitivity < 0
        ):
            raise ValueError(f"G1 pair {pair} lacks a finite nonnegative projected sensitivity")
        q = predictions[calibration_method][pair]
        y = labels[pair]
        exact_risk = predicted_local_risk(q, exact_sensitivity)
        deployment_risk = (
            None if projected_sensitivity is None else predicted_local_risk(q, projected_sensitivity)
        )
        rows.append({
            "pair_id": pair, "q": q, "y": y,
            "sensitivity": exact_sensitivity if projected_sensitivity is None else projected_sensitivity,
            "sensitivity_basis": "exact_only" if projected_sensitivity is None else "projected_deployment",
            "exact_norm": exact_sensitivity,
            "exact_sensitivity": exact_sensitivity,
            "projected_sensitivity": projected_sensitivity,
            "dpo_logit": dpo_logit,
            "true_soft_label_gradient_error": true_soft_label_gradient_error(q, y, exact_sensitivity),
            "predicted_local_risk": exact_risk,
            "exact_update_risk": exact_risk,
            "projected_static_update_risk": deployment_risk,
        })
    projected_pair_ids = [row["pair_id"] for row in rows if row["projected_sensitivity"] is not None]
    if projected_pair_ids and len(projected_pair_ids) != len(rows):
        raise ValueError("G1 projected sensitivity must cover either all or none of the common pairs")
    errors = {row["pair_id"]: row["true_soft_label_gradient_error"] for row in rows}
    scores = {
        "uncertainty": {row["pair_id"]: row["q"] * (1 - row["q"]) for row in rows},
        "sensitivity_only": {row["pair_id"]: row["exact_sensitivity"] ** 2 for row in rows},
        "sharp_adapted": {row["pair_id"]: sharp_acquisition(row["dpo_logit"], weighted=False) for row in rows},
        "w_sharp_adapted": {row["pair_id"]: sharp_acquisition(row["dpo_logit"], weighted=True) for row in rows},
        "update_risk": {row["pair_id"]: row["exact_update_risk"] for row in rows},
    }
    if projected_pair_ids:
        scores["projected_static_update_risk"] = {
            row["pair_id"]: row["projected_static_update_risk"] for row in rows
        }
    score_inputs = {
        "uncertainty": "q_only",
        "sensitivity_only": "exact_norm_ideal_static_proxy",
        "sharp_adapted": "dpo_logit",
        "w_sharp_adapted": "dpo_logit",
        "update_risk": "exact_norm_ideal_proxy_not_deployment_score",
        "projected_static_update_risk": "projected_sensitivity_static_proxy_not_action_score",
    }
    methods = {}
    for method, values in scores.items():
        risk_field = "projected_static_update_risk" if method == "projected_static_update_risk" else "predicted_local_risk"
        methods[method] = {
            "status": "completed",
            "score_input": score_inputs[method],
            **top_decile_metrics(values, errors),
            "score_by_pair": values,
            "score_bins": _score_bins(values, rows, risk_field=risk_field),
            "binning_rule": "score_descending_equal_count_up_to_10_pair_id_tie_break",
        }
    methods["active_dpo_strong_vote_adapted"] = {
        "status": "not_applicable_static_initialization",
        "reason": "With unit-norm phi and V=lambda*I, every initial score is 1/sqrt(lambda), independent of the pair. Evaluate ActiveDPO adapted only in dynamic per-vote replay with rank-one V updates.",
        "required_evaluation": "dynamic_per_vote_replay",
    }
    return {
        "status": "completed", "calibration_method": calibration_method,
        "pair_count": len(rows), "pair_ids": common_pair_ids,
        "pair_intersection": {
            "calibration_common_pair_count": len(common_pair_ids),
            "sensitivity_input_pair_count": len(sensitivity_rows),
            "joined_pair_count": len(rows),
            "extra_sensitivity_pair_ids": sorted(set(sensitivity_rows) - set(common_pair_ids)),
            "missing_sensitivity_pair_ids": [],
        },
        "error_definition": "(y-q)^2 * exact_norm^2; exact_norm is the true-error input",
        "exact_norm_scope": "True error and the explicitly labelled ideal exact update_risk proxy; not the projected static score input",
        "predicted_risk_definition": "Legacy alias for exact update_risk: q*(1-q)*exact_norm^2",
        "exact_update_risk_definition": "Ideal static proxy: q*(1-q)*exact_norm^2",
        "projected_static_score_input": "sensitivity, the projected-gradient L2 norm; never exact_norm",
        "projected_static_update_risk_definition": "Static local proxy only: q*(1-q)*sensitivity^2, where sensitivity is the projected-gradient L2 norm; this is not the controller action score",
        "projected_static_update_risk_status": "completed" if projected_pair_ids else "unavailable_projected_sensitivity",
        "pairs": rows, "methods": methods,
        "sensitivity_provenance": {
            "summary_path": str(Path(summary_path).resolve()),
            "summary_sha256": sha256_file(summary_path),
            "pairs_path": str(Path(pairs_path).resolve()),
            "pairs_sha256": sha256_file(pairs_path),
            "mode": summary["mode"],
            "projection_dim": summary.get("projection_dim"),
            "projection_seed": summary.get("projection_seed"),
            "sft_adapter_sha256": summary.get("sft_adapter_sha256"),
            "base_model_revision": summary.get("base_model_revision"),
        },
        "input_hashes": {
            "sensitivities": sha256_file(sensitivity_path),
            "sensitivity_summary": sha256_file(summary_path),
            "sensitivity_pairs": sha256_file(pairs_path),
        },
        "warning": "Local static proxy rankings and correlations are neither action-level controller evidence nor final model-quality evidence; ActiveDPO adapted requires dynamic per-vote replay.",
    }


def _frontier_metrics(q_values: list[float], y_values: list[int], bins: int) -> dict[str, Any]:
    metrics = calibration_metrics(q_values, y_values, bins=bins)
    metrics["hard_label_error"] = float(np.mean([(q >= 0.5) != bool(y) for q, y in zip(q_values, y_values)]))
    metrics["mean_absolute_label_error"] = float(np.mean([abs(q - y) for q, y in zip(q_values, y_values)]))
    return metrics


def _static_frontier(
    calibration: dict[str, Any],
    predictions: dict[str, dict[str, float]],
    states_by_pair: dict[str, dict[str, dict[str, Any]]],
    grouped_votes: dict[str, list[dict[str, Any]]],
    labels: dict[str, int],
    calibrator_specs: list[dict[str, Any]],
    bins: int,
) -> dict[str, Any]:
    pairs = calibration["common_pair_ids"]
    results = []
    for spec in calibrator_specs:
        name, kind = spec["name"], spec["type"]
        calibrators = None if kind == "identity" else load_calibrators(spec["calibrator_path"])
        state_ids = list(next(iter(states_by_pair.values()))) if kind != "per_judge" else ["full_n16"]
        for state_id in state_ids:
            per_pair = []
            for pair in pairs:
                if state_id == "full_n16":
                    state_votes = grouped_votes[pair]
                    judge_counts = {"cheap": 8, "strong": 8}
                else:
                    state = states_by_pair[pair][state_id]
                    state_votes = state["votes"]
                    judge_counts = state["judge_vote_counts"]
                q = predictions[name][pair] if state_id == "full_n16" else (
                    sum(vote["canonical_choice"] == "A" for vote in state_votes) / len(state_votes)
                    if kind == "identity" else calibrators.predict(pair, state_votes)
                )
                per_pair.append({
                    "pair_id": pair, "q": q, "y": labels[pair],
                    "revealed_vote_gpu_hours": sum(float(vote["cost"]) for vote in state_votes),
                })
            results.append({
                "calibration_method": name, "calibrator_type": kind, "state_id": state_id,
                "judge_vote_counts": judge_counts, "pair_count": len(pairs),
                "metrics": _frontier_metrics([row["q"] for row in per_pair], [row["y"] for row in per_pair], bins),
                "total_revealed_vote_gpu_hours": sum(row["revealed_vote_gpu_hours"] for row in per_pair),
                "mean_revealed_vote_gpu_hours": float(np.mean([row["revealed_vote_gpu_hours"] for row in per_pair])),
                "cost_unit": "gpu_hour", "cost_source": "sum of actual revealed vote records; no synthesized votes or costs",
                "pairs": per_pair,
            })
    return {
        "status": "completed", "diagnostic_only": True,
        "state_rule": "2/4/8 cheap-only, strong-only, balanced mixed from complete 8-vote panels",
        "legacy_rule": "Per-judge calibrators are evaluated only on full_n16 (8 cheap + 8 strong), their applicable full-vote state.",
        "main_comparison_rule": "Use calibration.methods full_n16 common-vote metrics for the main comparison; never combine frontier metrics from different states into a main ranking.",
        "frontier": results,
    }


_IDENTITY_ALIASES = {
    "pair": ("pair_ids_sha256", "candidate_pair_ids_sha256", "pairs_sha256", "pair_ids", "pair_id"),
    "model": ("model", "model_id", "model_path", "shared_sft_id"),
    "seed": ("seed",),
    "budget": ("budget", "budget_id"),
    "training_tokens": ("training_tokens", "training_response_tokens"),
    "training_epoch_order": ("epoch_pair_order_sha256",),
    "training_candidate_manifest": ("candidate_pair_ids_sha256",),
}
_ALLOCATION_ONLY_IDENTITY_ALIASES = {
    "budget_scope": ("online_budget_scope", "budget_scope"),
    "judge_config_and_revision": ("judges",),
    "calibrator": ("calibrator_sha256",),
    "cost_model": ("cost_model_sha256",),
    "weight_mode": ("information_weight_mode",),
    "initialization": ("initial_votes_per_pair",),
    "stopping_rule": ("nonpositive_score_action",),
    "residency_policy": ("judge_residency_policy",),
}


def _has_identity_value(value: Any) -> bool:
    return value is not None and value != "" and value != [] and value != {} and value != ()


def _ledger_identity_values(ledger: dict[str, Any]) -> dict[str, Any]:
    metadata = ledger.get("run_metadata", {})
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise ValueError("G1 ledger run_metadata must be an object")
    supported = {
        field
        for aliases in (_IDENTITY_ALIASES, _ALLOCATION_ONLY_IDENTITY_ALIASES)
        for fields in aliases.values() for field in fields
    }
    values = {field: ledger[field] for field in supported if field in ledger and _has_identity_value(ledger[field])}
    for field in supported:
        if field not in metadata or not _has_identity_value(metadata[field]):
            continue
        if field in values and values[field] != metadata[field]:
            raise ValueError(f"G1 ledger has conflicting top-level and run_metadata {field}")
        values[field] = metadata[field]
    return values


def _normalized_identity_value(dimension: str, value: Any) -> Any:
    if dimension == "pair" and isinstance(value, (list, tuple)):
        return sorted(str(item) for item in value)
    return value


def _compare_ledger_identity(uniform: dict[str, Any], method: dict[str, Any]) -> dict[str, Any]:
    uniform_manifest = uniform.get("comparison_manifest") or {}
    method_manifest = method.get("comparison_manifest") or {}
    if not isinstance(uniform_manifest, dict) or not isinstance(method_manifest, dict):
        raise ValueError("G1 comparison_manifest must be an object")
    uniform_allocation_only = uniform_manifest.get("allocation_only") is True
    method_allocation_only = method_manifest.get("allocation_only") is True
    comparison_mode = "allocation_only" if uniform_allocation_only and method_allocation_only else "end_to_end"
    mode_mismatch = uniform_allocation_only != method_allocation_only
    aliases = dict(_IDENTITY_ALIASES)
    if comparison_mode == "allocation_only":
        for training_dimension in ("training_tokens", "training_epoch_order", "training_candidate_manifest"):
            aliases.pop(training_dimension)
        aliases.update(_ALLOCATION_ONLY_IDENTITY_ALIASES)
    uniform_values = _ledger_identity_values(uniform)
    method_values = _ledger_identity_values(method)
    missing = []
    mismatched = []
    compared = {}
    for dimension, fields in aliases.items():
        common_fields = [
            field for field in fields if field in uniform_values and field in method_values
        ]
        if not common_fields:
            missing.append(dimension)
            continue
        compared[dimension] = common_fields
        if any(
            _normalized_identity_value(dimension, uniform_values[field])
            != _normalized_identity_value(dimension, method_values[field])
            for field in common_fields
        ):
            mismatched.append(dimension)
    if mode_mismatch:
        mismatched.append("comparison_mode")
    status = (
        "mismatch" if mismatched else
        "insufficient_metadata" if missing else
        "matched"
    )
    note = (
        "Allocation-only comparison requires matched pair/model/seed/budget plus budget scope, "
        "judge config/revisions, calibrator and cost-model hashes, weight mode, initialization, "
        "stopping rule, and residency policy; training identity is not applicable."
        if comparison_mode == "allocation_only" else
        "Total-cost savings require matched pair, model, seed, budget, actual training tokens, epoch order, and candidate manifest; absent or empty metadata fails closed."
    )
    return {
        "status": status,
        "comparison_mode": comparison_mode,
        "compared_fields": compared,
        "missing_identity_dimensions": missing,
        "mismatched_identity_dimensions": mismatched,
        "cost_unit": "matched",
        "note": note,
    }


def _online_cost_gate(config: dict[str, Any]) -> dict[str, Any]:
    gate = config.get("online_cost_gate")
    if gate is None:
        return {"status": "pending", "reason": "No online uniform/method ledgers supplied; no savings or overhead ratio claimed.", "input_hashes": {}}
    uniform_path = gate.get("uniform_ledger_path")
    method_paths = gate.get("method_ledger_paths")
    if not uniform_path or not isinstance(method_paths, dict) or not method_paths:
        raise ValueError("Configured online_cost_gate requires uniform_ledger_path and nonempty method_ledger_paths")
    check_sources = gate.get("check_sources", True)
    uniform = read_json(uniform_path)
    if uniform.get("execution_mode") != "online":
        raise ValueError("G1 uniform cost baseline requires online execution")
    if uniform.get("cost_unit") != "gpu_hour":
        raise ValueError("G1 uniform cost ledger requires cost_unit=gpu_hour")
    uniform_totals = validate_run_ledger(uniform, check_sources=check_sources)
    uniform_cost = float(uniform["components"]["revealed_judging_votes"])
    if uniform_cost <= 0:
        raise ValueError("G1 uniform revealed judging cost must be positive")
    uniform_allocation = float(uniform_totals["allocation_cost"])
    uniform_total = float(uniform_totals["total_cost"])
    methods = []
    hashes = {"uniform_ledger": sha256_file(uniform_path)}
    for name, path in sorted(method_paths.items()):
        ledger = read_json(path)
        if ledger.get("method") != name:
            raise ValueError(f"G1 method ledger key {name} does not match ledger method {ledger.get('method')}")
        if ledger.get("execution_mode") != "online":
            raise ValueError(f"G1 method {name} cost ledger is not online")
        if ledger.get("cost_unit") != "gpu_hour":
            raise ValueError(f"G1 method {name} cost ledger requires cost_unit=gpu_hour")
        method_totals = validate_run_ledger(ledger, check_sources=check_sources)
        judging = float(ledger["components"]["revealed_judging_votes"])
        controller = float(ledger["components"]["controller"])
        gradient = float(ledger["components"]["gradient_sensitivity"])
        method_allocation = float(method_totals["allocation_cost"])
        method_total = float(method_totals["total_cost"])
        savings = uniform_cost - judging
        net_allocation_savings = uniform_allocation - method_allocation
        net_total_savings = uniform_total - method_total
        net_savings_status = (
            "positive_net_savings"
            if net_allocation_savings > 0 and net_total_savings > 0
            else "no_net_savings"
        )
        identity_check = _compare_ledger_identity(uniform, ledger)
        if net_savings_status == "no_net_savings":
            cost_gate_status = "no_net_savings"
        elif identity_check["status"] == "mismatch":
            cost_gate_status = "identity_mismatch"
        elif identity_check["status"] != "matched":
            cost_gate_status = "identity_check_insufficient"
        else:
            cost_gate_status = "passed"
        methods.append({
            "method": name, "ledger_method": ledger["method"],
            "cost_unit": "gpu_hour",
            "identity_check": identity_check,
            "uniform_revealed_judging_gpu_hours": uniform_cost,
            "revealed_judging_gpu_hours": judging,
            "controller_gpu_hours": controller, "gradient_gpu_hours": gradient,
            "judging_savings_vs_uniform_gpu_hours": savings,
            "judging_savings_ratio_vs_uniform": savings / uniform_cost,
            "uniform_allocation_cost": uniform_allocation,
            "method_allocation_cost": method_allocation,
            "net_allocation_savings": net_allocation_savings,
            "uniform_total_cost": uniform_total,
            "method_total_cost": method_total,
            "net_total_savings": net_total_savings,
            "net_total_savings_ratio_vs_uniform": net_total_savings / uniform_total,
            "net_savings_status": net_savings_status,
            "cost_gate_status": cost_gate_status,
            "method_allocation_components": dict(ledger["components"]),
            "controller_plus_gradient_to_judging_savings_ratio": (controller + gradient) / savings if savings > 0 else None,
            "ratio_note": "The legacy controller+gradient ratio is partial and is not a net-savings decision. Net gates use complete validated allocation_cost and total_cost; partial ratios are null when gross judging savings are nonpositive.",
        })
        hashes[f"{name}_ledger"] = sha256_file(path)
    if any(row["cost_gate_status"] == "no_net_savings" for row in methods):
        status = "no_net_savings"
    elif any(row["cost_gate_status"] == "identity_mismatch" for row in methods):
        status = "identity_mismatch"
    elif any(row["cost_gate_status"] == "identity_check_insufficient" for row in methods):
        status = "identity_check_insufficient"
    else:
        status = "completed"
    return {
        "status": status,
        "evidence_status": "completed",
        "cost_gate_status": "passed" if status == "completed" else status,
        "cost_unit": "gpu_hour",
        "net_savings_rule": "Require both uniform_allocation_cost-method_allocation_cost and uniform_total_cost-method_total_cost to be positive, with matched pair/model/seed/budget metadata.",
        "methods": methods,
        "input_hashes": hashes,
    }


def _plot_g1(output_dir: Path, calibration: dict[str, Any], proxy: dict[str, Any], frontier: dict[str, Any]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    created = []
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    plt.rcParams.update({
        "axes.grid": False, "axes.facecolor": "white", "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    methods = calibration["methods"]
    x = np.arange(len(methods))
    width = 0.25
    for index, metric in enumerate(("brier", "log_loss", "ece")):
        ax.bar(x + (index - 1) * width, [row["common_pair_metrics"][metric] for row in methods], width, label=metric, color=colors[index])
    ax.set_xticks(x, [row["name"] for row in methods], rotation=15, ha="right")
    ax.set_ylabel("Common-pair error")
    ax.legend()
    ax.grid(False)
    for suffix in ("png", "pdf", "svg"):
        path = figure_dir / f"g1_calibration.{suffix}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    created.append(str(figure_dir / "g1_calibration.png"))

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for index, method in enumerate(sorted({row["calibration_method"] for row in frontier["frontier"]})):
        rows = [row for row in frontier["frontier"] if row["calibration_method"] == method]
        ax.scatter([row["mean_revealed_vote_gpu_hours"] for row in rows], [row["metrics"]["brier"] for row in rows], label=method, color=colors[index % len(colors)], s=42)
    ax.set_xlabel("Mean actual revealed-vote GPU hours")
    ax.set_ylabel("Brier score")
    ax.legend(fontsize=8)
    ax.grid(False)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(figure_dir / f"g1_static_frontier.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    created.append(str(figure_dir / "g1_static_frontier.png"))

    methods = [
        name for name, row in proxy["methods"].items()
        if row["status"] == "completed" and row["top_decile_total_error_capture_rate"] is not None
    ]
    if methods:
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        ax.bar(np.arange(len(methods)), [proxy["methods"][name]["top_decile_total_error_capture_rate"] for name in methods], color=colors[:len(methods)])
        ax.set_xticks(np.arange(len(methods)), methods, rotation=20, ha="right")
        ax.set_ylabel("Top-decile total error capture")
        ax.grid(False)
        for suffix in ("png", "pdf", "svg"):
            fig.savefig(figure_dir / f"g1_proxy_capture.{suffix}", dpi=300, bbox_inches="tight")
        plt.close(fig)
        created.append(str(figure_dir / "g1_proxy_capture.png"))
    return created


def run_g1_analysis(config_path: str | Path, output_dir: str | Path | None = None) -> dict[str, Any]:
    config = read_json(config_path)
    calibration_config = config.get("calibration", {})
    votes_path = calibration_config.get("votes_path")
    labels_path = calibration_config.get("labels_path")
    if not votes_path or not labels_path:
        raise ValueError("G1 calibration requires real votes_path and labels_path")
    votes = load_votes(votes_path)
    if any(vote.get("cost_unit") != "gpu_hour" for vote in votes):
        raise ValueError("G1 measured costs require every vote to use cost_unit=gpu_hour")
    labels = _read_labels(labels_path)
    calibration, predictions, states_by_pair = _calibration_evidence(
        config, votes, labels, votes_path, labels_path,
    )
    proxy = _proxy_evidence(config, calibration["common_pair_ids"], predictions, labels)
    frontier = _static_frontier(
        calibration, predictions, states_by_pair, _group_votes(votes), labels,
        calibration_config["methods"], int(config.get("bins", 10)),
    )
    online_gate = _online_cost_gate(config)
    cost_gate_status = online_gate.get("cost_gate_status", "pending")
    acceptance_status = (
        "passed" if cost_gate_status == "passed"
        else "pending" if cost_gate_status == "pending"
        else "failed"
    )
    cost = {
        "status": online_gate["status"],
        "acceptance_status": acceptance_status,
        "static_frontier": frontier,
        "online_cost_gate": online_gate,
    }
    destination = Path(output_dir or config["output_dir"])
    figures_requested = config.get("make_figures", False)
    complete_real_data = online_gate["status"] == "completed" or online_gate.get("evidence_status") == "completed"
    figure_files = _plot_g1(destination, calibration, proxy, frontier) if figures_requested and complete_real_data else []
    payload = {
        "schema_version": G1_SCHEMA_VERSION,
        "status": (
            "completed_with_cost_gate_pending" if acceptance_status == "pending"
            else "completed" if acceptance_status == "passed"
            else "completed_with_cost_gate_failed"
        ),
        "acceptance_status": acceptance_status,
        "split": config["split"],
        "calibration": calibration,
        "proxy": proxy,
        "cost": cost,
        "input_hashes": {
            "config": sha256_file(config_path),
            "votes": sha256_file(votes_path), "labels": sha256_file(labels_path),
            "sensitivities": sha256_file(config["proxy"]["sensitivities_path"]),
            **calibration["input_hashes"], **online_gate["input_hashes"],
        },
        "figures": {
            "status": "completed" if figure_files else "not_generated_incomplete_or_disabled",
            "complete_real_data_required": True,
            "files": figure_files,
        },
        "warning": "G1 reports calibration, local proxy, and cost evidence separately; proxy correlations are not final quality claims.",
    }
    write_json(destination / "g1_evidence.json", payload)
    return payload
