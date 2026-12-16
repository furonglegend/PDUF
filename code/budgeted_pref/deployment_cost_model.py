"""Frozen calibration-only judge cost and information-weight models."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import LogisticCalibrator
from .io_utils import read_json, read_jsonl, sha256_file, stable_id, write_json
from .votes import aggregate_votes, load_votes, normalize_vote, validate_complete_panel
from .vote_collection import _load_pairs, _validate_config, _vote_id

COST_MODEL_TYPE = "judge_specific_nonnegative_linear_input_tokens_v1"
INFORMATION_WEIGHT_MODE = "calibrated_logistic_slope_relative_to_cheap"
OFFLINE_BATCH_MEASUREMENT_SCOPE = "offline_batch_amortized"
ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE = "online_single_request_unamortized"
CONFORMAL_BOUND_RULE = "grouped_split_conformal_single_action_marginal_95pct_v1"
CONFORMAL_SPLIT_RULE = "sha256_pair_id_lexicographic_equal_half_v1"
CONFORMAL_ATTEMPT_RULE = "sha256_pair_judge_vote_attempt_lexicographic_min_v1"
CONFORMAL_NOMINAL_COVERAGE = 0.95
CONFORMAL_BOUND_SCOPE = "single_action_marginal_only_not_full_run"
FULL_INFORMATION_PAIR_COUNT = 1024
FULL_INFORMATION_VOTES_PER_PAIR_JUDGE = 8
RAW_COST_REL_TOLERANCE = 1e-9
RAW_COST_ABS_TOLERANCE = 1e-12


def _finite_nonnegative(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be finite and nonnegative")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{field} must be finite and nonnegative")
    return result


class FrozenDeploymentCostModel:
    """Read-only deployment predictions; realized vote cost is never an input."""

    def __init__(self, payload: dict[str, Any]):
        if (
            payload.get("status") != "frozen"
            or payload.get("fit_split") != "calibration"
            or payload.get("model_type") != COST_MODEL_TYPE
        ):
            raise ValueError("Deployment cost model must be frozen on the calibration split")
        if (
            payload.get("cost_bound_rule") != CONFORMAL_BOUND_RULE
            or payload.get("cost_bound_scope") != CONFORMAL_BOUND_SCOPE
            or payload.get("cost_bound_nominal_coverage") != CONFORMAL_NOMINAL_COVERAGE
        ):
            raise ValueError(
                "Deployment cost model requires the frozen grouped split-conformal "
                "single-action marginal 95% bound rule"
            )
        models = payload.get("judges")
        if not isinstance(models, dict) or not models:
            raise ValueError("Deployment cost model requires judge-specific parameters")
        self.payload = payload
        self.models = models
        for judge, model in models.items():
            for field in ("intercept", "input_token_slope", "cost_bound_padding"):
                _finite_nonnegative(model.get(field), f"{judge}.{field}")
            conformal = model.get("conformal")
            if not isinstance(conformal, dict) or (
                conformal.get("rule") != CONFORMAL_BOUND_RULE
                or conformal.get("split_rule") != CONFORMAL_SPLIT_RULE
                or conformal.get("attempt_selection_rule") != CONFORMAL_ATTEMPT_RULE
                or conformal.get("nominal_coverage") != CONFORMAL_NOMINAL_COVERAGE
                or conformal.get("bound_scope") != CONFORMAL_BOUND_SCOPE
            ):
                raise ValueError(f"Judge {judge} lacks frozen grouped split-conformal metadata")

    def estimate_and_bound(self, judge_id: str, input_tokens: int) -> tuple[float, float]:
        if judge_id not in self.models:
            raise ValueError(f"No frozen deployment cost model for judge {judge_id}")
        if not isinstance(input_tokens, int) or isinstance(input_tokens, bool) or input_tokens < 0:
            raise ValueError("input_tokens must be a nonnegative integer known before reveal")
        model = self.models[judge_id]
        estimate = max(
            1e-12,
            float(model["intercept"]) + float(model["input_token_slope"]) * input_tokens,
        )
        bound = estimate + float(model["cost_bound_padding"])
        return estimate, bound

    def calibrated_information_weights(self, judge_ids: set[str]) -> dict[str, float]:
        information = self.payload.get("information_weights")
        if not isinstance(information, dict) or information.get("mode") != INFORMATION_WEIGHT_MODE:
            raise ValueError("Frozen calibration logistic-slope information weights are required")
        weights = information.get("weights")
        if not isinstance(weights, dict) or set(weights) != judge_ids:
            raise ValueError("Frozen information-weight judges do not match allocation judges")
        result = {judge: float(weights[judge]) for judge in judge_ids}
        if any(not math.isfinite(weight) or weight <= 0 for weight in result.values()):
            raise ValueError("Frozen information weights must be finite and positive")
        return result


def load_deployment_cost_model(path: str | Path) -> FrozenDeploymentCostModel:
    return FrozenDeploymentCostModel(read_json(path))


def _fit_information_weights(
    votes: list[dict[str, Any]], labels_path: str | Path,
) -> dict[str, Any]:
    labels = {str(row["pair_id"]): row["human_label"] for row in read_jsonl(labels_path)}
    if not labels or any(label not in (0, 1) for label in labels.values()):
        raise ValueError("Calibration information weights require binary historical human labels")
    raw = aggregate_votes(votes)
    slopes = {}
    for judge in sorted({judge for _, judge in raw}):
        keys = sorted((pair, judge) for pair in labels if (pair, judge) in raw)
        if len(keys) < 2:
            raise ValueError(f"Judge {judge} needs at least two labeled calibration pairs")
        model = LogisticCalibrator.fit(
            [raw[key] for key in keys], [int(labels[key[0]]) for key in keys],
        )
        slope = float(model.weights[1])
        if not math.isfinite(slope) or slope <= 0:
            raise ValueError(f"Judge {judge} logistic slope must be finite and positive")
        slopes[judge] = slope
    if "cheap" not in slopes:
        raise ValueError("Calibrated information weights require a cheap reference judge")
    return {
        "mode": INFORMATION_WEIGHT_MODE,
        "reference_judge": "cheap",
        "judge_logistic_slopes": slopes,
        "weights": {judge: slope / slopes["cheap"] for judge, slope in slopes.items()},
        "labels_sha256": sha256_file(labels_path),
        "frozen_before_development": True,
    }


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _split_calibration_pairs(rows: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    pair_ids = sorted({str(row["pair_id"]) for row in rows})
    ordered = sorted(
        pair_ids,
        key=lambda pair_id: (
            hashlib.sha256(f"{CONFORMAL_SPLIT_RULE}\0{pair_id}".encode("utf-8")).hexdigest(),
            pair_id,
        ),
    )
    midpoint = len(ordered) // 2
    if midpoint == 0 or midpoint == len(ordered):
        raise ValueError("Grouped split-conformal fitting requires at least two distinct pairs")
    return sorted(ordered[:midpoint]), sorted(ordered[midpoint:])


def _attempt_identity(row: dict[str, Any]) -> dict[str, Any]:
    attempt = row.get("attempt", 0)
    if not isinstance(attempt, int) or isinstance(attempt, bool) or attempt < 0:
        raise ValueError("Conformal attempt selection requires nonnegative integer attempt indices")
    identity = {
        "pair_id": row.get("pair_id"), "judge_id": row.get("judge_id"),
        "vote_id": row.get("vote_id"), "attempt": attempt,
    }
    if any(not isinstance(identity[field], str) or not identity[field] for field in (
        "pair_id", "judge_id", "vote_id",
    )):
        raise ValueError("Conformal attempt selection requires pair, judge, and vote identities")
    return identity


def _select_calibration_attempt(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def selection_key(row: dict[str, Any]) -> tuple[str, str, str, str, int]:
        identity = _attempt_identity(row)
        canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(
            f"{CONFORMAL_ATTEMPT_RULE}\0{canonical}".encode("utf-8")
        ).hexdigest()
        return (
            digest, identity["pair_id"], identity["judge_id"],
            identity["vote_id"], identity["attempt"],
        )

    return min(rows, key=selection_key)


def _fit_nonnegative_linear(rows: list[dict[str, Any]], judge: str) -> tuple[float, float]:
    ordered = sorted(rows, key=lambda row: (
        row["pair_id"], row["judge_id"], row["vote_id"], row.get("attempt", 0),
    ))
    x = np.asarray([row.get("input_tokens") for row in ordered], dtype=float)
    y = np.asarray([row.get("cost") for row in ordered], dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (x < 0).any() or (y < 0).any():
        raise ValueError(f"Judge {judge} cost fitting needs finite nonnegative tokens and costs")
    design = np.column_stack([np.ones(len(ordered)), x])
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    intercept = max(0.0, float(coefficients[0]))
    slope = max(0.0, float(coefficients[1]))
    if intercept == 0.0 and slope == 0.0:
        intercept = float(np.mean(y))
    return intercept, slope


def _fit_grouped_split_conformal_models(
    rows: list[dict[str, Any]], total_count_field: str,
) -> dict[str, Any]:
    """Freeze pair-grouped fits and finite-sample single-action marginal bounds."""
    fit_pair_ids, calibration_pair_ids = _split_calibration_pairs(rows)
    fit_pairs = set(fit_pair_ids)
    calibration_pairs = set(calibration_pair_ids)
    models = {}
    for judge in sorted({row["judge_id"] for row in rows}):
        judge_rows = [row for row in rows if row["judge_id"] == judge]
        fit_rows = [row for row in judge_rows if row["pair_id"] in fit_pairs]
        held_out_rows = [row for row in judge_rows if row["pair_id"] in calibration_pairs]
        if not fit_rows or not held_out_rows:
            raise ValueError(f"Judge {judge} requires both fit and held-out calibration pairs")
        intercept, slope = _fit_nonnegative_linear(fit_rows, judge)
        grouped = defaultdict(list)
        for row in held_out_rows:
            grouped[(row["pair_id"], judge)].append(row)
        selected = [
            _select_calibration_attempt(grouped[(pair_id, judge)])
            for pair_id in calibration_pair_ids if (pair_id, judge) in grouped
        ]
        residuals = sorted(
            float(row["cost"]) - max(
                1e-12, intercept + slope * float(row["input_tokens"]),
            )
            for row in selected
        )
        n = len(residuals)
        k = math.ceil((n + 1) * CONFORMAL_NOMINAL_COVERAGE)
        if k > n:
            raise ValueError(
                f"Judge {judge} has no finite 95% split-conformal upper bound: "
                f"required order statistic k={k} exceeds n={n}"
            )
        padding = max(0.0, residuals[k - 1])
        covered = sum(residual <= padding for residual in residuals)
        selected_attempts = [
            {**_attempt_identity(row), "residual": float(row["cost"]) - max(
                1e-12, intercept + slope * float(row["input_tokens"]),
            )}
            for row in sorted(selected, key=lambda row: (row["pair_id"], row["judge_id"]))
        ]
        models[judge] = {
            "intercept": intercept,
            "input_token_slope": slope,
            "cost_bound_padding": padding,
            total_count_field: len(judge_rows),
            "fit_attempt_count": len(fit_rows),
            "conformal": {
                "rule": CONFORMAL_BOUND_RULE,
                "bound_scope": CONFORMAL_BOUND_SCOPE,
                "nominal_coverage": CONFORMAL_NOMINAL_COVERAGE,
                "split_rule": CONFORMAL_SPLIT_RULE,
                "attempt_selection_rule": CONFORMAL_ATTEMPT_RULE,
                "fit_pair_ids": fit_pair_ids,
                "calibration_pair_ids": calibration_pair_ids,
                "fit_pair_ids_sha256": _canonical_sha256(fit_pair_ids),
                "calibration_pair_ids_sha256": _canonical_sha256(calibration_pair_ids),
                "fit_pair_count": len(fit_pair_ids),
                "calibration_pair_count": n,
                "calibration_size": n,
                "quantile_index": k,
                "quantile_rule": "ceil((n+1)*0.95), one-based; fail if k>n",
                "calibration_empirical_coverage": covered / n,
                "selected_attempts": selected_attempts,
                "selected_attempts_sha256": _canonical_sha256(selected_attempts),
            },
        }
    return models


def _conformal_payload_fields() -> dict[str, Any]:
    return {
        "cost_bound_rule": CONFORMAL_BOUND_RULE,
        "cost_bound_scope": CONFORMAL_BOUND_SCOPE,
        "cost_bound_nominal_coverage": CONFORMAL_NOMINAL_COVERAGE,
        "cost_bound_split_rule": CONFORMAL_SPLIT_RULE,
        "cost_bound_attempt_selection_rule": CONFORMAL_ATTEMPT_RULE,
        "full_run_coverage_claimed": False,
    }


def fit_deployment_cost_model(
    calibration_votes_path: str | Path,
    output_path: str | Path,
    labels_path: str | Path | None = None,
) -> dict[str, Any]:
    """Engineering entry point using the same frozen grouped conformal rule."""
    votes = load_votes(calibration_votes_path)
    if not votes:
        raise ValueError("Calibration deployment model requires nonempty valid votes")
    models = _fit_grouped_split_conformal_models(votes, "calibration_vote_count")
    payload = {
        "schema_version": 3,
        "status": "frozen",
        "fit_split": "calibration",
        "model_type": COST_MODEL_TYPE,
        "measurement_scope": OFFLINE_BATCH_MEASUREMENT_SCOPE,
        "cost_unit": votes[0]["cost_unit"],
        "calibration_votes_sha256": sha256_file(calibration_votes_path),
        "judges": models,
        **_conformal_payload_fields(),
        "candidate_cost_rule": "estimate_and_conformal_bound_use_only_judge_and_known_input_tokens",
        "realized_cost_rule": "actual_vote_cost_is_read_only_after_reveal",
        "development_tuning_allowed": False,
    }
    if labels_path is not None:
        payload["information_weights"] = _fit_information_weights(votes, labels_path)
    write_json(output_path, payload)
    return payload


def _fit_raw_attempt_models(raw_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit unamortized costs from every raw attempt, including invalid attempts."""
    models = _fit_grouped_split_conformal_models(raw_rows, "calibration_attempt_count")
    statistics = {}
    for judge in sorted({row["judge_id"] for row in raw_rows}):
        rows = [row for row in raw_rows if row["judge_id"] == judge]
        invalid_count = sum(not row["valid"] for row in rows)
        models[judge].update({
            "calibration_valid_attempt_count": len(rows) - invalid_count,
            "calibration_invalid_attempt_count": invalid_count,
        })
        statistics[judge] = {
            "attempt_count": len(rows),
            "valid_attempt_count": len(rows) - invalid_count,
            "invalid_attempt_count": invalid_count,
            "distinct_vote_count": len({row["vote_id"] for row in rows}),
        }
    return models, statistics


def _load_full_information_inputs(
    votes_path: str | Path, labels_path: str | Path,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    votes = load_votes(votes_path)
    labels = {}
    for row in read_jsonl(labels_path):
        pair_id = row.get("pair_id")
        label = row.get("human_label")
        if not isinstance(pair_id, str) or not pair_id or pair_id in labels:
            raise ValueError("Full calibration information labels require unique pair_id values")
        if not isinstance(label, int) or isinstance(label, bool) or label not in (0, 1):
            raise ValueError("Full calibration information labels must be binary")
        labels[pair_id] = label
    pair_ids = {vote["pair_id"] for vote in votes}
    if len(pair_ids) != FULL_INFORMATION_PAIR_COUNT or set(labels) != pair_ids:
        raise ValueError("Information weights require the complete calibration1024 valid votes and labels")
    judge_ids = {vote["judge_id"] for vote in votes}
    if judge_ids != {"cheap", "strong"}:
        raise ValueError("Information weights require exactly the cheap and strong calibration judges")
    panel = validate_complete_panel(votes, pair_ids, judge_ids)
    if panel["votes_per_pair_judge"] != FULL_INFORMATION_VOTES_PER_PAIR_JUDGE:
        raise ValueError("Information weights require all eight valid votes per calibration pair and judge")
    return votes, labels


def fit_offline_batch_deployment_cost_model(
    calibration_votes_path: str | Path,
    labels_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Fit the formal offline batch model on the complete calibration1024 panel."""
    votes, _ = _load_full_information_inputs(calibration_votes_path, labels_path)
    payload = fit_deployment_cost_model(calibration_votes_path, output_path, labels_path)
    if payload.get("measurement_scope") != OFFLINE_BATCH_MEASUREMENT_SCOPE or len(votes) != (
        FULL_INFORMATION_PAIR_COUNT * 2 * FULL_INFORMATION_VOTES_PER_PAIR_JUDGE
    ):
        raise ValueError("Formal offline batch cost fitting requires the complete calibration1024 panel")
    return payload


def fit_online_single_request_deployment_cost_model(
    raw_votes_path: str | Path,
    collection_config_path: str | Path,
    calibration_votes_path: str | Path,
    labels_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Fit online costs from all raw attempts and information from full calibration only."""
    config_path = Path(collection_config_path).resolve()
    config = read_json(config_path)
    _validate_config(config)
    if config.get("batch_size") != 1:
        raise ValueError("Online single-request cost fitting requires config.batch_size == 1")
    pairs = _load_pairs(config)
    selected_pair_ids = {pair["pair_id"] for pair in pairs}
    pairs_path = Path(config["pairs_path"]).resolve()
    pairs_sha256 = sha256_file(pairs_path)
    signature = stable_id("vote_collection", {"config": config, "pairs_sha256": pairs_sha256}, length=64)
    output_dir = Path(config["output_dir"]).resolve()
    manifest_path = output_dir / "collection_manifest.json"
    snapshot_path = output_dir / "collection_config.json"
    expected_raw_path = output_dir / "raw_votes.jsonl"
    expected_valid_path = output_dir / "votes.jsonl"
    raw_path = Path(raw_votes_path).resolve()
    information_votes_path = Path(calibration_votes_path).resolve()
    labels_path = Path(labels_path).resolve()
    if raw_path != expected_raw_path:
        raise ValueError("Raw cost input must be the completed collection raw_votes.jsonl")
    if information_votes_path == expected_valid_path:
        raise ValueError("Information weights must not use the online cost-collection votes")
    snapshot = read_json(snapshot_path)
    if snapshot != config:
        raise ValueError("Online cost collection config snapshot content does not match the frozen config")
    manifest = read_json(manifest_path)
    if manifest.get("status") != "completed" or manifest.get("valid_panel_ready") is not True:
        raise ValueError("Online cost fitting requires a completed valid-panel-ready collection")
    if manifest.get("collection_signature") != signature:
        raise ValueError("Online cost collection signature does not match config and pairs")
    expected_manifest = {
        "task": config["task"],
        "pairs_path": str(pairs_path),
        "pairs_sha256": pairs_sha256,
        "pair_count": len(pairs),
        "planned_vote_count": len(pairs) * len(config["judges"]) * config["votes_per_pair_per_judge"],
        "planned_distinct_vote_count": len(pairs) * len(config["judges"]) * config["votes_per_pair_per_judge"],
        "max_attempts": config.get("max_attempts", 4),
        "votes_per_pair_per_judge": config["votes_per_pair_per_judge"],
        "judges": config["judges"],
        "sampling": config["sampling"],
        "chat_template_kwargs": config.get("chat_template_kwargs", {}),
        "cost_unit": "gpu_hour",
    }
    for field, expected in expected_manifest.items():
        if manifest.get(field) != expected:
            raise ValueError(f"Online cost manifest snapshot mismatch: {field}")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError("Online cost manifest requires raw and valid output hashes")
    for name, expected_path in (("raw_votes", expected_raw_path), ("valid_votes", expected_valid_path)):
        evidence = outputs.get(name, {})
        if Path(evidence.get("path", "")).resolve() != expected_path:
            raise ValueError(f"Online cost manifest output path mismatch: {name}")
        if evidence.get("sha256") != sha256_file(expected_path):
            raise ValueError(f"Online cost manifest output hash mismatch: {name}")

    raw_rows = list(read_jsonl(raw_path))
    if not raw_rows:
        raise ValueError("Online cost fitting requires nonempty raw attempts")
    attempts_by_vote = defaultdict(list)
    seen_attempts = set()
    sorted_judges = sorted(config["judges"])
    planned_vote_ids = {
        _vote_id(pair_id, judge, sample_index)
        for pair_id in selected_pair_ids for judge in sorted_judges
        for sample_index in range(config["votes_per_pair_per_judge"])
    }
    for line_number, row in enumerate(raw_rows, 1):
        prefix = f"Online raw attempt {line_number}"
        pair_id = row.get("pair_id")
        judge = row.get("judge_id")
        sample_index = row.get("sample_index")
        attempt = row.get("attempt")
        if pair_id not in selected_pair_ids:
            raise ValueError(f"{prefix} is outside the selected calibration pair range")
        if judge not in config["judges"]:
            raise ValueError(f"{prefix} has an unknown judge")
        if (
            not isinstance(sample_index, int) or isinstance(sample_index, bool)
            or not 0 <= sample_index < config["votes_per_pair_per_judge"]
        ):
            raise ValueError(f"{prefix} has an invalid sample_index")
        if (
            not isinstance(attempt, int) or isinstance(attempt, bool)
            or not 0 <= attempt < config.get("max_attempts", 4)
        ):
            raise ValueError(f"{prefix} has an invalid attempt index")
        order = "AB" if sample_index % 2 == 0 else "BA"
        vote_id = _vote_id(pair_id, judge, sample_index)
        if row.get("vote_id") != vote_id or row.get("order") != order:
            raise ValueError(f"{prefix} vote identity or AB/BA order does not match the config")
        if (vote_id, attempt) in seen_attempts:
            raise ValueError(f"Duplicate online raw attempt: {vote_id} attempt {attempt}")
        seen_attempts.add((vote_id, attempt))
        if row.get("collection_signature") != signature:
            raise ValueError(f"{prefix} collection_signature does not match the frozen collection")
        engine = config["judges"][judge]
        if (
            row.get("model") != engine["model"]
            or row.get("model_revision") != engine["revision"]
            or row.get("gpu_count") != engine.get("tensor_parallel_size", 1)
        ):
            raise ValueError(f"{prefix} judge model/revision/TP/gpu_count identity mismatch")
        judge_index = sorted_judges.index(judge)
        expected_sampling = {
            **config["sampling"], "n": 1,
            "seed": config["seed"] + judge_index * 1_000_000 + sample_index + attempt * 1_000_000_000,
        }
        if (
            row.get("sampling_params") != expected_sampling
            or row.get("chat_template_kwargs") != config.get("chat_template_kwargs", {})
            or row.get("latency_scope") != "sample_batch"
            or row.get("cost_allocation") != "measured_batch_gpu_hours_divided_by_batch_outputs"
            or not isinstance(row.get("run_id"), str) or not row["run_id"]
            or not isinstance(row.get("batch_id"), str) or not row["batch_id"]
        ):
            raise ValueError(f"{prefix} sampling or collection snapshot content mismatch")
        input_tokens = row.get("input_tokens")
        if not isinstance(input_tokens, int) or isinstance(input_tokens, bool) or input_tokens < 0:
            raise ValueError(f"{prefix} input_tokens must be a nonnegative integer")
        if not isinstance(row.get("valid"), bool):
            raise ValueError(f"{prefix} valid must be boolean")
        elapsed = _finite_nonnegative(row.get("batch_elapsed_seconds"), f"{prefix} batch_elapsed_seconds")
        cost = _finite_nonnegative(row.get("cost"), f"{prefix} cost")
        if elapsed <= 0 or cost <= 0 or row.get("cost_unit") != "gpu_hour":
            raise ValueError(f"{prefix} requires positive measured seconds/cost in gpu_hour")
        expected_cost = elapsed * engine.get("tensor_parallel_size", 1) / 3600.0
        if not math.isclose(
            cost, expected_cost,
            rel_tol=RAW_COST_REL_TOLERANCE, abs_tol=RAW_COST_ABS_TOLERANCE,
        ):
            raise ValueError(f"{prefix} cost does not equal batch_elapsed_seconds*gpu_count/3600")
        attempts_by_vote[vote_id].append(row)

    if set(attempts_by_vote) != planned_vote_ids:
        raise ValueError("Online raw attempts do not cover exactly the planned calibration vote IDs")
    selected_valid = {}
    for vote_id, attempts in attempts_by_vote.items():
        attempts.sort(key=lambda row: row["attempt"])
        if [row["attempt"] for row in attempts] != list(range(len(attempts))):
            raise ValueError(f"Noncontiguous online raw attempts for {vote_id}")
        valid_positions = [index for index, row in enumerate(attempts) if row["valid"]]
        if len(valid_positions) != 1 or valid_positions[0] != len(attempts) - 1:
            raise ValueError(f"Completed online collection requires one terminal valid attempt for {vote_id}")
        selected_valid[vote_id] = attempts[-1]
    valid_votes = load_votes(expected_valid_path)
    validate_complete_panel(valid_votes, selected_pair_ids, set(sorted_judges))
    expected_valid_votes = sorted(
        (normalize_vote(row) for row in selected_valid.values()),
        key=lambda vote: vote["vote_id"],
    )
    if sorted(valid_votes, key=lambda vote: vote["vote_id"]) != expected_valid_votes:
        raise ValueError("Online valid output is not the exact terminal valid subset of raw attempts")
    raw_attempt_count = len(raw_rows)
    valid_attempt_count = sum(row["valid"] for row in raw_rows)
    invalid_attempt_count = raw_attempt_count - valid_attempt_count
    if (
        manifest.get("raw_attempt_count") != raw_attempt_count
        or manifest.get("raw_vote_count") != raw_attempt_count
        or manifest.get("valid_attempt_count") != valid_attempt_count
        or manifest.get("valid_vote_count") != len(valid_votes)
        or manifest.get("invalid_attempt_count") != invalid_attempt_count
        or len(valid_votes) != len(planned_vote_ids)
    ):
        raise ValueError("Online collection attempt/valid/invalid counts do not match the manifest")

    information_votes, _ = _load_full_information_inputs(information_votes_path, labels_path)
    information = _fit_information_weights(information_votes, labels_path)
    information["votes_sha256"] = sha256_file(information_votes_path)
    models, attempts_by_judge = _fit_raw_attempt_models(raw_rows)
    payload = {
        "schema_version": 3,
        "status": "frozen",
        "fit_split": "calibration",
        "model_type": COST_MODEL_TYPE,
        "measurement_scope": ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
        "batch_size": 1,
        "cost_unit": "gpu_hour",
        "cost_fit_includes_invalid_attempts": True,
        "cost_raw_votes_sha256": sha256_file(raw_path),
        "collection_config_sha256": sha256_file(config_path),
        "collection_config_snapshot_sha256": sha256_file(snapshot_path),
        "collection_manifest_sha256": sha256_file(manifest_path),
        "collection_signature": signature,
        "pairs_sha256": pairs_sha256,
        "pair_count": len(pairs),
        "planned_vote_count": len(planned_vote_ids),
        "raw_attempt_count": raw_attempt_count,
        "valid_attempt_count": valid_attempt_count,
        "invalid_attempt_count": invalid_attempt_count,
        "attempts_by_judge": attempts_by_judge,
        "judge_engines": {
            judge: {
                "model": config["judges"][judge]["model"],
                "revision": config["judges"][judge]["revision"],
                "tensor_parallel_size": config["judges"][judge].get("tensor_parallel_size", 1),
                "gpu_count": config["judges"][judge].get("tensor_parallel_size", 1),
            }
            for judge in sorted_judges
        },
        "calibration_votes_sha256": sha256_file(information_votes_path),
        "information_votes_sha256": sha256_file(information_votes_path),
        "information_labels_sha256": sha256_file(labels_path),
        "information_pair_count": FULL_INFORMATION_PAIR_COUNT,
        "information_weight_input_separated_from_cost": True,
        "information_weights": information,
        "judges": models,
        **_conformal_payload_fields(),
        "cost_input": {
            "raw_votes_path": str(raw_path), "collection_config_path": str(config_path),
            "collection_manifest_path": str(manifest_path), "snapshot_path": str(snapshot_path),
        },
        "information_input": {
            "votes_path": str(information_votes_path), "labels_path": str(labels_path),
        },
        "candidate_cost_rule": "estimate_and_conformal_bound_use_only_judge_and_known_input_tokens",
        "realized_cost_rule": "actual_vote_cost_is_read_only_after_reveal",
        "development_tuning_allowed": False,
    }
    write_json(output_path, payload)
    return payload
