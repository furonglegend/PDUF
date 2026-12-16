"""Generate paired offline development-allocation configs from measured vote costs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from budgeted_pref import (
    POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD,
    RANDOM_STRONG_CAP2_METHOD, RANDOM_STRONG_VOTE_METHOD,
    STRONG_POSTERIOR_UPDATE_RISK_METHOD, STRONG_STATIC_UPDATE_RISK_METHOD,
)
from budgeted_pref.allocation_evaluation import (
    IMPROVEMENT2_SELECTION_RULE, IMPROVEMENT_SELECTION_RULE, generated_allocation_run_id,
)
from budgeted_pref.deployment_cost_model import (
    INFORMATION_WEIGHT_MODE,
    OFFLINE_BATCH_MEASUREMENT_SCOPE,
    ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
    fit_offline_batch_deployment_cost_model,
    fit_online_single_request_deployment_cost_model,
    load_deployment_cost_model,
)
from budgeted_pref.io_utils import read_json, read_jsonl, sha256_file, stable_id, write_json
from budgeted_pref.online_allocation import _load_input_tokens


OFFLINE_B0_GPU_HOURS = 1.6440323073
ONLINE_B0_NAME = "sum_of_per_action_marginal_95pct_admission_bounds"


def _fingerprint(prefix: str, fields: dict) -> str:
    return stable_id(prefix, fields, length=64)[len(prefix) + 1:]


METHODS = (
    "uniform_hard",
    "uniform_soft",
    "uncertainty",
    "fixed_cascade",
    "random_strong_vote",
    "sensitivity_only",
    "sharp_adapted",
    "w_sharp_adapted",
    "active_dpo_strong_vote_adapted",
    "update_risk",
)
IMPROVEMENT_EXPERIMENT_ID = "development512_improvement1"
IMPROVEMENT_METHODS = (
    STRONG_POSTERIOR_UPDATE_RISK_METHOD,
    RANDOM_STRONG_CAP2_METHOD,
    RANDOM_STRONG_VOTE_METHOD,
    STRONG_STATIC_UPDATE_RISK_METHOD,
)
IMPROVEMENT2_EXPERIMENT_ID = "development512_improvement2"
IMPROVEMENT2_METHODS = (
    POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD,
    RANDOM_STRONG_CAP2_METHOD,
    RANDOM_STRONG_VOTE_METHOD,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/97/fr/human-synthetic-ext")
    parser.add_argument(
        "--experiment-id",
        choices=("development512", IMPROVEMENT_EXPERIMENT_ID, IMPROVEMENT2_EXPERIMENT_ID),
        default="development512",
    )
    parser.add_argument("--scales", default="0.5,1.0")
    parser.add_argument("--online-input-tokens", required=True)
    parser.add_argument("--online-input-tokens-manifest", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    allocation_dir = root / "artifacts/g1/allocations" / args.experiment_id
    generated_config_dir = root / "code/configs/generated" / args.experiment_id
    independent_experiment = args.experiment_id != "development512"
    improvement = args.experiment_id == IMPROVEMENT_EXPERIMENT_ID
    improvement2 = args.experiment_id == IMPROVEMENT2_EXPERIMENT_ID
    prepared = root / "artifacts/prepared/g1/helpsteer3_development512/canonical_pairs.jsonl"
    collection = root / "artifacts/vote_collection/helpsteer3_development512"
    manifest_path = collection / "collection_manifest.json"
    collection_config_path = collection / "collection_config.json"
    votes_path = collection / "votes.jsonl"
    projected = root / "artifacts/g1/sensitivity/helpsteer3_development512_seed13"
    logit = root / "artifacts/g1/sensitivity/helpsteer3_development512_logit_seed13"
    calibrator = root / "artifacts/g1/calibrators/helpsteer3_history_logistic.json"
    calibration_votes = root / "artifacts/vote_collection/helpsteer3_calibration1024/votes.jsonl"
    calibration_labels = root / "artifacts/prepared/g1/helpsteer3_calibration1024/historical_human_labels.jsonl"
    online_cost_collection = root / "artifacts/vote_collection/helpsteer3_online_cost_calibration128"
    online_raw_votes = online_cost_collection / "raw_votes.jsonl"
    online_collection_config = (
        root / "code/configs/collect_votes.helpsteer3.online_cost_calibration128.server.json"
    )
    offline_cost_model_path = (
        root / "artifacts/g1/deployment_cost/helpsteer3_calibration1024/offline_batch_frozen_cost_model.json"
    )
    online_cost_model_path = (
        root / "artifacts/g1/deployment_cost/helpsteer3_online_cost_calibration128/frozen_cost_model.json"
    )
    online_input_tokens = Path(args.online_input_tokens).resolve()
    online_input_tokens_manifest = Path(args.online_input_tokens_manifest).resolve()
    for path in (
        prepared, votes_path, collection_config_path, calibrator, calibration_votes, calibration_labels,
        online_raw_votes, online_collection_config, online_input_tokens, online_input_tokens_manifest,
        online_cost_collection / "collection_manifest.json",
        online_cost_collection / "collection_config.json",
        projected / "sensitivities.jsonl", projected / "sensitivity_summary.json",
        logit / "sensitivities.jsonl", logit / "sensitivity_summary.json",
    ):
        if not path.is_file():
            raise ValueError(f"Missing allocation input: {path}")

    collection_manifest = read_json(manifest_path)
    if collection_manifest.get("status") != "completed" or collection_manifest.get("valid_panel_ready") is not True:
        raise ValueError("Development allocation requires a completed, fully valid vote panel")
    votes = list(read_jsonl(votes_path))
    cheap = [vote for vote in votes if vote["judge_id"] == "cheap"]
    if not cheap or any(vote["cost_unit"] != "gpu_hour" for vote in votes):
        raise ValueError("Measured GPU-hour cheap votes are required")
    offline_b0 = math.fsum(float(vote["cost"]) for vote in cheap)
    if not math.isclose(
        offline_b0, OFFLINE_B0_GPU_HOURS, rel_tol=1e-9, abs_tol=1e-9,
    ):
        raise ValueError(
            f"Measured offline development B0 {offline_b0:.13g} does not match the frozen "
            f"{OFFLINE_B0_GPU_HOURS:.10f} GPUh"
        )

    fit_offline_batch_deployment_cost_model(
        calibration_votes, calibration_labels, offline_cost_model_path,
    )
    fit_online_single_request_deployment_cost_model(
        raw_votes_path=online_raw_votes,
        collection_config_path=online_collection_config,
        calibration_votes_path=calibration_votes,
        labels_path=calibration_labels,
        output_path=online_cost_model_path,
    )
    offline_cost_model_sha256 = sha256_file(offline_cost_model_path)
    online_cost_model_sha256 = sha256_file(online_cost_model_path)
    offline_model = load_deployment_cost_model(offline_cost_model_path)
    online_model = load_deployment_cost_model(online_cost_model_path)

    collection_config_sha256 = sha256_file(collection_config_path)
    collection_config = read_json(collection_config_path)
    token_manifest_sha256 = sha256_file(online_input_tokens_manifest)
    token_config = {
        "input_tokens_path": str(online_input_tokens),
        "input_tokens_manifest_path": str(online_input_tokens_manifest),
        "input_tokens_manifest_sha256": token_manifest_sha256,
        "pairs_path": str(prepared),
        "vote_collection_config_path": str(collection_config_path),
        "vote_collection_config_sha256": collection_config_sha256,
        "judges": collection_config["judges"],
    }
    development_pairs = list(read_jsonl(prepared))
    development_pair_ids = {row["pair_id"] for row in development_pairs}
    if len(development_pair_ids) != len(development_pairs) or not development_pair_ids:
        raise ValueError("Online B0 requires unique, nonempty development pair IDs")
    input_tokens = _load_input_tokens(token_config, development_pair_ids)
    selection_cost_per_action = 0.0
    online_action_bounds = []
    for pair_id in sorted(development_pair_ids):
        for sample_index in range(8):
            order = "AB" if sample_index % 2 == 0 else "BA"
            _, generation_bound = online_model.estimate_and_bound(
                "cheap", input_tokens[(pair_id, "cheap", order)],
            )
            online_action_bounds.append(generation_bound + selection_cost_per_action)
    online_b0 = math.fsum(online_action_bounds)
    if not math.isfinite(online_b0) or online_b0 <= 0:
        raise ValueError("Online B0 admission-bound sum must be finite and positive")

    pairs_sha256 = sha256_file(prepared)
    votes_sha256 = sha256_file(votes_path)
    manifest_sha256 = sha256_file(manifest_path)
    tokens_sha256 = sha256_file(online_input_tokens)
    offline_fingerprint = _fingerprint("offline_allocation_budget_v1", {
        "pairs_sha256": pairs_sha256,
        "votes_sha256": votes_sha256,
        "collection_manifest_sha256": manifest_sha256,
        "cost_model_sha256": offline_cost_model_sha256,
        "cost_model_scope": OFFLINE_BATCH_MEASUREMENT_SCOPE,
        "b0_name": "offline_batch_amortized_normalization_budget",
        "b0_gpu_hours": offline_b0,
        "initial_votes_per_pair": 2,
        "initialization_judge": "cheap",
        "max_votes_per_pair_per_judge": 8,
        "selection_cost_per_action": selection_cost_per_action,
        "bound_rule": offline_model.payload["cost_bound_rule"],
    })
    online_fingerprint = _fingerprint("online_allocation_budget_v1", {
        "pairs_sha256": pairs_sha256,
        "input_tokens_path": str(online_input_tokens),
        "input_tokens_sha256": tokens_sha256,
        "input_tokens_manifest_path": str(online_input_tokens_manifest),
        "input_tokens_manifest_sha256": token_manifest_sha256,
        "action_rule": "eight_cheap_actions_per_pair_sample_0_to_7_AB_on_even_BA_on_odd",
        "judge_id": "cheap",
        "initial_votes_per_pair": 2,
        "max_votes_per_pair_per_judge": 8,
        "selection_cost_per_action": selection_cost_per_action,
        "cost_model_sha256": online_cost_model_sha256,
        "cost_model_scope": ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
        "bound_rule": online_model.payload["cost_bound_rule"],
        "b0_name": ONLINE_B0_NAME,
        "b0_gpu_hours": online_b0,
    })

    scales = [float(value) for value in args.scales.split(",")]
    if not scales or any(not math.isfinite(value) or value <= 0 for value in scales):
        raise ValueError("Budget scales must be finite and positive")
    if independent_experiment and scales != [0.5, 1.0]:
        raise ValueError(f"{args.experiment_id} is frozen to budget scales 0.5,1.0")
    budget_scope = (
        "revealed-vote + selection allocation budget only; not end-to-end; "
        "excludes vote-bank collection, sensitivity, controller, training, and final evaluation"
    )
    methods = (
        IMPROVEMENT_METHODS if improvement else
        IMPROVEMENT2_METHODS if improvement2 else METHODS
    )
    variants = (
        [("non_oracle_calibrated", "equal")] if independent_experiment else
        [(cost_mode, weight_mode) for cost_mode in ("non_oracle_calibrated", "oracle_next_vote")
         for weight_mode in ("equal", INFORMATION_WEIGHT_MODE)]
    )
    generated = []
    for scale in scales:
        budget_id = f"{scale:g}B0"
        for cost_mode, weight_mode in variants:
            variant_id = f"{cost_mode}__{weight_mode}"
            for method in methods:
                screening_role = (
                    "offline_diagnostic_only"
                    if improvement and method == STRONG_STATIC_UPDATE_RISK_METHOD else
                    "primary_development_screening" if cost_mode == "non_oracle_calibrated"
                    else "offline_diagnostic_only"
                )
                output_dir = allocation_dir / budget_id / variant_id / method
                config = {
                    "method": method,
                    "budget": offline_b0 * scale,
                    "budget_id": budget_id,
                    "budget_scale": scale,
                    "b0_name": "offline_batch_amortized_normalization_budget",
                    "b0_definition": "sum of measured valid cheap-vote costs for eight AB/BA votes on every development pair; offline batch-amortized only",
                    "b0_measurement_scope": "offline_batch_amortized_valid_cheap_votes",
                    "b0_gpu_hours": offline_b0,
                    "budget_fingerprint": offline_fingerprint,
                    "budget_scope": budget_scope,
                    "screening_role": screening_role,
                    "cost_mode": cost_mode,
                    "information_weight_mode": weight_mode,
                    "cost_model_path": str(offline_cost_model_path),
                    "cost_model_sha256": offline_cost_model_sha256,
                    "cost_model_scope": OFFLINE_BATCH_MEASUREMENT_SCOPE,
                    "online_cost_model_path": str(online_cost_model_path),
                    "online_cost_model_sha256": online_cost_model_sha256,
                    "online_cost_model_scope": ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
                    "online_budget": online_b0 * scale,
                    "online_b0_gpu_hours": online_b0,
                    "online_b0_name": ONLINE_B0_NAME,
                    "online_b0_definition": "sum of frozen per-cheap-action generation-bound plus selection-cost admission bounds; not measured uniform cost and not a full-run confidence bound",
                    "online_budget_fingerprint": online_fingerprint,
                    "online_input_tokens_path": str(online_input_tokens),
                    "online_input_tokens_sha256": tokens_sha256,
                    "online_input_tokens_manifest_path": str(online_input_tokens_manifest),
                    "online_input_tokens_manifest_sha256": token_manifest_sha256,
                    "cost_unit": "gpu_hour",
                    "pairs_path": str(prepared),
                    "votes_path": str(votes_path),
                    "collection_manifest_path": str(manifest_path),
                    "vote_collection_config_path": str(collection_config_path),
                    "vote_collection_config_sha256": collection_config_sha256,
                    "controller_cost_per_second": 1.0 / 3600.0,
                    "calibrator_path": str(calibrator),
                    "output_dir": str(output_dir),
                    "default_judge": "cheap",
                    "judges": {
                        "cheap": {"information_weight": 1.0},
                        "strong": {"information_weight": 1.0},
                    },
                    "initial_votes_per_pair": 2,
                    "max_votes_per_pair_per_judge": 8,
                    "nonpositive_score_action": "continue",
                    "beta_prior": 1.0,
                    "selection_cost_per_action": selection_cost_per_action,
                    "fixed_cascade": {"max_cheap_votes": 8, "uncertainty_threshold": 0.05},
                    "run_metadata": {
                        "pairs_sha256": pairs_sha256,
                        "model": "qwen2.5-7B_shared_sft",
                        "seed": 13,
                        "budget": offline_b0 * scale,
                        "b0_gpu_hours": offline_b0,
                        "b0_name": "offline_batch_amortized_normalization_budget",
                        "budget_fingerprint": offline_fingerprint,
                        "cost_model_sha256": offline_cost_model_sha256,
                        "cost_model_scope": OFFLINE_BATCH_MEASUREMENT_SCOPE,
                        "cost_mode": cost_mode,
                        "information_weight_mode": weight_mode,
                    },
                }
                if independent_experiment:
                    config["experiment_id"] = args.experiment_id
                    config["run_metadata"]["experiment_id"] = args.experiment_id
                if method in {
                    "sensitivity_only", "update_risk", "active_dpo_strong_vote_adapted",
                    STRONG_POSTERIOR_UPDATE_RISK_METHOD, STRONG_STATIC_UPDATE_RISK_METHOD,
                    POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD,
                }:
                    config.update({
                        "sensitivities_path": str(projected / "sensitivities.jsonl"),
                        "sensitivity_summary_path": str(projected / "sensitivity_summary.json"),
                        "projection_dim": 128,
                        "projection_seed": 101,
                    })
                if method in {"sharp_adapted", "w_sharp_adapted"}:
                    config.update({
                        "sensitivities_path": str(logit / "sensitivities.jsonl"),
                        "sensitivity_summary_path": str(logit / "sensitivity_summary.json"),
                    })
                if method in {
                    "active_dpo_strong_vote_adapted", RANDOM_STRONG_VOTE_METHOD,
                    RANDOM_STRONG_CAP2_METHOD, STRONG_POSTERIOR_UPDATE_RISK_METHOD,
                    STRONG_STATIC_UPDATE_RISK_METHOD, POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD,
                }:
                    config["strong_judge"] = "strong"
                if method == "active_dpo_strong_vote_adapted":
                    config["active_dpo_lambda"] = 0.25
                if method in {
                    RANDOM_STRONG_VOTE_METHOD, RANDOM_STRONG_CAP2_METHOD,
                    POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD,
                }:
                    config["random_seed"] = 13
                if method in {RANDOM_STRONG_CAP2_METHOD, POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD}:
                    config["max_allocation_strong_votes_per_pair"] = 2
                config_path = generated_config_dir / budget_id / variant_id / f"{method}.json"
                manifest_run = {
                    "method": method, "budget_id": budget_id,
                    "variant_id": variant_id, "cost_mode": cost_mode,
                    "information_weight_mode": weight_mode,
                    "screening_role": screening_role,
                    "status": "pending_allocation_not_run",
                    "allocation_actions_by_judge": {"cheap": None, "strong": None},
                    **{field: config[field] for field in (
                        "cost_model_sha256", "cost_model_scope", "budget_fingerprint",
                        "online_cost_model_path", "online_cost_model_sha256",
                        "online_cost_model_scope", "online_budget", "online_b0_gpu_hours",
                        "online_b0_name", "online_budget_fingerprint",
                        "online_input_tokens_path", "online_input_tokens_sha256",
                        "online_input_tokens_manifest_path", "online_input_tokens_manifest_sha256",
                    )},
                    "config_path": str(config_path), "output_dir": str(output_dir),
                }
                if independent_experiment:
                    manifest_run["experiment_id"] = args.experiment_id
                    manifest_run["run_id"] = generated_allocation_run_id(manifest_run)
                    config["run_id"] = manifest_run["run_id"]
                write_json(config_path, config)
                generated.append(manifest_run)
    manifest = {
        "status": "prepared_offline_replay", "b0_gpu_hours": offline_b0,
        "b0_name": "offline_batch_amortized_normalization_budget",
        "b0_measurement_scope": "offline_batch_amortized_valid_cheap_votes",
        "b0_budget_scope": budget_scope,
        "online_b0_gpu_hours": online_b0, "online_b0_name": ONLINE_B0_NAME,
        "online_b0_measurement_scope": ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
        "online_b0_is_measured_uniform_cost": False,
        "online_b0_full_run_coverage_claimed": False,
        "scales": scales, "methods": list(methods),
        "cost_modes": list(dict.fromkeys(cost_mode for cost_mode, _ in variants)),
        "information_weight_modes": list(dict.fromkeys(weight_mode for _, weight_mode in variants)),
        "primary_screening_cost_mode": "non_oracle_calibrated",
        "oracle_next_vote_role": "explicit_offline_diagnostic_only",
        "cost_model": {
            "path": str(offline_cost_model_path), "sha256": offline_cost_model_sha256,
            "measurement_scope": OFFLINE_BATCH_MEASUREMENT_SCOPE,
            "calibration_votes_sha256": sha256_file(calibration_votes),
            "calibration_labels_sha256": sha256_file(calibration_labels),
        },
        "online_cost_model": {
            "path": str(online_cost_model_path), "sha256": online_cost_model_sha256,
            "measurement_scope": ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE, "batch_size": 1,
            "raw_votes_sha256": sha256_file(online_raw_votes),
            "collection_config_sha256": sha256_file(online_collection_config),
            "collection_manifest_sha256": sha256_file(online_cost_collection / "collection_manifest.json"),
            "calibration_votes_sha256": sha256_file(calibration_votes),
            "calibration_labels_sha256": sha256_file(calibration_labels),
        },
        "runs": generated, "formal_allocation_started": False,
        "online_execution": False, "model_quality_evidence": False,
    }
    if improvement:
        manifest.update({
            "experiment_id": args.experiment_id,
            "primary_methods": [
                STRONG_POSTERIOR_UPDATE_RISK_METHOD, RANDOM_STRONG_CAP2_METHOD,
                RANDOM_STRONG_VOTE_METHOD,
            ],
            "candidate_methods": [STRONG_POSTERIOR_UPDATE_RISK_METHOD, RANDOM_STRONG_CAP2_METHOD],
            "reference_methods": [RANDOM_STRONG_VOTE_METHOD],
            "diagnostic_methods": [STRONG_STATIC_UPDATE_RISK_METHOD],
            "selection_rule": IMPROVEMENT_SELECTION_RULE,
        })
    elif improvement2:
        manifest.update({
            "experiment_id": args.experiment_id,
            "primary_methods": list(IMPROVEMENT2_METHODS),
            "candidate_methods": [POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD],
            "reference_methods": [RANDOM_STRONG_CAP2_METHOD, RANDOM_STRONG_VOTE_METHOD],
            "diagnostic_methods": [],
            "selection_rule": IMPROVEMENT2_SELECTION_RULE,
        })
    manifest_output = allocation_dir / "generated_configs.json"
    write_json(manifest_output, manifest)
    result = {
        "status": "prepared_offline_replay", "b0_gpu_hours": offline_b0,
        "online_b0_gpu_hours": online_b0, "run_count": len(generated),
    }
    if independent_experiment:
        result["experiment_id"] = args.experiment_id
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
