"""Pre-frozen test512 online inputs, B0 lineage, and execution gates.

Only ``canonical_pairs.unlabeled.jsonl`` is parsed. Test human labels and the
prerecorded test vote bank are neither needed nor accepted by this module.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from . import RANDOM_STRONG_CAP2_METHOD
from .allocation_evaluation import generated_allocation_run_id
from .cost_ledger import validate_run_ledger
from .deployment_cost_model import (
    ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
    load_deployment_cost_model,
)
from .input_tokens import generate_input_token_metadata
from .io_utils import read_json, read_jsonl, sha256_file, stable_id, write_json
from .online_allocation import (
    ONLINE_BUDGET_SCOPE,
    _load_input_tokens,
    run_online_allocation,
)
from .test512_confirmation import (
    TEST512_BUDGET_IDS,
    TEST512_BUDGET_SCALES,
    TEST512_CONFIRMATION_RULE,
    TEST512_EXPERIMENT_ID,
    TEST512_PAIR_COUNT,
    TEST512_PRIMARY_METHODS,
    TEST512_SELECTION_COST,
    _canonical_rows_sha256,
    _load_pairs,
    _paths,
    validate_test512_confirmation_evidence,
)

TEST512_ONLINE_EXPERIMENT_ID = "test512_online"
TEST512_ONLINE_B0_NAME = "sum_of_per_action_marginal_95pct_admission_bounds"
TEST512_ONLINE_B0_DEFINITION = (
    "Sum of frozen per-cheap-action generation-bound plus selection-cost admission "
    "bounds over eight AB/BA actions for every unlabeled test512 pair; not measured "
    "uniform cost and not a full-run confidence bound."
)
TEST512_ONLINE_SCREENING_ROLE = "primary_test512_online_execution"
TEST512_FORMAL_SEEDS = (13, 37, 101)
TEST512_ONLINE_REQUIRED_CONFIRMATION = "complete_confirmation_replicated"
TEST512_ONLINE_ACTION_RULE = (
    "eight_cheap_actions_per_pair_sample_0_to_7_AB_on_even_BA_on_odd"
)

_LABEL_PATH_KEYS = {
    "human_label", "human_labels", "human_labels_path", "human_labels_file",
    "historical_human_labels", "historical_human_labels_path", "historical_human_labels_file",
    "test_labels", "test_labels_path", "test_labels_file", "labels_path", "labels_file",
}
_EXECUTION_ONLY_FIELDS = {
    "online_test512_allowed",
    "test512_confirmation_evaluation_sha256",
    "test512_generated_configs_sha256",
}


def _online_paths(root: str | Path) -> dict[str, Path]:
    root = Path(root)
    confirmation = _paths(root)
    allocation = root / "artifacts/g1/allocations" / TEST512_ONLINE_EXPERIMENT_ID
    return {
        "root": root,
        "unlabeled_pairs": confirmation["test_pairs"],
        "sanitization_manifest": confirmation["sanitization_manifest"],
        "source_collection_config": confirmation["collection_config"],
        "confirmation_evaluation": confirmation["evaluation"],
        "cost_model": (
            root / "artifacts/g1/deployment_cost/helpsteer3_online_cost_calibration128"
            / "frozen_cost_model.json"
        ),
        "calibrator": confirmation["calibrator"],
        "allocation": allocation,
        "prefreeze": allocation / "online_prefreeze.json",
        "generated_configs": allocation / "generated_configs.json",
        "generated_config_dir": root / "code/configs/generated" / TEST512_ONLINE_EXPERIMENT_ID,
        "validation": allocation / "online_test512_validation.json",
    }


def _seed_paths(paths: dict[str, Path], seed: int) -> dict[str, Path]:
    lineage = paths["allocation"] / "seed_lineages" / f"seed{seed}"
    return {
        "collection_config": lineage / "online_collection_config.json",
        "input_tokens": lineage / "online_input_tokens.jsonl",
        "input_tokens_manifest": lineage / "online_input_tokens_manifest.json",
    }


def _config_path(paths: dict[str, Path], seed: int, budget_id: str, method: str) -> Path:
    return (
        paths["generated_config_dir"] / f"seed{seed}" / budget_id
        / "non_oracle_calibrated__equal" / f"{method}.json"
    )


def _output_dir(paths: dict[str, Path], seed: int, budget_id: str, method: str) -> Path:
    return paths["allocation"] / "runs" / f"seed{seed}" / budget_id / method


def _assert_no_label_paths(value: Any, trail: str = "config") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = str(key).lower()
            if normalized in _LABEL_PATH_KEYS or (
                "label" in normalized and normalized.endswith(("_path", "_file"))
            ):
                raise ValueError(f"Test512 online allocation forbids label input at {trail}.{key}")
            _assert_no_label_paths(child, f"{trail}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _assert_no_label_paths(child, f"{trail}[{index}]")


def _fingerprint(prefix: str, fields: dict[str, Any]) -> str:
    return stable_id(prefix, fields, length=64)[len(prefix) + 1:]


def _shared_budget_fingerprint(prefreeze: dict[str, Any]) -> str:
    return _fingerprint("test512_online_budget_v1", {
        "experiment_id": TEST512_ONLINE_EXPERIMENT_ID,
        "test512_lineage": prefreeze["test512_lineage"],
        "source_collection_config_sha256": prefreeze["source_collection_config_sha256"],
        "cost_model": prefreeze["cost_model"],
        "calibrator": prefreeze["calibrator"],
        "b0_name": TEST512_ONLINE_B0_NAME,
        "b0_gpu_hours": prefreeze["b0_gpu_hours"],
        "b0_action_rule": TEST512_ONLINE_ACTION_RULE,
        "selection_cost_per_action": TEST512_SELECTION_COST,
        "formal_seeds": list(TEST512_FORMAL_SEEDS),
        "seed_lineages": prefreeze["seed_lineages"],
        "selection_rule": TEST512_CONFIRMATION_RULE,
    })


def _validate_unlabeled_lineage(paths: dict[str, Path]) -> dict[str, Any]:
    pairs_path = paths["unlabeled_pairs"]
    if pairs_path.name != "canonical_pairs.unlabeled.jsonl":
        raise ValueError("Test512 online accepts only canonical_pairs.unlabeled.jsonl")
    rows = list(read_jsonl(pairs_path))
    _assert_no_label_paths(rows, "unlabeled_pairs")
    pairs = _load_pairs(pairs_path, TEST512_PAIR_COUNT, "test", True)
    manifest_path = paths["sanitization_manifest"]
    manifest = read_json(manifest_path)
    expected = {
        "status": "completed",
        "experiment_id": TEST512_EXPERIMENT_ID,
        "split": "test",
        "output_pairs_path": str(pairs_path.resolve()),
        "output_pairs_sha256": sha256_file(pairs_path),
        "row_count": TEST512_PAIR_COUNT,
        "removed_fields": ["human_label"],
        "output_canonical_content_sha256": _canonical_rows_sha256(rows),
        "historical_human_labels_read": False,
        "label_values_recorded": False,
    }
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise ValueError(f"Test512 online sanitization lineage mismatch: {field}")
    source_hash = manifest.get("source_pairs_sha256")
    if not isinstance(source_hash, str) or len(source_hash) != 64:
        raise ValueError("Test512 online sanitization lineage lacks source pairs hash")
    return {
        "unlabeled_pairs_path": str(pairs_path.resolve()),
        "unlabeled_pairs_sha256": sha256_file(pairs_path),
        "sanitization_manifest_path": str(manifest_path.resolve()),
        "sanitization_manifest_sha256": sha256_file(manifest_path),
        "source_test_pairs_sha256": source_hash,
        "confirmation_evaluation_path": str(paths["confirmation_evaluation"].resolve()),
        "pair_count": len(pairs),
    }


def _engine_config(paths: dict[str, Path], seed: int) -> dict[str, Any]:
    source_path = paths["source_collection_config"]
    source = read_json(source_path)
    required = (
        "task", "sampling", "max_model_len", "gpu_memory_utilization",
        "chat_template_kwargs", "judges",
    )
    missing = [field for field in required if field not in source]
    if missing:
        raise ValueError(f"Test512 collection config lacks online engine fields: {missing}")
    if set(source["judges"]) != {"cheap", "strong"}:
        raise ValueError("Test512 online requires exactly the frozen cheap and strong judges")
    return {
        "task": source["task"],
        "seed": seed,
        "pairs_path": str(paths["unlabeled_pairs"].resolve()),
        "judges": source["judges"],
        "sampling": source["sampling"],
        "max_model_len": source["max_model_len"],
        "gpu_memory_utilization": source["gpu_memory_utilization"],
        "chat_template_kwargs": source["chat_template_kwargs"],
        "batch_size": 1,
    }


def _token_config(paths: dict[str, Path], seed: int) -> dict[str, Any]:
    artifacts = _seed_paths(paths, seed)
    collection_path = artifacts["collection_config"]
    return {
        "pairs_path": str(paths["unlabeled_pairs"].resolve()),
        "input_tokens_path": str(artifacts["input_tokens"].resolve()),
        "input_tokens_manifest_path": str(artifacts["input_tokens_manifest"].resolve()),
        "input_tokens_manifest_sha256": sha256_file(artifacts["input_tokens_manifest"]),
        "vote_collection_config_path": str(collection_path.resolve()),
        "vote_collection_config_sha256": sha256_file(collection_path),
        "judges": read_json(collection_path)["judges"],
    }


def _compute_seed_b0(paths: dict[str, Path], seed: int) -> float:
    pair_ids = {
        pair["pair_id"] for pair in _load_pairs(
            paths["unlabeled_pairs"], TEST512_PAIR_COUNT, "test", True,
        )
    }
    tokens = _load_input_tokens(_token_config(paths, seed), pair_ids)
    model = load_deployment_cost_model(paths["cost_model"])
    if (
        model.payload.get("measurement_scope") != ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE
        or model.payload.get("batch_size") != 1
        or model.payload.get("cost_unit") != "gpu_hour"
    ):
        raise ValueError("Test512 online B0 requires the frozen single-request GPU-hour cost model")
    bounds = []
    for pair_id in sorted(pair_ids):
        for sample_index in range(8):
            order = "AB" if sample_index % 2 == 0 else "BA"
            _, generation_bound = model.estimate_and_bound(
                "cheap", tokens[(pair_id, "cheap", order)],
            )
            bounds.append(generation_bound + TEST512_SELECTION_COST)
    b0 = math.fsum(bounds)
    if not math.isfinite(b0) or b0 <= 0:
        raise ValueError("Test512 online B0 must be finite and positive")
    return b0


def _seed_fingerprint(prefreeze: dict[str, Any], seed: int) -> str:
    lineage = next(row for row in prefreeze["seed_lineages"] if row["seed"] == seed)
    return _fingerprint("test512_online_seed_budget_v1", {
        "shared_budget_fingerprint": prefreeze["budget_fingerprint"],
        "seed": seed,
        "seed_lineage": lineage,
    })


def _make_run(
    paths: dict[str, Path], prefreeze: dict[str, Any], seed: int,
    budget_id: str, scale: float, method: str,
) -> dict[str, Any]:
    lineage = next(row for row in prefreeze["seed_lineages"] if row["seed"] == seed)
    fingerprint = _seed_fingerprint(prefreeze, seed)
    config_path = _config_path(paths, seed, budget_id, method)
    base_run_id = (
        f"online-{budget_id}-non_oracle_calibrated__equal-{method}"
        f"-seed-{seed}-experiment-{TEST512_ONLINE_EXPERIMENT_ID}"
    )
    run = {
        "experiment_id": TEST512_ONLINE_EXPERIMENT_ID,
        "method": method,
        "budget_id": budget_id,
        "variant_id": "non_oracle_calibrated__equal",
        "cost_mode": "non_oracle_calibrated",
        "information_weight_mode": "equal",
        "screening_role": TEST512_ONLINE_SCREENING_ROLE,
        "status": "pending_online_not_run",
        "seed": seed,
        "formal_seeds": list(TEST512_FORMAL_SEEDS),
        "budget_scale": scale,
        "online_cost_model_path": prefreeze["cost_model"]["path"],
        "online_cost_model_sha256": prefreeze["cost_model"]["sha256"],
        "online_cost_model_scope": ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
        "online_budget": prefreeze["b0_gpu_hours"] * scale,
        "online_b0_gpu_hours": prefreeze["b0_gpu_hours"],
        "online_b0_name": TEST512_ONLINE_B0_NAME,
        "online_budget_fingerprint": fingerprint,
        "online_input_tokens_path": lineage["input_tokens_path"],
        "online_input_tokens_sha256": lineage["input_tokens_sha256"],
        "online_input_tokens_manifest_path": lineage["input_tokens_manifest_path"],
        "online_input_tokens_manifest_sha256": lineage["input_tokens_manifest_sha256"],
        "config_path": str(config_path.resolve()),
        "output_dir": str(_output_dir(paths, seed, budget_id, method).resolve()),
        "run_id": base_run_id,
    }
    run["run_id"] = generated_allocation_run_id(run, "online")
    return run


def _build_config(
    paths: dict[str, Path], prefreeze: dict[str, Any], run: dict[str, Any],
) -> dict[str, Any]:
    seed = run["seed"]
    lineage = next(row for row in prefreeze["seed_lineages"] if row["seed"] == seed)
    engine = read_json(lineage["collection_config_path"])
    judges = {
        judge: {**engine["judges"][judge], "information_weight": 1.0}
        for judge in sorted(engine["judges"])
    }
    lineage_hashes = prefreeze["test512_lineage"]
    metadata = {
        "experiment_id": TEST512_ONLINE_EXPERIMENT_ID,
        "split": "test",
        "seed": seed,
        "formal_seeds": list(TEST512_FORMAL_SEEDS),
        "model": "qwen2.5-7B_shared_sft",
        "budget": run["online_budget"],
        "b0_gpu_hours": run["online_b0_gpu_hours"],
        "b0_name": TEST512_ONLINE_B0_NAME,
        "budget_fingerprint": run["online_budget_fingerprint"],
        "cost_model_sha256": run["online_cost_model_sha256"],
        "cost_model_scope": ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
        "input_tokens_sha256": run["online_input_tokens_sha256"],
        "input_tokens_manifest_sha256": run["online_input_tokens_manifest_sha256"],
        "vote_collection_config_sha256": lineage["collection_config_sha256"],
        "test512_prefreeze_manifest_sha256": prefreeze["sha256"],
        **{key: value for key, value in lineage_hashes.items() if key.endswith("sha256")},
    }
    config = {
        "experiment_id": TEST512_ONLINE_EXPERIMENT_ID,
        "split": "test",
        "run_id": run["run_id"],
        "method": run["method"],
        "task": engine["task"],
        "seed": seed,
        "formal_seeds": list(TEST512_FORMAL_SEEDS),
        "random_seed": seed,
        "budget": run["online_budget"],
        "budget_id": run["budget_id"],
        "budget_scale": run["budget_scale"],
        "b0_gpu_hours": run["online_b0_gpu_hours"],
        "b0_name": TEST512_ONLINE_B0_NAME,
        "b0_definition": TEST512_ONLINE_B0_DEFINITION,
        "b0_measurement_scope": ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
        "budget_fingerprint": run["online_budget_fingerprint"],
        "budget_scope": ONLINE_BUDGET_SCOPE,
        "screening_role": TEST512_ONLINE_SCREENING_ROLE,
        "cost_mode": "non_oracle_calibrated",
        "information_weight_mode": "equal",
        "cost_model_path": run["online_cost_model_path"],
        "cost_model_sha256": run["online_cost_model_sha256"],
        "cost_model_scope": ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
        "cost_unit": "gpu_hour",
        "pairs_path": lineage_hashes["unlabeled_pairs_path"],
        "input_tokens_path": run["online_input_tokens_path"],
        "input_tokens_manifest_path": run["online_input_tokens_manifest_path"],
        "input_tokens_manifest_sha256": run["online_input_tokens_manifest_sha256"],
        "vote_collection_config_path": lineage["collection_config_path"],
        "vote_collection_config_sha256": lineage["collection_config_sha256"],
        "calibrator_path": prefreeze["calibrator"]["path"],
        "calibrator_sha256": prefreeze["calibrator"]["sha256"],
        "default_judge": "cheap",
        "strong_judge": "strong",
        "judges": judges,
        "initial_votes_per_pair": 2,
        "max_votes_per_pair_per_judge": 8,
        "max_attempts": read_json(paths["source_collection_config"]).get("max_attempts", 4),
        "selection_cost_per_action": TEST512_SELECTION_COST,
        "nonpositive_score_action": "continue",
        "beta_prior": 1.0,
        "controller_cost_per_second": 1.0 / 3600.0,
        "sampling": engine["sampling"],
        "max_model_len": engine["max_model_len"],
        "gpu_memory_utilization": engine["gpu_memory_utilization"],
        "chat_template_kwargs": engine["chat_template_kwargs"],
        "test512_root": str(paths["root"].resolve()),
        "test512_prefreeze_manifest_path": str(paths["prefreeze"].resolve()),
        "test512_prefreeze_manifest_sha256": prefreeze["sha256"],
        "test512_generated_configs_path": str(paths["generated_configs"].resolve()),
        "test512_confirmation_evaluation_path": lineage_hashes["confirmation_evaluation_path"],
        "online_cost_model_path": run["online_cost_model_path"],
        "online_cost_model_sha256": run["online_cost_model_sha256"],
        "online_cost_model_scope": run["online_cost_model_scope"],
        "online_budget": run["online_budget"],
        "online_b0_gpu_hours": run["online_b0_gpu_hours"],
        "online_b0_name": run["online_b0_name"],
        "online_budget_fingerprint": run["online_budget_fingerprint"],
        "online_input_tokens_path": run["online_input_tokens_path"],
        "online_input_tokens_sha256": run["online_input_tokens_sha256"],
        "online_input_tokens_manifest_path": run["online_input_tokens_manifest_path"],
        "online_input_tokens_manifest_sha256": run["online_input_tokens_manifest_sha256"],
        "run_metadata": metadata,
    }
    if run["method"] == RANDOM_STRONG_CAP2_METHOD:
        config["max_allocation_strong_votes_per_pair"] = 2
    _assert_no_label_paths(config)
    return config


def prepare_test512_online(
    root: str | Path, *, tokenizer_factory=None,
) -> dict[str, Any]:
    """Pre-freeze 12 online configs without confirmation labels or judge calls."""
    paths = _online_paths(root)
    if paths["prefreeze"].exists() or paths["generated_configs"].exists():
        raise ValueError("Test512 online prefreeze already exists; refusing implicit overwrite")
    lineage_hashes = _validate_unlabeled_lineage(paths)
    cost_model = load_deployment_cost_model(paths["cost_model"])
    if (
        cost_model.payload.get("measurement_scope") != ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE
        or cost_model.payload.get("batch_size") != 1
        or cost_model.payload.get("cost_unit") != "gpu_hour"
    ):
        raise ValueError("Test512 online requires the existing frozen single-request cost model")
    if not paths["calibrator"].is_file():
        raise ValueError("Test512 online requires the frozen calibration-only calibrator")
    seed_lineages = []
    computed_b0 = []
    for seed in TEST512_FORMAL_SEEDS:
        artifacts = _seed_paths(paths, seed)
        if any(path.exists() for path in artifacts.values()):
            raise ValueError(f"Test512 online seed{seed} token artifacts already exist")
        engine = _engine_config(paths, seed)
        write_json(artifacts["collection_config"], engine)
        token_manifest = generate_input_token_metadata(
            artifacts["collection_config"], artifacts["input_tokens"],
            artifacts["input_tokens_manifest"], tokenizer_factory=tokenizer_factory,
        )
        if token_manifest.get("vote_bank_required") is not False:
            raise ValueError("Test512 token metadata must not require a vote bank")
        b0 = _compute_seed_b0(paths, seed)
        computed_b0.append(b0)
        seed_lineages.append({
            "seed": seed,
            "collection_config_path": str(artifacts["collection_config"].resolve()),
            "collection_config_sha256": sha256_file(artifacts["collection_config"]),
            "input_tokens_path": str(artifacts["input_tokens"].resolve()),
            "input_tokens_sha256": sha256_file(artifacts["input_tokens"]),
            "input_tokens_manifest_path": str(artifacts["input_tokens_manifest"].resolve()),
            "input_tokens_manifest_sha256": sha256_file(artifacts["input_tokens_manifest"]),
            "tokenizers": token_manifest["tokenizers"],
            "row_count": token_manifest["row_count"],
            "b0_gpu_hours": b0,
        })
    if any(not math.isclose(value, computed_b0[0], rel_tol=1e-12, abs_tol=1e-12) for value in computed_b0[1:]):
        raise ValueError("Test512 online B0 differs across seed-specific token lineages")
    prefreeze = {
        "schema_version": 1,
        "status": "pre_frozen_test512_online_inputs",
        "experiment_id": TEST512_ONLINE_EXPERIMENT_ID,
        "split": "test",
        "formal_seeds": list(TEST512_FORMAL_SEEDS),
        "methods": list(TEST512_PRIMARY_METHODS),
        "budget_ids": list(TEST512_BUDGET_IDS),
        "budget_scales": list(TEST512_BUDGET_SCALES),
        "selection_rule": TEST512_CONFIRMATION_RULE,
        "method_or_cap_selection_allowed": False,
        "test512_lineage": lineage_hashes,
        "source_collection_config_sha256": sha256_file(paths["source_collection_config"]),
        "cost_model": {
            "path": str(paths["cost_model"].resolve()),
            "sha256": sha256_file(paths["cost_model"]),
            "measurement_scope": ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
            "batch_size": 1,
            "refitted_for_test": False,
        },
        "calibrator": {
            "path": str(paths["calibrator"].resolve()),
            "sha256": sha256_file(paths["calibrator"]),
            "refitted_for_test": False,
        },
        "b0_name": TEST512_ONLINE_B0_NAME,
        "b0_definition": TEST512_ONLINE_B0_DEFINITION,
        "b0_measurement_scope": ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
        "b0_gpu_hours": computed_b0[0],
        "b0_action_rule": TEST512_ONLINE_ACTION_RULE,
        "selection_cost_per_action": TEST512_SELECTION_COST,
        "development_or_offline_b0_inherited": False,
        "seed_lineages": seed_lineages,
        "confirmation_required": TEST512_ONLINE_REQUIRED_CONFIRMATION,
        "online_execution_started": False,
        "test_labels_read": False,
    }
    prefreeze["budget_fingerprint"] = _shared_budget_fingerprint(prefreeze)
    write_json(paths["prefreeze"], prefreeze)
    prefreeze["sha256"] = sha256_file(paths["prefreeze"])
    runs = []
    for seed in TEST512_FORMAL_SEEDS:
        for budget_id, scale in zip(TEST512_BUDGET_IDS, TEST512_BUDGET_SCALES):
            for method in TEST512_PRIMARY_METHODS:
                run = _make_run(paths, prefreeze, seed, budget_id, scale, method)
                config = _build_config(paths, prefreeze, run)
                config_path = Path(run["config_path"])
                if config_path.exists():
                    raise ValueError(f"Refusing to overwrite test512 online config: {config_path}")
                write_json(config_path, config)
                run["config_sha256"] = sha256_file(config_path)
                runs.append(run)
    generated = {
        "schema_version": 1,
        "status": "prepared_test512_online",
        "experiment_id": TEST512_ONLINE_EXPERIMENT_ID,
        "split": "test",
        "formal_seeds": list(TEST512_FORMAL_SEEDS),
        "methods": list(TEST512_PRIMARY_METHODS),
        "budget_ids": list(TEST512_BUDGET_IDS),
        "budget_scales": list(TEST512_BUDGET_SCALES),
        "expected_run_count": 12,
        "selection_rule": TEST512_CONFIRMATION_RULE,
        "method_or_cap_selection_allowed": False,
        "prefreeze_path": str(paths["prefreeze"].resolve()),
        "prefreeze_sha256": prefreeze["sha256"],
        "b0_gpu_hours": prefreeze["b0_gpu_hours"],
        "b0_name": TEST512_ONLINE_B0_NAME,
        "confirmation_required": TEST512_ONLINE_REQUIRED_CONFIRMATION,
        "runs": runs,
        "online_execution_started": False,
        "test_labels_read": False,
    }
    write_json(paths["generated_configs"], generated)
    return generated


def _validate_prefreeze(paths: dict[str, Path], expected_sha256: str) -> dict[str, Any]:
    if sha256_file(paths["prefreeze"]) != expected_sha256:
        raise ValueError("Test512 online prefreeze hash mismatch")
    prefreeze = read_json(paths["prefreeze"])
    if (
        prefreeze.get("status") != "pre_frozen_test512_online_inputs"
        or prefreeze.get("experiment_id") != TEST512_ONLINE_EXPERIMENT_ID
        or prefreeze.get("split") != "test"
        or prefreeze.get("formal_seeds") != list(TEST512_FORMAL_SEEDS)
        or prefreeze.get("methods") != list(TEST512_PRIMARY_METHODS)
        or prefreeze.get("budget_ids") != list(TEST512_BUDGET_IDS)
        or prefreeze.get("budget_scales") != list(TEST512_BUDGET_SCALES)
        or prefreeze.get("selection_rule") != TEST512_CONFIRMATION_RULE
        or prefreeze.get("method_or_cap_selection_allowed") is not False
        or prefreeze.get("development_or_offline_b0_inherited") is not False
        or prefreeze.get("online_execution_started") is not False
        or prefreeze.get("test_labels_read") is not False
    ):
        raise ValueError("Test512 online prefreeze scope is invalid")
    lineage = _validate_unlabeled_lineage(paths)
    if prefreeze.get("test512_lineage") != lineage:
        raise ValueError("Test512 online unlabeled/sanitization lineage changed")
    if prefreeze.get("source_collection_config_sha256") != sha256_file(paths["source_collection_config"]):
        raise ValueError("Test512 online source collection config hash changed")
    cost_model = load_deployment_cost_model(paths["cost_model"])
    expected_cost = prefreeze.get("cost_model", {})
    if (
        expected_cost.get("path") != str(paths["cost_model"].resolve())
        or expected_cost.get("sha256") != sha256_file(paths["cost_model"])
        or expected_cost.get("measurement_scope") != ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE
        or expected_cost.get("batch_size") != 1
        or expected_cost.get("refitted_for_test") is not False
        or cost_model.payload.get("measurement_scope") != ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE
        or cost_model.payload.get("batch_size") != 1
    ):
        raise ValueError("Test512 online frozen cost-model lineage mismatch")
    if (
        prefreeze.get("calibrator", {}).get("path") != str(paths["calibrator"].resolve())
        or prefreeze["calibrator"].get("sha256") != sha256_file(paths["calibrator"])
        or prefreeze["calibrator"].get("refitted_for_test") is not False
    ):
        raise ValueError("Test512 online calibrator lineage mismatch")
    rows = prefreeze.get("seed_lineages", [])
    if len(rows) != len(TEST512_FORMAL_SEEDS) or {row.get("seed") for row in rows} != set(TEST512_FORMAL_SEEDS):
        raise ValueError("Test512 online seed lineage coverage mismatch")
    for seed in TEST512_FORMAL_SEEDS:
        row = next(row for row in rows if row["seed"] == seed)
        artifacts = _seed_paths(paths, seed)
        expected_paths = {
            "collection_config_path": artifacts["collection_config"],
            "input_tokens_path": artifacts["input_tokens"],
            "input_tokens_manifest_path": artifacts["input_tokens_manifest"],
        }
        for field, path in expected_paths.items():
            if Path(row.get(field, "")).resolve() != path.resolve():
                raise ValueError(f"Test512 online seed{seed} lineage path mismatch: {field}")
        if row.get("collection_config_sha256") != sha256_file(artifacts["collection_config"]):
            raise ValueError(f"Test512 online seed{seed} collection config hash mismatch")
        if read_json(artifacts["collection_config"]) != _engine_config(paths, seed):
            raise ValueError(f"Test512 online seed{seed} engine config changed")
        if row.get("input_tokens_sha256") != sha256_file(artifacts["input_tokens"]):
            raise ValueError(f"Test512 online seed{seed} input-token hash mismatch")
        if row.get("input_tokens_manifest_sha256") != sha256_file(artifacts["input_tokens_manifest"]):
            raise ValueError(f"Test512 online seed{seed} token-manifest hash mismatch")
        token_manifest = read_json(artifacts["input_tokens_manifest"])
        if row.get("tokenizers") != token_manifest.get("tokenizers") or row.get("row_count") != token_manifest.get("row_count"):
            raise ValueError(f"Test512 online seed{seed} tokenizer lineage mismatch")
        b0 = _compute_seed_b0(paths, seed)
        if not math.isclose(row.get("b0_gpu_hours", float("nan")), b0, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"Test512 online seed{seed} B0 no longer matches test tokens")
        if not math.isclose(prefreeze.get("b0_gpu_hours", float("nan")), b0, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("Test512 online shared B0 no longer matches test tokens")
    expected_shared = _shared_budget_fingerprint(prefreeze)
    if prefreeze.get("budget_fingerprint") != expected_shared:
        raise ValueError("Test512 online shared budget fingerprint mismatch")
    prefreeze["sha256"] = expected_sha256
    return prefreeze


def _validate_generated(paths: dict[str, Path]) -> tuple[dict[str, Any], dict[str, Any]]:
    generated = read_json(paths["generated_configs"])
    if (
        generated.get("status") != "prepared_test512_online"
        or generated.get("experiment_id") != TEST512_ONLINE_EXPERIMENT_ID
        or generated.get("split") != "test"
        or generated.get("formal_seeds") != list(TEST512_FORMAL_SEEDS)
        or generated.get("methods") != list(TEST512_PRIMARY_METHODS)
        or generated.get("expected_run_count") != 12
        or generated.get("selection_rule") != TEST512_CONFIRMATION_RULE
        or generated.get("method_or_cap_selection_allowed") is not False
        or generated.get("online_execution_started") is not False
        or generated.get("test_labels_read") is not False
        or Path(generated.get("prefreeze_path", "")).resolve() != paths["prefreeze"].resolve()
    ):
        raise ValueError("Test512 online generated-manifest scope is invalid")
    prefreeze = _validate_prefreeze(paths, generated.get("prefreeze_sha256"))
    expected_cells = {
        (seed, budget_id, method)
        for seed in TEST512_FORMAL_SEEDS for budget_id in TEST512_BUDGET_IDS
        for method in TEST512_PRIMARY_METHODS
    }
    runs = generated.get("runs", [])
    actual_cells = [(row.get("seed"), row.get("budget_id"), row.get("method")) for row in runs]
    if len(runs) != 12 or set(actual_cells) != expected_cells or len(set(actual_cells)) != 12:
        raise ValueError("Test512 online requires exactly 12 frozen seed/budget/method runs")
    for run in runs:
        seed, budget_id, method = run["seed"], run["budget_id"], run["method"]
        scale = TEST512_BUDGET_SCALES[TEST512_BUDGET_IDS.index(budget_id)]
        expected_run = _make_run(paths, prefreeze, seed, budget_id, scale, method)
        for field, value in expected_run.items():
            if field != "status" and run.get(field) != value:
                raise ValueError(f"Test512 online manifest run mismatch: {run.get('run_id')}:{field}")
        config_path = Path(run["config_path"])
        if run.get("config_sha256") != sha256_file(config_path):
            raise ValueError(f"Test512 online prepared config hash mismatch: {run['run_id']}")
        if read_json(config_path) != _build_config(paths, prefreeze, run):
            raise ValueError(f"Test512 online prepared config content mismatch: {run['run_id']}")
    return generated, prefreeze


def validate_test512_online_execution_gate(config: dict[str, Any]) -> dict[str, Any]:
    """Revalidate all non-label lineage and confirmation before any engine call."""
    _assert_no_label_paths(config)
    if config.get("split") != "test" or config.get("online_test512_allowed") is not True:
        raise ValueError("Test512 online requires explicit test split and online_test512_allowed")
    paths = _online_paths(config.get("test512_root", ""))
    generated_path = Path(config.get("test512_generated_configs_path", ""))
    if generated_path.resolve() != paths["generated_configs"].resolve():
        raise ValueError("Test512 online generated-manifest path mismatch")
    if config.get("test512_generated_configs_sha256") != sha256_file(generated_path):
        raise ValueError("Test512 online generated-manifest hash mismatch")
    generated, prefreeze = _validate_generated(paths)
    matching = [row for row in generated["runs"] if row["run_id"] == config.get("run_id")]
    if len(matching) != 1:
        raise ValueError("Test512 online execution run_id is not in the frozen manifest")
    run = matching[0]
    prepared = read_json(run["config_path"])
    execution = {key: value for key, value in config.items() if key not in _EXECUTION_ONLY_FIELDS}
    if execution != prepared:
        raise ValueError("Test512 online execution config differs from its prepared config")
    evaluation_path = Path(config.get("test512_confirmation_evaluation_path", ""))
    if evaluation_path.resolve() != paths["confirmation_evaluation"].resolve():
        raise ValueError("Test512 online confirmation evaluation path mismatch")
    evaluation_hash = sha256_file(evaluation_path)
    if config.get("test512_confirmation_evaluation_sha256") != evaluation_hash:
        raise ValueError("Test512 online confirmation evaluation hash mismatch")
    evaluation = read_json(evaluation_path)
    input_hashes = evaluation.get("input_hashes", {})
    if (
        evaluation.get("status") != TEST512_ONLINE_REQUIRED_CONFIRMATION
        or evaluation.get("experiment_id") != TEST512_EXPERIMENT_ID
        or evaluation.get("split") != "test"
        or evaluation.get("selection_rule") != TEST512_CONFIRMATION_RULE
        or evaluation.get("point_estimate_replicated") is not True
        or evaluation.get("selected_method") is not None
        or evaluation.get("cap_update_allowed") is not False
        or evaluation.get("method_or_cap_tuning_performed") is not False
        or input_hashes.get("unlabeled_test_pairs") != prefreeze["test512_lineage"]["unlabeled_pairs_sha256"]
        or input_hashes.get("sanitization_manifest") != prefreeze["test512_lineage"]["sanitization_manifest_sha256"]
    ):
        raise ValueError(
            "Test512 online execution requires complete_confirmation_replicated with matching frozen lineage"
        )
    # A status-only evaluation is never sufficient. Reuse the confirmation
    # module's label-free validation of its current report, manifest, four
    # completed runs, recomputed action audits, fresh input integrity, and the
    # independent HMAC receipt for this exact evaluation file. No label file is
    # read or hashed by receipt verification, and no key/receipt is created here.
    validate_test512_confirmation_evidence(paths["root"], evaluation_path)
    return {
        "status": "passed",
        "run_id": run["run_id"],
        "seed": run["seed"],
        "prefreeze_sha256": prefreeze["sha256"],
        "generated_configs_sha256": sha256_file(generated_path),
        "confirmation_evaluation_sha256": evaluation_hash,
        "test_labels_read": False,
    }


def _execution_for_run(paths: dict[str, Path], run: dict[str, Any]) -> dict[str, Any]:
    return {
        **read_json(run["config_path"]),
        "online_test512_allowed": True,
        "test512_confirmation_evaluation_sha256": sha256_file(paths["confirmation_evaluation"]),
        "test512_generated_configs_sha256": sha256_file(paths["generated_configs"]),
    }


def _online_artifact_paths(run: dict[str, Any]) -> dict[str, Path]:
    output_dir = Path(run["output_dir"])
    return {
        "execution_config": output_dir / "online_execution_config.json",
        "summary": output_dir / "allocation_summary.json",
        "cost_ledger": output_dir / "cost_ledger.json",
        "labels": output_dir / "labels.jsonl",
        "trace": output_dir / "allocation_trace.jsonl",
    }


def _validate_history_identity(
    row: dict[str, Any], run: dict[str, Any], gate: dict[str, Any],
) -> None:
    expected = {
        "experiment_id": TEST512_ONLINE_EXPERIMENT_ID,
        "split": "test",
        "run_id": run["run_id"],
        "seed": run["seed"],
        "method": run["method"],
        "budget_id": run["budget_id"],
        "variant_id": run["variant_id"],
        "cost_mode": run["cost_mode"],
        "information_weight_mode": run["information_weight_mode"],
        "screening_role": run["screening_role"],
        "execution_mode": "online",
        "budget": run["online_budget"],
        "b0_gpu_hours": run["online_b0_gpu_hours"],
        "budget_fingerprint": run["online_budget_fingerprint"],
        "config_path": str(Path(run["config_path"]).resolve()),
        "output_dir": str(Path(run["output_dir"]).resolve()),
        "confirmation_evaluation_sha256": gate["confirmation_evaluation_sha256"],
        "generated_configs_sha256": gate["generated_configs_sha256"],
    }
    for field, value in expected.items():
        if row.get(field) != value:
            raise ValueError(f"Test512 online history identity mismatch: {run['run_id']}:{field}")


def _completed_history_record(
    paths: dict[str, Path], run: dict[str, Any], summary: dict[str, Any], gate: dict[str, Any],
) -> dict[str, Any]:
    artifacts = _online_artifact_paths(run)
    record = {
        "experiment_id": TEST512_ONLINE_EXPERIMENT_ID,
        "split": "test",
        "run_id": run["run_id"],
        "seed": run["seed"],
        "method": run["method"],
        "budget_id": run["budget_id"],
        "variant_id": run["variant_id"],
        "cost_mode": run["cost_mode"],
        "information_weight_mode": run["information_weight_mode"],
        "screening_role": run["screening_role"],
        "execution_mode": "online",
        "budget": run["online_budget"],
        "b0_gpu_hours": run["online_b0_gpu_hours"],
        "budget_fingerprint": run["online_budget_fingerprint"],
        "config_path": str(Path(run["config_path"]).resolve()),
        "output_dir": str(Path(run["output_dir"]).resolve()),
        "status": "completed_online",
        "validation_status": "passed",
        "spent": summary["spent"],
        "revealed_vote_count": summary["revealed_vote_count"],
        "summary_path": str(artifacts["summary"].resolve()),
        "cost_ledger_path": str(artifacts["cost_ledger"].resolve()),
        "labels_path": str(artifacts["labels"].resolve()),
        "trace_path": str(artifacts["trace"].resolve()),
        "summary_sha256": sha256_file(artifacts["summary"]),
        "cost_ledger_sha256": sha256_file(artifacts["cost_ledger"]),
        "labels_sha256": sha256_file(artifacts["labels"]),
        "trace_sha256": sha256_file(artifacts["trace"]),
        "confirmation_evaluation_sha256": gate["confirmation_evaluation_sha256"],
        "generated_configs_sha256": gate["generated_configs_sha256"],
    }
    _validate_online_history_record(paths, run, record, gate)
    return record


def _validate_online_history_record(
    paths: dict[str, Path], run: dict[str, Any], row: dict[str, Any], gate: dict[str, Any],
) -> None:
    """Revalidate a passed historical row and every artifact it claims."""
    _validate_history_identity(row, run, gate)
    if row.get("status") != "completed_online" or row.get("validation_status") != "passed":
        raise ValueError("Test512 online completed history has an invalid status")
    artifacts = _online_artifact_paths(run)
    for name in ("summary", "cost_ledger", "labels", "trace"):
        path_field = f"{name}_path"
        hash_field = f"{name}_sha256"
        if Path(row.get(path_field, "")).resolve() != artifacts[name].resolve():
            raise ValueError(f"Test512 online history {name} path mismatch: {run['run_id']}")
        if row.get(hash_field) != sha256_file(artifacts[name]):
            raise ValueError(f"Test512 online history {name} hash mismatch: {run['run_id']}")
    expected_execution = _execution_for_run(paths, run)
    if read_json(artifacts["execution_config"]) != expected_execution:
        raise ValueError(f"Test512 online historical execution config mismatch: {run['run_id']}")
    summary = read_json(artifacts["summary"])
    ledger = read_json(artifacts["cost_ledger"])
    expected_signature = stable_id("online_test512_allocation", {
        "config": expected_execution,
        "pairs_sha256": sha256_file(expected_execution["pairs_path"]),
        "input_tokens_sha256": sha256_file(expected_execution["input_tokens_path"]),
        "cost_model_sha256": expected_execution["cost_model_sha256"],
    }, length=64)
    expected_summary = {
        "schema_version": 1,
        "method": run["method"],
        "status": "completed_online",
        "execution_mode": "online",
        "online_execution": True,
        "split": "test",
        "config_signature": expected_signature,
        "config_path": str(artifacts["execution_config"].resolve()),
        "run_id": run["run_id"],
        "pair_count": TEST512_PAIR_COUNT,
        "budget": run["online_budget"],
        "cost_unit": "gpu_hour",
        "allocation_only": True,
        "screening_role": TEST512_ONLINE_SCREENING_ROLE,
        "cost_mode": "non_oracle_calibrated",
        "cost_model_sha256": run["online_cost_model_sha256"],
        "information_weight_mode": "equal",
        "pairs_sha256": sha256_file(expected_execution["pairs_path"]),
        "input_tokens_sha256": run["online_input_tokens_sha256"],
        "model_quality_evidence": False,
    }
    for field, value in expected_summary.items():
        if summary.get(field) != value:
            raise ValueError(f"Test512 online summary identity mismatch: {run['run_id']}:{field}")
    if summary.get("cost_ledger") != ledger:
        raise ValueError(f"Test512 online summary and external ledger differ: {run['run_id']}")
    validate_run_ledger(
        ledger, expected_run_id=run["run_id"], expected_method=run["method"],
        expected_cost_unit="gpu_hour", check_sources=True,
    )
    metadata = ledger.get("run_metadata", {})
    for field, value in expected_execution["run_metadata"].items():
        if metadata.get(field) != value:
            raise ValueError(f"Test512 online ledger metadata mismatch: {run['run_id']}:{field}")
    if (
        metadata.get("seed") != run["seed"]
        or metadata.get("judge_sampling_seed") != run["seed"]
        or metadata.get("calibrator_sha256") != expected_execution["calibrator_sha256"]
        or metadata.get("test512_confirmation_evaluation_sha256")
        != gate["confirmation_evaluation_sha256"]
        or metadata.get("test512_generated_configs_sha256") != gate["generated_configs_sha256"]
    ):
        raise ValueError(f"Test512 online ledger seed or credential lineage mismatch: {run['run_id']}")
    if (
        not math.isclose(
            float(summary.get("spent", "nan")),
            float(ledger.get("totals", {}).get("allocation_cost", "nan")),
            rel_tol=1e-9, abs_tol=1e-9,
        )
        or not math.isclose(
            float(row.get("spent", "nan")), float(summary["spent"]),
            rel_tol=0.0, abs_tol=1e-12,
        )
        or row.get("revealed_vote_count") != summary.get("revealed_vote_count")
    ):
        raise ValueError(f"Test512 online history measurements do not reconcile: {run['run_id']}")
    pair_ids = {
        pair["pair_id"] for pair in _load_pairs(
            paths["unlabeled_pairs"], TEST512_PAIR_COUNT, "test", True,
        )
    }
    labels = list(read_jsonl(artifacts["labels"]))
    trace = list(read_jsonl(artifacts["trace"]))
    if (
        len(labels) != TEST512_PAIR_COUNT
        or {item.get("pair_id") for item in labels} != pair_ids
        or any(item.get("method") != run["method"] or "human_label" in item for item in labels)
        or not trace
        or len(trace) != summary.get("revealed_vote_count")
        or any(item.get("pair_id") not in pair_ids for item in trace)
    ):
        raise ValueError(f"Test512 online labels/trace coverage mismatch: {run['run_id']}")


def _load_online_history(
    paths: dict[str, Path], generated: dict[str, Any], gate: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    report_path = paths["validation"]
    if not report_path.exists():
        return {}
    previous = read_json(report_path)
    expected_ids = sorted(row["run_id"] for row in generated["runs"])
    if (
        previous.get("experiment_id") != TEST512_ONLINE_EXPERIMENT_ID
        or previous.get("split") != "test"
        or previous.get("execution_mode") != "online"
        or previous.get("online_execution") is not True
        or previous.get("formal_seeds") != list(TEST512_FORMAL_SEEDS)
        or sorted(previous.get("expected_run_ids", [])) != expected_ids
        or previous.get("expected_run_count") != 12
        or previous.get("confirmation_evaluation_sha256")
        != gate["confirmation_evaluation_sha256"]
    ):
        raise ValueError("Existing test512 online report has an invalid frozen scope")
    rows = previous.get("runs", [])
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Existing test512 online report rows are invalid")
    expected_runs = {row["run_id"]: row for row in generated["runs"]}
    history = {}
    for row in rows:
        run_id = row.get("run_id")
        if run_id not in expected_runs or run_id in history:
            raise ValueError(f"Unknown or duplicate test512 online history run: {run_id}")
        run = expected_runs[run_id]
        if row.get("validation_status") == "passed":
            _validate_online_history_record(paths, run, row, gate)
        elif row.get("validation_status") == "failed":
            _validate_history_identity(row, run, gate)
            if row.get("status") != "failed" or not row.get("error"):
                raise ValueError(f"Invalid failed test512 online history row: {run_id}")
        else:
            raise ValueError(f"Unknown test512 online history validation status: {run_id}")
        history[run_id] = row
    return history


def run_test512_online(
    root: str | Path, *, seed: int, method: str, budget_id: str,
    allow_online_test512: bool = False, engine=None,
) -> dict[str, Any]:
    """Run one frozen configuration only after the replicated confirmation gate."""
    if not allow_online_test512:
        raise ValueError("Real test512 online requires --allow-online-test512")
    paths = _online_paths(root)
    generated, _ = _validate_generated(paths)
    matching = [
        row for row in generated["runs"]
        if row["seed"] == seed and row["method"] == method and row["budget_id"] == budget_id
    ]
    if len(matching) != 1:
        raise ValueError("Requested test512 online run is not uniquely present in the frozen manifest")
    run = matching[0]
    execution = _execution_for_run(paths, run)
    gate = validate_test512_online_execution_gate(execution)
    # Every previous row is revalidated before it can contribute to completion.
    history = _load_online_history(paths, generated, gate)
    output_dir = Path(run["output_dir"])
    execution_path = output_dir / "online_execution_config.json"
    write_json(execution_path, execution)
    try:
        summary = run_online_allocation(execution_path, output_dir, engine=engine)
        history[run["run_id"]] = _completed_history_record(paths, run, summary, gate)
        invocation_status = "completed"
        invocation_error = None
    except Exception as error:
        failed = {
            "experiment_id": TEST512_ONLINE_EXPERIMENT_ID,
            "split": "test",
            "run_id": run["run_id"],
            "seed": seed,
            "method": method,
            "budget_id": budget_id,
            "variant_id": run["variant_id"],
            "cost_mode": run["cost_mode"],
            "information_weight_mode": run["information_weight_mode"],
            "screening_role": run["screening_role"],
            "execution_mode": "online",
            "budget": run["online_budget"],
            "b0_gpu_hours": run["online_b0_gpu_hours"],
            "budget_fingerprint": run["online_budget_fingerprint"],
            "config_path": str(Path(run["config_path"]).resolve()),
            "output_dir": str(output_dir.resolve()),
            "status": "failed",
            "validation_status": "failed",
            "error": f"{type(error).__name__}: {error}",
            "confirmation_evaluation_sha256": gate["confirmation_evaluation_sha256"],
            "generated_configs_sha256": gate["generated_configs_sha256"],
        }
        _validate_history_identity(failed, run, gate)
        history[run["run_id"]] = failed
        invocation_status = "failed"
        invocation_error = error
    expected_ids = sorted(row["run_id"] for row in generated["runs"])
    completed_ids = sorted(
        run_id for run_id in expected_ids
        if history.get(run_id, {}).get("validation_status") == "passed"
    )
    report = {
        "schema_version": 1,
        "status": (
            "completed_online_test512_validated" if completed_ids == expected_ids
            else "failed_online_test512_validation" if invocation_status == "failed"
            else "completed_online_test512_not_validated"
        ),
        "invocation_status": invocation_status,
        "experiment_id": TEST512_ONLINE_EXPERIMENT_ID,
        "split": "test",
        "execution_mode": "online",
        "online_execution": True,
        "formal_seeds": list(TEST512_FORMAL_SEEDS),
        "expected_run_ids": expected_ids,
        "completed_run_ids": completed_ids,
        "expected_run_count": 12,
        "completed_run_count": len(completed_ids),
        "runs": [history[run_id] for run_id in sorted(history)],
        "confirmation_evaluation_sha256": gate["confirmation_evaluation_sha256"],
        "model_quality_evidence": False,
        "test_labels_read": False,
        "warning": "Measured test512 online allocation only; not downstream model-quality evidence.",
    }
    write_json(paths["validation"], report)
    if invocation_error is not None:
        raise invocation_error
    return report
