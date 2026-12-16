"""Independent, fail-closed test512 cap2 confirmation protocol.

Test human labels are deliberately absent from preparation and allocation. They
are loaded only by :func:`evaluate_test512_confirmation`, after all four runs,
their action audits, and the input-integrity checks have passed. A preinitialized
HMAC key signs only the completely serialized evaluation; online verification
requires that independent receipt and never reads or hashes the dedicated labels.
The receipt defends against single-file forgery without the key, not key theft or
complete account compromise.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import secrets
import stat
from pathlib import Path
from typing import Any

from . import RANDOM_STRONG_CAP2_METHOD, RANDOM_STRONG_VOTE_METHOD
from .allocation import run_allocation
from .allocation_action_audit import audit_offline_actions
from .allocation_evaluation import (
    BOOTSTRAP_CONFIDENCE,
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    _evaluate_run,
    _load_human_labels,
    _paired_bootstrap,
    _public_run,
    generated_allocation_run_id,
)
from .calibration import load_calibrators
from .data import canonicalize_pair, prompt_key
from .deployment_cost_model import (
    OFFLINE_BATCH_MEASUREMENT_SCOPE,
    load_deployment_cost_model,
)
from .history_calibration import CALIBRATOR_TYPE
from .io_utils import read_json, read_jsonl, sha256_file, stable_id, write_json, write_jsonl
from .vote_collection import _validate_config as validate_collection_config
from .vote_collection import _vote_id
from .votes import load_votes, validate_complete_panel

TEST512_EXPERIMENT_ID = "test512_cap2_confirmation"
TEST512_PRIMARY_METHODS = (RANDOM_STRONG_CAP2_METHOD, RANDOM_STRONG_VOTE_METHOD)
TEST512_BUDGET_SCALES = (0.5, 1.0)
TEST512_BUDGET_IDS = ("0.5B0", "1B0")
TEST512_PAIR_COUNT = 512
TEST512_VOTES_PER_PAIR_PER_JUDGE = 8
TEST512_VOTE_COUNT = TEST512_PAIR_COUNT * 2 * TEST512_VOTES_PER_PAIR_PER_JUDGE
TEST512_RANDOM_SEED = 13
TEST512_SELECTION_COST = 0.0
TEST512_B0_NAME = "test512_measured_valid_cheap_vote_cost_sum"
TEST512_B0_MEASUREMENT_SCOPE = "test512_offline_batch_amortized_valid_cheap_votes"
TEST512_SCREENING_ROLE = "primary_test512_confirmation"
TEST512_BUDGET_SCOPE = (
    "revealed-vote + selection allocation budget only; not end-to-end; "
    "excludes vote-bank collection, sensitivity, controller, training, and final evaluation"
)
TEST512_CONFIRMATION_RULE = {
    "rule_id": "test512_cap2_point_estimate_confirmation_v1",
    "status": "pre_frozen_before_test_label_access",
    "experiment_id": TEST512_EXPERIMENT_ID,
    "split": "test",
    "primary_endpoint": "brier_score",
    "candidate_method": RANDOM_STRONG_CAP2_METHOD,
    "reference_method": RANDOM_STRONG_VOTE_METHOD,
    "primary_methods": list(TEST512_PRIMARY_METHODS),
    "budget_ids": list(TEST512_BUDGET_IDS),
    "expected_primary_run_count": 4,
    "diagnostic_methods": [],
    "sensitivity_methods": [],
    "difference_definition": "random_strong_cap2-random_strong_vote",
    "negative_difference_favors": RANDOM_STRONG_CAP2_METHOD,
    "primary_contrast": (
        "For each pair, average the two within-pair budget differences; then resample "
        "the 512 pair-level averages with a paired percentile bootstrap."
    ),
    "point_estimate_replication_rule": (
        "The two-budget average cap2-minus-random difference is strictly below zero "
        "and both single-budget differences are less than or equal to zero."
    ),
    "bootstrap": {
        "resample_count": BOOTSTRAP_SAMPLES,
        "seed": BOOTSTRAP_SEED,
        "confidence_level": BOOTSTRAP_CONFIDENCE,
        "interval": "percentile",
        "independence_unit": "pair_id",
    },
    "confidence_interval_role": "descriptive_only_never_used_for_selection_or_tuning",
    "method_or_cap_selection_allowed": False,
}

_LABEL_KEYS = {
    "human_label", "human_labels", "human_labels_path", "historical_human_labels",
    "historical_human_labels_path", "test_labels", "test_labels_path", "labels_path",
}
_SENSITIVITY_KEYS = {
    "sensitivities_path", "sensitivity_summary_path", "projection_dim", "projection_seed",
}
TEST512_SANITIZATION_RULE = "test512_remove_only_human_label_v1"
TEST512_CANONICAL_CONTENT_RULE = "sha256_sorted_key_json_rows_in_original_order_v1"
TEST512_EVALUATION_RECEIPT_TYPE = "test512_confirmation_evaluation_receipt_v1"
TEST512_EVALUATION_RECEIPT_ALGORITHM = "HMAC-SHA256"
TEST512_EVALUATION_RECEIPT_KEY_BYTES = 32


def _paths(root: str | Path) -> dict[str, Path]:
    root = Path(root)
    prepared = root / "artifacts/prepared/g1"
    collection = root / "artifacts/vote_collection/helpsteer3_test512"
    allocation = root / "artifacts/g1/allocations" / TEST512_EXPERIMENT_ID
    secrets_dir = root / "secrets/test512_confirmation"
    rebuild_collection_config = (
        root / "code/configs/rebuild/collect_votes.helpsteer3.test512.server.json"
    )
    source_collection_config = (
        root / "code/configs/collect_votes.helpsteer3.test512.server.json"
    )
    collection_config_snapshot = collection / "collection_config.json"
    if rebuild_collection_config.is_file() and (
        not collection_config_snapshot.is_file()
        or read_json(collection_config_snapshot) == read_json(rebuild_collection_config)
    ):
        source_collection_config = rebuild_collection_config
    test_final_votes = collection / "final_votes.jsonl"
    test_final_manifest = collection / "final_votes_manifest.json"
    if test_final_votes.is_file() != test_final_manifest.is_file():
        raise ValueError("Test512 repaired final votes and manifest must coexist")
    test_votes = test_final_votes if test_final_votes.is_file() else collection / "votes.jsonl"
    test_collection_manifest = (
        test_final_manifest if test_final_manifest.is_file() else collection / "collection_manifest.json"
    )
    calibration_collection = root / "artifacts/vote_collection/helpsteer3_calibration1024"
    calibration_final_votes = calibration_collection / "final_votes.jsonl"
    calibration_final_manifest = calibration_collection / "final_votes_manifest.json"
    calibration_votes = calibration_collection / "votes.jsonl"
    if calibration_final_votes.is_file() and calibration_final_manifest.is_file():
        calibration_votes = calibration_final_votes
    return {
        "root": root,
        "source_test_pairs": prepared / "helpsteer3_test512/canonical_pairs.jsonl",
        "test_pairs": prepared / "helpsteer3_test512/canonical_pairs.unlabeled.jsonl",
        "sanitization_manifest": (
            prepared / "helpsteer3_test512/canonical_pairs.unlabeled.sanitization.json"
        ),
        "test_labels": prepared / "helpsteer3_test512/historical_human_labels.jsonl",
        "development_pairs": prepared / "helpsteer3_development512/canonical_pairs.jsonl",
        "calibration_pairs": prepared / "helpsteer3_calibration1024/canonical_pairs.jsonl",
        "calibration_labels": prepared / "helpsteer3_calibration1024/historical_human_labels.jsonl",
        "calibration_votes": calibration_votes,
        "calibration_final_votes": calibration_final_votes,
        "calibration_final_manifest": calibration_final_manifest,
        "collection": collection,
        "votes": test_votes,
        "collection_manifest": test_collection_manifest,
        "collection_config": collection / "collection_config.json",
        "source_collection_config": source_collection_config,
        "cost_model": (
            root / "artifacts/g1/deployment_cost/helpsteer3_calibration1024"
            / "offline_batch_frozen_cost_model.json"
        ),
        "calibrator": root / "artifacts/g1/calibrators/helpsteer3_history_logistic.json",
        "allocation": allocation,
        "generated_configs": allocation / "generated_configs.json",
        "integrity": allocation / "input_integrity_validation.json",
        "validation": allocation / "test512_confirmation_validation.json",
        "evaluation": allocation / "test512_confirmation_evaluation.json",
        "evaluation_receipt": allocation / "test512_confirmation_evaluation.receipt.json",
        "secrets_dir": secrets_dir,
        "evaluation_receipt_key": secrets_dir / "evaluation_receipt_hmac.key",
        "generated_config_dir": root / "code/configs/generated" / TEST512_EXPERIMENT_ID,
    }


def _canonical_rows_sha256(rows: list[dict[str, Any]]) -> str:
    payload = json.dumps(
        rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _build_sanitization_manifest(
    paths: dict[str, Path], source_sha256: str, output_sha256: str,
    output_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "status": "completed",
        "experiment_id": TEST512_EXPERIMENT_ID,
        "split": "test",
        "sanitization_rule": TEST512_SANITIZATION_RULE,
        "source_pairs_path": str(paths["source_test_pairs"].resolve()),
        "output_pairs_path": str(paths["test_pairs"].resolve()),
        "source_pairs_sha256": source_sha256,
        "output_pairs_sha256": output_sha256,
        "row_count": len(output_rows),
        "removed_human_label_count": TEST512_PAIR_COUNT,
        "removed_fields": ["human_label"],
        "output_canonical_content_sha256": _canonical_rows_sha256(output_rows),
        "canonical_content_rule": TEST512_CANONICAL_CONTENT_RULE,
        "row_order_preserved": True,
        "pair_ids_preserved": True,
        "historical_human_labels_read": False,
        "label_values_recorded": False,
    }


def sanitize_test512_pairs(root: str | Path) -> dict[str, Any]:
    """Remove only human_label from each source row without recording its value."""
    paths = _paths(root)
    source_path = paths["source_test_pairs"]
    output_path = paths["test_pairs"]
    manifest_path = paths["sanitization_manifest"]
    source_sha256 = sha256_file(source_path)
    source_rows = list(read_jsonl(source_path))
    if len(source_rows) != TEST512_PAIR_COUNT:
        raise ValueError(
            f"Test512 sanitization requires {TEST512_PAIR_COUNT} source rows; found {len(source_rows)}"
        )
    if any("human_label" not in row for row in source_rows):
        raise ValueError("Test512 sanitization requires human_label on every source row")
    if sha256_file(source_path) != source_sha256:
        raise ValueError("Test512 source pairs changed during sanitization")
    output_rows = [
        {key: value for key, value in row.items() if key != "human_label"}
        for row in source_rows
    ]
    output_bytes = "".join(
        json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in output_rows
    ).encode("utf-8")
    output_sha256 = hashlib.sha256(output_bytes).hexdigest()
    manifest = _build_sanitization_manifest(
        paths, source_sha256, output_sha256, output_rows,
    )
    manifest_bytes = json.dumps(
        manifest, indent=2, sort_keys=True, allow_nan=False,
    ).encode("utf-8")
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    if output_path.exists() and sha256_file(output_path) != output_sha256:
        raise ValueError("Refusing to overwrite a different test512 unlabeled pairs file")
    if manifest_path.exists() and sha256_file(manifest_path) != manifest_sha256:
        raise ValueError("Refusing to overwrite a different test512 sanitization manifest")
    if not output_path.exists():
        write_jsonl(output_path, output_rows)
    if not manifest_path.exists():
        write_json(manifest_path, manifest)
    if sha256_file(output_path) != output_sha256 or sha256_file(manifest_path) != manifest_sha256:
        raise RuntimeError("Test512 sanitization output hash verification failed")
    return manifest


def _validate_sanitization(paths: dict[str, Path]) -> dict[str, Any]:
    """Validate dual lineage without parsing the labeled source pairs."""
    source_sha256 = sha256_file(paths["source_test_pairs"])
    output_sha256 = sha256_file(paths["test_pairs"])
    output_rows = list(read_jsonl(paths["test_pairs"]))
    if any("human_label" in row for row in output_rows):
        raise ValueError("Test allocator pairs must not embed human labels")
    expected = _build_sanitization_manifest(
        paths, source_sha256, output_sha256, output_rows,
    )
    manifest_path = paths["sanitization_manifest"]
    actual = read_json(manifest_path)
    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise ValueError(
            f"Test512 sanitization manifest fields mismatch: missing={missing}, extra={extra}"
        )
    for field, expected_value in expected.items():
        if actual[field] != expected_value:
            raise ValueError(f"Test512 sanitization manifest mismatch: {field}")
    return {
        "path": str(manifest_path.resolve()),
        "sha256": sha256_file(manifest_path),
        "source_pairs_sha256": source_sha256,
        "output_pairs_sha256": output_sha256,
        "output_canonical_content_sha256": actual["output_canonical_content_sha256"],
        "row_count": actual["row_count"],
        "removed_human_label_count": actual["removed_human_label_count"],
        "removed_fields": actual["removed_fields"],
        "historical_human_labels_read": False,
        "label_values_recorded": False,
    }


def _load_pairs(
    path: Path, expected_count: int, split: str, reject_embedded_labels: bool = False,
) -> list[dict[str, Any]]:
    rows = list(read_jsonl(path))
    pairs = [canonicalize_pair(row, index) for index, row in enumerate(rows)]
    if len(pairs) != expected_count:
        raise ValueError(f"{split} requires exactly {expected_count} pairs; found {len(pairs)}")
    pair_ids = [pair["pair_id"] for pair in pairs]
    if len(set(pair_ids)) != len(pair_ids) or any(not pair_id for pair_id in pair_ids):
        raise ValueError(f"{split} pair IDs must be unique and nonempty")
    if reject_embedded_labels and any("human_label" in row for row in rows):
        raise ValueError("Test canonical_pairs must not embed human labels; labels are evaluation-only")
    return pairs


def _pair_content_key(pair: dict[str, Any]) -> str:
    # Response order is ignored so an AB/BA-swapped duplicate cannot evade the audit.
    value = {
        "prompt": pair["prompt"],
        "responses": sorted([pair["response_a"], pair["response_b"]]),
    }
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_pair_disjointness(
    test_pairs: list[dict[str, Any]],
    development_pairs: list[dict[str, Any]],
    calibration_pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    test_ids = {pair["pair_id"] for pair in test_pairs}
    content_to_ids: dict[str, list[str]] = {}
    prompt_to_ids: dict[str, list[str]] = {}
    for pair in test_pairs:
        content_to_ids.setdefault(_pair_content_key(pair), []).append(pair["pair_id"])
        prompt_to_ids.setdefault(prompt_key(pair), []).append(pair["pair_id"])
    duplicate_content_ids = sorted(
        pair_id for pair_ids in content_to_ids.values() if len(pair_ids) > 1
        for pair_id in pair_ids
    )
    duplicate_prompt_ids = sorted(
        pair_id for pair_ids in prompt_to_ids.values() if len(pair_ids) > 1
        for pair_id in pair_ids
    )
    if duplicate_content_ids:
        raise ValueError(
            "Test internal pair content duplication is forbidden, including AB/BA swaps: "
            f"pair_id={duplicate_content_ids[:5]}"
        )
    if duplicate_prompt_ids:
        raise ValueError(
            "Test internal prompt duplication is forbidden: "
            f"pair_id={duplicate_prompt_ids[:5]}"
        )
    report: dict[str, Any] = {
        "pair_content_rule": "sha256_prompt_and_order_invariant_sorted_responses_v1",
        "prompt_rule": "existing_prompt_key_sha256_v1",
        "test_internal": {
            "pair_count": len(test_pairs),
            "unique_pair_content_count": len(content_to_ids),
            "unique_prompt_count": len(prompt_to_ids),
            "independent": True,
        },
        "splits": {},
    }
    for split, other_pairs in (
        ("development", development_pairs), ("calibration", calibration_pairs),
    ):
        other_ids = {pair["pair_id"] for pair in other_pairs}
        other_content = {_pair_content_key(pair) for pair in other_pairs}
        other_prompts = {prompt_key(pair) for pair in other_pairs}
        id_overlap = sorted(test_ids & other_ids)
        content_overlap = sorted(
            pair["pair_id"] for pair in test_pairs if _pair_content_key(pair) in other_content
        )
        prompt_overlap = sorted(
            pair["pair_id"] for pair in test_pairs if prompt_key(pair) in other_prompts
        )
        if id_overlap or content_overlap or prompt_overlap:
            raise ValueError(
                f"Test/{split} pair overlap is forbidden: "
                f"pair_id={id_overlap[:5]}, content={content_overlap[:5]}, "
                f"prompt={prompt_overlap[:5]}"
            )
        report["splits"][split] = {
            "pair_id_overlap_count": 0,
            "pair_content_overlap_count": 0,
            "prompt_overlap_count": 0,
            "disjoint": True,
        }
    return report


def _assert_no_forbidden_config_keys(value: Any, path: str = "config") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = str(key).lower()
            if normalized in _LABEL_KEYS:
                raise ValueError(f"Test labels are forbidden in allocator configuration: {path}.{key}")
            if normalized in _SENSITIVITY_KEYS:
                raise ValueError(f"Sensitivity is forbidden in test512 confirmation: {path}.{key}")
            _assert_no_forbidden_config_keys(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_no_forbidden_config_keys(child, f"{path}[{index}]")


def _validate_collection(
    paths: dict[str, Path], pairs: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    config = read_json(paths["collection_config"])
    source_config = read_json(paths["source_collection_config"])
    if config != source_config:
        raise ValueError("Test collection config snapshot differs from the source server config")
    validate_collection_config(config)
    if (
        config.get("expected_pair_count") != TEST512_PAIR_COUNT
        or config.get("votes_per_pair_per_judge") != TEST512_VOTES_PER_PAIR_PER_JUDGE
        or config.get("seed") != TEST512_RANDOM_SEED
        or set(config.get("judges", {})) != {"cheap", "strong"}
    ):
        raise ValueError("Test collection config does not match the frozen 512x2x8 seed13 protocol")
    if Path(config["pairs_path"]).resolve() != paths["source_test_pairs"].resolve():
        raise ValueError("Test collection config pairs_path must bind the labeled source pairs")
    if Path(config["output_dir"]).resolve() != paths["collection"].resolve():
        raise ValueError("Test collection config output_dir does not match the test512 vote bank")

    pairs_sha256 = sha256_file(paths["source_test_pairs"])
    votes_sha256 = sha256_file(paths["votes"])
    manifest_path = paths["collection_manifest"]
    manifest = read_json(manifest_path)
    pair_ids = {pair["pair_id"] for pair in pairs}
    signature = stable_id(
        "vote_collection", {"config": config, "pairs_sha256": pairs_sha256}, length=64,
    )
    expected_manifest = {
        "status": "completed",
        "valid_panel_ready": True,
        "valid_all_groups_balanced": True,
        "collection_signature": signature,
        "task": config["task"],
        "pairs_path": str(paths["source_test_pairs"].resolve()),
        "pairs_sha256": pairs_sha256,
        "pair_count": TEST512_PAIR_COUNT,
        "planned_vote_count": TEST512_VOTE_COUNT,
        "planned_distinct_vote_count": TEST512_VOTE_COUNT,
        "valid_vote_count": TEST512_VOTE_COUNT,
        "valid_attempt_count": TEST512_VOTE_COUNT,
        "votes_per_pair_per_judge": TEST512_VOTES_PER_PAIR_PER_JUDGE,
        "judges": config["judges"],
        "sampling": config["sampling"],
        "chat_template_kwargs": config.get("chat_template_kwargs", {}),
        "cost_unit": "gpu_hour",
    }
    for field, expected in expected_manifest.items():
        if manifest.get(field) != expected:
            raise ValueError(f"Test collection manifest mismatch: {field}")
    valid_output = manifest.get("outputs", {}).get("valid_votes", {})
    if (
        Path(valid_output.get("path", "")).resolve() != paths["votes"].resolve()
        or valid_output.get("sha256") != votes_sha256
    ):
        raise ValueError("Test collection valid_votes path/hash does not match the vote bank")

    votes = load_votes(paths["votes"], pair_ids)
    if len(votes) != TEST512_VOTE_COUNT:
        raise ValueError(f"Test512 requires {TEST512_VOTE_COUNT} valid votes; found {len(votes)}")
    panel = validate_complete_panel(votes, pair_ids, {"cheap", "strong"})
    if panel["votes_per_pair_judge"] != TEST512_VOTES_PER_PAIR_PER_JUDGE:
        raise ValueError("Test512 requires exactly eight valid votes per pair and judge")
    expected_samples = {
        (pair_id, judge, sample_index)
        for pair_id in pair_ids for judge in ("cheap", "strong") for sample_index in range(8)
    }
    actual_samples = {
        (vote["pair_id"], vote["judge_id"], vote["sample_index"]) for vote in votes
    }
    if actual_samples != expected_samples:
        raise ValueError("Test512 vote panel must contain sample_index 0..7 for every pair/judge")
    for vote in votes:
        judge = vote["judge_id"]
        engine = config["judges"][judge]
        sample_index = vote["sample_index"]
        expected_order = "AB" if sample_index % 2 == 0 else "BA"
        if (
            vote["vote_id"] != _vote_id(vote["pair_id"], judge, sample_index)
            or vote["order"] != expected_order
            or vote.get("valid", True) is not True
            or vote.get("model") != engine["model"]
            or vote.get("model_revision") != engine["revision"]
            or vote.get("gpu_count") != engine.get("tensor_parallel_size", 1)
            or vote.get("collection_signature") != signature
        ):
            raise ValueError(f"Test vote identity/model/order/signature mismatch: {vote['vote_id']}")
        if not isinstance(vote.get("input_tokens"), int) or isinstance(vote["input_tokens"], bool):
            raise ValueError(f"Test vote lacks pre-reveal input_tokens: {vote['vote_id']}")
        if vote["cost_unit"] != "gpu_hour" or vote["cost"] <= 0:
            raise ValueError(f"Test vote lacks a complete positive measured GPU-hour cost: {vote['vote_id']}")
    total_valid_cost = math.fsum(float(vote["cost"]) for vote in votes)
    measured_valid = float(manifest.get("measured_valid_generation_gpu_hours", "nan"))
    if not math.isclose(measured_valid, total_valid_cost, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("Test valid vote costs do not reconcile with the collection manifest")
    cheap_b0 = math.fsum(float(vote["cost"]) for vote in votes if vote["judge_id"] == "cheap")
    if not math.isfinite(cheap_b0) or cheap_b0 <= 0:
        raise ValueError("Test512 measured cheap-vote B0 must be finite and positive")
    evidence = {
        "collection_signature": signature,
        "collection_manifest_sha256": sha256_file(manifest_path),
        "collection_config_sha256": sha256_file(paths["collection_config"]),
        "source_collection_config_sha256": sha256_file(paths["source_collection_config"]),
        "valid_votes_sha256": votes_sha256,
        "valid_vote_count": len(votes),
        "unique_vote_id_count": len({vote["vote_id"] for vote in votes}),
        "sample_indices_per_pair_judge": list(range(8)),
        "ab_votes_per_pair_judge": 4,
        "ba_votes_per_pair_judge": 4,
        "complete_ab_ba_panel": True,
        "valid_costs_complete": True,
        "measured_valid_generation_gpu_hours": total_valid_cost,
        "b0_gpu_hours": cheap_b0,
        "judge_engines": config["judges"],
    }
    return evidence, {"config": config, "manifest": manifest}


def validate_test512_inputs(root: str | Path) -> dict[str, Any]:
    """Revalidate all non-label inputs; no test-label path is opened here."""
    paths = _paths(root)
    test_pairs = _load_pairs(paths["test_pairs"], TEST512_PAIR_COUNT, "test", True)
    development_pairs = _load_pairs(
        paths["development_pairs"], TEST512_PAIR_COUNT, "development",
    )
    calibration_pairs = _load_pairs(paths["calibration_pairs"], 1024, "calibration")
    overlap = _validate_pair_disjointness(test_pairs, development_pairs, calibration_pairs)
    sanitization = _validate_sanitization(paths)
    collection, _ = _validate_collection(paths, test_pairs)

    calibrator_path = paths["calibrator"]
    calibrator = read_json(calibrator_path)
    training_pair_ids = calibrator.get("training_pair_ids")
    calibration_pair_ids = sorted(pair["pair_id"] for pair in calibration_pairs)
    if (
        calibrator.get("fit_split") != "calibration"
        or calibrator.get("calibrator_type") != CALIBRATOR_TYPE
        or calibrator.get("reference_type") != "historical_human"
        or training_pair_ids != calibration_pair_ids
    ):
        raise ValueError("Test512 requires the frozen history calibrator fitted on calibration1024")
    if calibrator.get("votes_sha256") != sha256_file(paths["calibration_votes"]):
        raise ValueError("Frozen calibrator votes hash does not match final calibration votes")
    if calibrator.get("labels_sha256") != sha256_file(paths["calibration_labels"]):
        raise ValueError("Frozen calibrator labels hash does not match replacement calibration labels")
    test_pair_ids = {pair["pair_id"] for pair in test_pairs}
    if test_pair_ids.intersection(training_pair_ids):
        raise ValueError("Frozen calibrator training pairs overlap test pairs")
    load_calibrators(calibrator_path)

    cost_model_path = paths["cost_model"]
    cost_model = load_deployment_cost_model(cost_model_path).payload
    if (
        cost_model.get("measurement_scope") != OFFLINE_BATCH_MEASUREMENT_SCOPE
        or cost_model.get("cost_unit") != "gpu_hour"
        or cost_model.get("fit_split") != "calibration"
        or cost_model.get("status") != "frozen"
    ):
        raise ValueError("Test512 requires the frozen calibration1024 offline batch cost model")
    if cost_model.get("calibration_votes_sha256") != sha256_file(paths["calibration_votes"]):
        raise ValueError("Frozen cost model calibration1024 vote hash does not match its input")

    return {
        "schema_version": 1,
        "status": "passed",
        "experiment_id": TEST512_EXPERIMENT_ID,
        "split": "test",
        "pair_count": TEST512_PAIR_COUNT,
        "judge_ids": ["cheap", "strong"],
        "valid_vote_count": TEST512_VOTE_COUNT,
        "overlap_validation": overlap,
        "sanitization": sanitization,
        "collection": collection,
        "cost_model": {
            "path": str(cost_model_path.resolve()),
            "sha256": sha256_file(cost_model_path),
            "measurement_scope": OFFLINE_BATCH_MEASUREMENT_SCOPE,
            "fit_split": "calibration",
            "calibration_votes_path": str(paths["calibration_votes"].resolve()),
            "calibration_votes_sha256": sha256_file(paths["calibration_votes"]),
            "refitted_for_test": False,
        },
        "calibrator": {
            "path": str(calibrator_path.resolve()),
            "sha256": sha256_file(calibrator_path),
            "calibrator_type": CALIBRATOR_TYPE,
            "fit_split": "calibration",
            "training_pair_count": len(training_pair_ids),
            "votes_sha256": calibrator["votes_sha256"],
            "labels_sha256": calibrator["labels_sha256"],
            "refitted_for_test": False,
        },
        "input_paths": {
            "source_test_pairs": str(paths["source_test_pairs"].resolve()),
            "unlabeled_test_pairs": str(paths["test_pairs"].resolve()),
            "sanitization_manifest": str(paths["sanitization_manifest"].resolve()),
            "development_pairs": str(paths["development_pairs"].resolve()),
            "calibration_pairs": str(paths["calibration_pairs"].resolve()),
            "votes": str(paths["votes"].resolve()),
            "collection_manifest": str(paths["collection_manifest"].resolve()),
            "collection_config": str(paths["collection_config"].resolve()),
            "source_collection_config": str(paths["source_collection_config"].resolve()),
        },
        "input_hashes": {
            "source_test_pairs": sha256_file(paths["source_test_pairs"]),
            "unlabeled_test_pairs": sha256_file(paths["test_pairs"]),
            "sanitization_manifest": sha256_file(paths["sanitization_manifest"]),
            "development_pairs": sha256_file(paths["development_pairs"]),
            "calibration_pairs": sha256_file(paths["calibration_pairs"]),
            "votes": sha256_file(paths["votes"]),
            "collection_manifest": sha256_file(paths["collection_manifest"]),
            "collection_config": sha256_file(paths["collection_config"]),
            "source_collection_config": sha256_file(paths["source_collection_config"]),
        },
        "b0_name": TEST512_B0_NAME,
        "b0_measurement_scope": TEST512_B0_MEASUREMENT_SCOPE,
        "b0_gpu_hours": collection["b0_gpu_hours"],
        "b0_definition": (
            "Sum of the eight measured valid cheap-vote GPU-hour costs on every test512 pair; "
            "development B0, fingerprint, and run_id are not inherited."
        ),
        "test_labels_read": False,
        "label_access_scope": "final_evaluation_only_after_complete_runs_audits_and_integrity",
    }


def _fingerprint(fields: dict[str, Any]) -> str:
    return stable_id("test512_confirmation_budget_v1", fields, length=64)[len("test512_confirmation_budget_v1") + 1:]


def _validate_manifest_scope(manifest: dict[str, Any]) -> None:
    if (
        manifest.get("status") != "prepared_offline_replay"
        or manifest.get("experiment_id") != TEST512_EXPERIMENT_ID
        or manifest.get("split") != "test"
        or manifest.get("primary_methods") != list(TEST512_PRIMARY_METHODS)
        or manifest.get("methods") != list(TEST512_PRIMARY_METHODS)
        or manifest.get("budget_ids") != list(TEST512_BUDGET_IDS)
        or manifest.get("diagnostic_methods") != []
        or manifest.get("selection_rule") != TEST512_CONFIRMATION_RULE
    ):
        raise ValueError("Generated configs do not match the frozen test512 confirmation scope")
    runs = manifest.get("runs", [])
    expected = {
        (budget_id, method) for budget_id in TEST512_BUDGET_IDS
        for method in TEST512_PRIMARY_METHODS
    }
    actual = [(run.get("budget_id"), run.get("method")) for run in runs]
    if len(runs) != 4 or set(actual) != expected or len(set(actual)) != 4:
        raise ValueError("Test512 confirmation requires exactly four primary runs and no other methods")
    run_ids = []
    for run in runs:
        if (
            run.get("experiment_id") != TEST512_EXPERIMENT_ID
            or run.get("screening_role") != TEST512_SCREENING_ROLE
            or run.get("cost_mode") != "non_oracle_calibrated"
            or run.get("information_weight_mode") != "equal"
        ):
            raise ValueError("Test512 manifest contains a non-primary or invalid run variant")
        run_ids.append(generated_allocation_run_id(run))
    if len(set(run_ids)) != 4:
        raise ValueError("Test512 generated run IDs must be unique")


def _fresh_integrity(paths: dict[str, Path], manifest: dict[str, Any]) -> dict[str, Any]:
    integrity_path = Path(manifest.get("input_integrity_path", paths["integrity"]))
    if integrity_path.resolve() != paths["integrity"].resolve():
        raise ValueError("Test512 integrity report path is outside the isolated experiment")
    if sha256_file(integrity_path) != manifest.get("input_integrity_sha256"):
        raise ValueError("Test512 input-integrity report hash mismatch")
    frozen = read_json(integrity_path)
    current = validate_test512_inputs(paths["root"])
    if current != frozen:
        raise ValueError("Test512 non-label inputs changed after preparation")
    return current


def _validate_generated_config(
    config: dict[str, Any], run: dict[str, Any], manifest: dict[str, Any],
    integrity: dict[str, Any],
) -> None:
    _assert_no_forbidden_config_keys(config)
    method = run["method"]
    budget_id = run["budget_id"]
    scale = TEST512_BUDGET_SCALES[TEST512_BUDGET_IDS.index(budget_id)]
    expected_run_id = generated_allocation_run_id(run)
    expected = {
        "experiment_id": TEST512_EXPERIMENT_ID,
        "split": "test",
        "run_id": expected_run_id,
        "method": method,
        "budget_id": budget_id,
        "budget_scale": scale,
        "b0_name": TEST512_B0_NAME,
        "b0_measurement_scope": TEST512_B0_MEASUREMENT_SCOPE,
        "b0_gpu_hours": integrity["b0_gpu_hours"],
        "budget_fingerprint": run["budget_fingerprint"],
        "screening_role": TEST512_SCREENING_ROLE,
        "cost_mode": "non_oracle_calibrated",
        "information_weight_mode": "equal",
        "cost_model_sha256": integrity["cost_model"]["sha256"],
        "cost_model_scope": OFFLINE_BATCH_MEASUREMENT_SCOPE,
        "calibrator_sha256": integrity["calibrator"]["sha256"],
        "default_judge": "cheap",
        "strong_judge": "strong",
        "initial_votes_per_pair": 2,
        "max_votes_per_pair_per_judge": 8,
        "selection_cost_per_action": TEST512_SELECTION_COST,
        "random_seed": TEST512_RANDOM_SEED,
        "nonpositive_score_action": "continue",
        "beta_prior": 1.0,
        "cost_unit": "gpu_hour",
    }
    for field, value in expected.items():
        if config.get(field) != value:
            raise ValueError(f"Test512 generated config mismatch for {expected_run_id}: {field}")
    if config.get("run_id") != run.get("run_id"):
        raise ValueError("Test512 config and manifest run_id mismatch")
    if not math.isclose(float(config.get("budget", "nan")), integrity["b0_gpu_hours"] * scale):
        raise ValueError("Test512 budget is not the frozen scale times recomputed test B0")
    if config.get("judges") != {
        "cheap": {"information_weight": 1.0}, "strong": {"information_weight": 1.0},
    }:
        raise ValueError("Test512 judge weights are frozen to equal w=1")
    if method == RANDOM_STRONG_CAP2_METHOD:
        if config.get("max_allocation_strong_votes_per_pair") != 2:
            raise ValueError("Test512 cap2 must remain capped at two allocation strong votes per pair")
    elif "max_allocation_strong_votes_per_pair" in config:
        raise ValueError("Uncapped random_strong_vote must not inherit the cap2 setting")
    for field, path_key in (
        ("pairs_path", "unlabeled_test_pairs"), ("votes_path", "votes"),
        ("collection_manifest_path", "collection_manifest"),
        ("vote_collection_config_path", "collection_config"),
        ("cost_model_path", "cost_model"), ("calibrator_path", "calibrator"),
    ):
        expected_path = (
            integrity["cost_model"]["path"] if path_key == "cost_model" else
            integrity["calibrator"]["path"] if path_key == "calibrator" else
            integrity["input_paths"][path_key]
        )
        if Path(config.get(field, "")).resolve() != Path(expected_path).resolve():
            raise ValueError(f"Test512 config path mismatch: {field}")
    if config.get("vote_collection_config_sha256") != integrity["collection"]["collection_config_sha256"]:
        raise ValueError("Test512 vote-collection config hash mismatch")
    metadata = config.get("run_metadata", {})
    if (
        metadata.get("experiment_id") != TEST512_EXPERIMENT_ID
        or metadata.get("split") != "test"
        or metadata.get("b0_gpu_hours") != integrity["b0_gpu_hours"]
        or metadata.get("budget_fingerprint") != run["budget_fingerprint"]
        or metadata.get("source_test_pairs_sha256") != integrity["input_hashes"]["source_test_pairs"]
        or metadata.get("unlabeled_test_pairs_sha256") != integrity["input_hashes"]["unlabeled_test_pairs"]
        or metadata.get("sanitization_manifest_sha256") != integrity["input_hashes"]["sanitization_manifest"]
    ):
        raise ValueError("Test512 ledger run_metadata does not match isolated test lineage")


def _validate_offline_run_credentials(
    report_run: dict[str, Any], manifest_run: dict[str, Any], config: dict[str, Any],
) -> None:
    """Validate one completed offline run without reading human labels."""
    run_id = generated_allocation_run_id(manifest_run)
    if report_run.get("run_id") != run_id or manifest_run.get("run_id") != run_id:
        raise ValueError("Test512 credential run_id does not match its frozen identity")
    expected_identity = {
        "experiment_id": TEST512_EXPERIMENT_ID,
        "method": manifest_run["method"],
        "budget_id": manifest_run["budget_id"],
        "variant_id": manifest_run["variant_id"],
        "cost_mode": manifest_run["cost_mode"],
        "information_weight_mode": manifest_run["information_weight_mode"],
        "screening_role": manifest_run["screening_role"],
        "execution_mode": "offline_replay",
        "status": "completed_offline_replay",
        "action_audit": "passed",
        "validation_status": "passed",
        "cost_model_sha256": manifest_run["cost_model_sha256"],
        "cost_model_scope": manifest_run["cost_model_scope"],
        "budget_fingerprint": manifest_run["budget_fingerprint"],
    }
    for field, expected in expected_identity.items():
        if report_run.get(field) != expected:
            raise ValueError(f"Test512 validation-row identity mismatch for {run_id}: {field}")
    config_path = Path(manifest_run["config_path"])
    output_dir = Path(manifest_run["output_dir"])
    if Path(report_run.get("config_path", "")).resolve() != config_path.resolve():
        raise ValueError(f"Test512 validation-row config path mismatch for {run_id}")
    if Path(report_run.get("output_dir", "")).resolve() != output_dir.resolve():
        raise ValueError(f"Test512 validation-row output path mismatch for {run_id}")

    artifact_paths = {
        "summary": output_dir / "allocation_summary.json",
        "cost_ledger": output_dir / "cost_ledger.json",
        "labels": output_dir / "labels.jsonl",
        "trace": output_dir / "allocation_trace.jsonl",
        "action_audit": output_dir / "action_audit.json",
    }
    artifact_hashes = {
        name: sha256_file(path) for name, path in artifact_paths.items()
    }
    for name, digest in artifact_hashes.items():
        if report_run.get(f"{name}_sha256") != digest:
            raise ValueError(f"Test512 {name} hash mismatch for {run_id}")
    summary = read_json(artifact_paths["summary"])
    ledger = read_json(artifact_paths["cost_ledger"])
    if (
        summary.get("status") != "completed_offline_replay"
        or summary.get("method") != manifest_run["method"]
        or summary.get("cost_mode") != manifest_run["cost_mode"]
        or summary.get("information_weight_mode") != manifest_run["information_weight_mode"]
        or summary.get("screening_role") != TEST512_SCREENING_ROLE
        or summary.get("cost_model_sha256") != manifest_run["cost_model_sha256"]
        or summary.get("pair_count") != TEST512_PAIR_COUNT
        or Path(summary.get("config_path", "")).resolve() != config_path.resolve()
        or summary.get("cost_ledger") != ledger
    ):
        raise ValueError(f"Test512 summary identity or ledger mismatch for {run_id}")
    if not math.isclose(
        float(summary.get("budget", "nan")), float(config["budget"]),
        rel_tol=0.0, abs_tol=1e-12,
    ):
        raise ValueError(f"Test512 summary budget mismatch for {run_id}")
    if (
        ledger.get("status") != "complete"
        or ledger.get("run_id") != run_id
        or ledger.get("method") != manifest_run["method"]
        or ledger.get("execution_mode") != "offline_replay"
        or ledger.get("cost_unit") != "gpu_hour"
        or ledger.get("run_metadata") != config.get("run_metadata", {})
    ):
        raise ValueError(f"Test512 cost-ledger identity mismatch for {run_id}")
    # Offline summary spent is the frozen revealed-vote + selection budget;
    # the full ledger additionally contains controller cost. The recomputed
    # action audit below owns that ledger reconciliation.
    if (
        not math.isclose(
            float(report_run.get("spent", "nan")), float(summary["spent"]),
            rel_tol=0.0, abs_tol=1e-12,
        )
        or report_run.get("revealed_vote_count") != summary.get("revealed_vote_count")
    ):
        raise ValueError(f"Test512 summary/report measurement mismatch for {run_id}")

    # Recompute the action-level audit rather than trusting its status JSON.
    recomputed_audit = audit_offline_actions(
        config_path, artifact_paths["summary"], artifact_paths["trace"],
    )
    if read_json(artifact_paths["action_audit"]) != recomputed_audit:
        raise ValueError(f"Test512 stored action audit is stale or forged for {run_id}")
    audit_hashes = recomputed_audit.get("input_hashes", {})
    if (
        recomputed_audit.get("status") != "passed"
        or recomputed_audit.get("method") != manifest_run["method"]
        or audit_hashes.get("config") != sha256_file(config_path)
        or audit_hashes.get("summary") != artifact_hashes["summary"]
        or audit_hashes.get("trace") != artifact_hashes["trace"]
    ):
        raise ValueError(f"Test512 action-audit references mismatch for {run_id}")

    pair_ids = {
        pair["pair_id"] for pair in _load_pairs(
            Path(config["pairs_path"]), TEST512_PAIR_COUNT, "test", True,
        )
    }
    labels = list(read_jsonl(artifact_paths["labels"]))
    if (
        len(labels) != TEST512_PAIR_COUNT
        or {row.get("pair_id") for row in labels} != pair_ids
        or any(row.get("method") != manifest_run["method"] or "human_label" in row for row in labels)
    ):
        raise ValueError(f"Test512 preference-label artifact is incomplete for {run_id}")


def _evaluation_receipt_path(paths: dict[str, Path], evaluation_path: Path) -> Path:
    if evaluation_path.resolve() == paths["evaluation"].resolve():
        return paths["evaluation_receipt"]
    return evaluation_path.with_name(evaluation_path.name + ".receipt.json")


def _evaluation_receipt_key_id(key: bytes) -> str:
    digest = hashlib.sha256(b"test512-evaluation-receipt-key-id-v1\0" + key).hexdigest()
    return f"sha256:{digest}"


def _validate_posix_secret_path(key_path: Path) -> None:
    """Require a private directory and a current-user-owned 0600 key on POSIX."""
    if os.name != "posix":
        return
    for path, expected_mode, kind in (
        (key_path.parent, 0o700, "directory"),
        (key_path, 0o600, "key file"),
    ):
        metadata = path.lstat()
        expected_file_type = stat.S_ISDIR if kind == "directory" else stat.S_ISREG
        if not expected_file_type(metadata.st_mode):
            raise ValueError(f"Test512 receipt {kind} must not be a symlink or special file")
        if metadata.st_uid != os.geteuid():
            raise ValueError(f"Test512 receipt {kind} must be owned by the current user")
        actual_mode = stat.S_IMODE(metadata.st_mode)
        if actual_mode != expected_mode:
            raise ValueError(
                f"Test512 receipt {kind} must have mode {expected_mode:04o}; got {actual_mode:04o}"
            )


def _load_evaluation_receipt_key(root: str | Path) -> tuple[bytes, str]:
    """Load the preinitialized secret without ever including it in returned metadata."""
    key_path = _paths(root)["evaluation_receipt_key"]
    _validate_posix_secret_path(key_path)
    key = key_path.read_bytes()
    if len(key) < TEST512_EVALUATION_RECEIPT_KEY_BYTES:
        raise ValueError("Test512 evaluation receipt key must contain at least 32 random bytes")
    return key, _evaluation_receipt_key_id(key)


def initialize_test512_evaluation_receipt_key(root: str | Path) -> dict[str, Any]:
    """Create the independent receipt trust anchor before final evaluation.

    The key is 32 cryptographically random bytes in a dedicated secrets directory.
    Existing keys are never replaced. POSIX uses a 0700 directory and a 0600,
    current-user-owned regular file. No evaluation or human-label file is accessed.
    """
    paths = _paths(root)
    key_path = paths["evaluation_receipt_key"]
    if key_path.exists() or key_path.is_symlink():
        raise FileExistsError("Test512 evaluation receipt key already exists; refusing replacement")
    key_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "posix":
        os.chmod(key_path.parent, 0o700)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(key_path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(secrets.token_bytes(TEST512_EVALUATION_RECEIPT_KEY_BYTES))
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        key_path.unlink(missing_ok=True)
        raise
    if os.name == "posix":
        os.chmod(key_path, 0o600)
    _, key_id = _load_evaluation_receipt_key(root)
    return {
        "status": "initialized",
        "experiment_id": TEST512_EXPERIMENT_ID,
        "algorithm": TEST512_EVALUATION_RECEIPT_ALGORITHM,
        "key_id": key_id,
        "key_path": str(key_path.resolve()),
        "key_bytes": TEST512_EVALUATION_RECEIPT_KEY_BYTES,
        "test_labels_read": False,
    }


def _evaluation_receipt_payload(evaluation_sha256: str, key_id: str) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "receipt_type": TEST512_EVALUATION_RECEIPT_TYPE,
        "algorithm": TEST512_EVALUATION_RECEIPT_ALGORITHM,
        "experiment_id": TEST512_EXPERIMENT_ID,
        "key_id": key_id,
        "evaluation_sha256": evaluation_sha256,
    }


def _evaluation_receipt_signature(payload: dict[str, Any], key: bytes) -> str:
    message = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")
    return hmac.new(key, message, hashlib.sha256).hexdigest()


def _write_test512_evaluation_receipt(
    root: str | Path, evaluation_path: str | Path | None = None,
) -> dict[str, Any]:
    """Sign a completely written evaluation; callers must never use this as a gate."""
    paths = _paths(root)
    evaluation_path = Path(evaluation_path) if evaluation_path is not None else paths["evaluation"]
    key, key_id = _load_evaluation_receipt_key(root)
    payload = _evaluation_receipt_payload(sha256_file(evaluation_path), key_id)
    receipt = {**payload, "signature": _evaluation_receipt_signature(payload, key)}
    write_json(_evaluation_receipt_path(paths, evaluation_path), receipt)
    return receipt


def validate_test512_evaluation_receipt(
    root: str | Path, evaluation_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify the independent HMAC trust anchor without reading human labels.

    This prevents single-file evaluation/receipt forgery by an attacker without
    the key. It does not claim protection from an attacker who possesses the key
    or completely controls the account. Missing, malformed, or mismatched files
    and insecure POSIX key permissions all fail closed.
    """
    paths = _paths(root)
    evaluation_path = Path(evaluation_path) if evaluation_path is not None else paths["evaluation"]
    receipt_path = _evaluation_receipt_path(paths, evaluation_path)
    receipt = read_json(receipt_path)
    key, key_id = _load_evaluation_receipt_key(root)
    expected = _evaluation_receipt_payload(sha256_file(evaluation_path), key_id)
    for field, value in expected.items():
        if receipt.get(field) != value:
            raise ValueError(f"Test512 evaluation receipt mismatch: {field}")
    signature = receipt.get("signature")
    expected_signature = _evaluation_receipt_signature(expected, key)
    if not isinstance(signature, str) or not hmac.compare_digest(signature, expected_signature):
        raise ValueError("Test512 evaluation receipt signature is invalid")
    return {
        "status": "passed",
        "experiment_id": TEST512_EXPERIMENT_ID,
        "evaluation_sha256": expected["evaluation_sha256"],
        "key_id": key_id,
        "receipt": receipt,
        "test_labels_read": False,
    }


def validate_test512_confirmation_evidence(
    root: str | Path, evaluation_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate the complete offline credential chain without test human labels.

    This authenticates non-label inputs, all four runs, and their action audits.
    It deliberately never reads or hashes ``historical_human_labels``. When an
    evaluation is supplied, its report/manifest hashes must match current files
    and its exact bytes must carry a valid independently keyed HMAC receipt.
    """
    paths = _paths(root)
    manifest = read_json(paths["generated_configs"])
    _validate_manifest_scope(manifest)
    report = read_json(paths["validation"])
    integrity = _fresh_integrity(paths, manifest)
    expected_ids = sorted(generated_allocation_run_id(run) for run in manifest["runs"])
    if (
        report.get("schema_version") != 1
        or report.get("experiment_id") != TEST512_EXPERIMENT_ID
        or report.get("split") != "test"
        or report.get("execution_mode") != "offline_replay"
        or report.get("online_execution") is not False
        or report.get("status") != "completed_offline_action_validated"
        or report.get("invocation_status") != "completed"
        or report.get("validation_status") != "validated"
        or report.get("confirmation_status") != "ready_for_final_evaluation"
        or sorted(report.get("expected_run_ids", [])) != expected_ids
        or sorted(report.get("completed_run_ids", [])) != expected_ids
        or report.get("failed_run_ids") != []
        or report.get("missing_run_ids") != []
        or report.get("expected_run_count") != 4
        or report.get("completed_run_count") != 4
        or report.get("test_labels_read") is not False
    ):
        raise ValueError("Test512 offline validation report is not complete and validated")
    rows = report.get("runs", [])
    if len(rows) != 4 or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Test512 credential chain requires exactly four validation rows")
    report_runs = {}
    for row in rows:
        run_id = row.get("run_id")
        if run_id in report_runs:
            raise ValueError(f"Duplicate Test512 validation row: {run_id}")
        report_runs[run_id] = row
    if set(report_runs) != set(expected_ids):
        raise ValueError("Test512 validation rows contain unknown or missing run identities")
    manifest_runs = {
        generated_allocation_run_id(run): run for run in manifest["runs"]
    }
    for run_id in expected_ids:
        manifest_run = manifest_runs[run_id]
        config = read_json(manifest_run["config_path"])
        _validate_generated_config(config, manifest_run, manifest, integrity)
        _validate_offline_run_credentials(report_runs[run_id], manifest_run, config)

    evaluation = None
    receipt_validation = None
    if evaluation_path is not None:
        evaluation_path = Path(evaluation_path)
        if evaluation_path.resolve() != paths["evaluation"].resolve():
            raise ValueError("Test512 confirmation evaluation path is outside the frozen experiment")
        evaluation = read_json(evaluation_path)
        input_hashes = evaluation.get("input_hashes", {})
        if (
            evaluation.get("status") not in {
                "complete_confirmation_replicated", "complete_confirmation_not_replicated",
            }
            or evaluation.get("experiment_id") != TEST512_EXPERIMENT_ID
            or evaluation.get("split") != "test"
            or evaluation.get("execution_mode") != "offline_replay"
            or evaluation.get("evaluation_scope") != "test512_offline_replay_training_label_brier_only"
            or evaluation.get("pair_count") != TEST512_PAIR_COUNT
            or evaluation.get("primary_methods") != list(TEST512_PRIMARY_METHODS)
            or evaluation.get("diagnostic_methods") != []
            or evaluation.get("selection_rule") != TEST512_CONFIRMATION_RULE
            or evaluation.get("input_integrity_sha256") != manifest["input_integrity_sha256"]
            or input_hashes.get("validation_report") != sha256_file(paths["validation"])
            or input_hashes.get("generated_configs") != sha256_file(paths["generated_configs"])
            or input_hashes.get("source_test_pairs") != integrity["input_hashes"]["source_test_pairs"]
            or input_hashes.get("unlabeled_test_pairs") != integrity["input_hashes"]["unlabeled_test_pairs"]
            or input_hashes.get("sanitization_manifest") != integrity["input_hashes"]["sanitization_manifest"]
            or input_hashes.get("votes") != integrity["input_hashes"]["votes"]
        ):
            raise ValueError("Test512 evaluation does not reference the current complete offline evidence")
        # Current hashes alone are self-asserted. The independent HMAC receipt is
        # the trust anchor proving this exact file came from completed evaluation.
        receipt_validation = validate_test512_evaluation_receipt(root, evaluation_path)
    return {
        "status": "passed",
        "paths": paths,
        "manifest": manifest,
        "report": report,
        "integrity": integrity,
        "report_runs": report_runs,
        "manifest_runs": manifest_runs,
        "evaluation": evaluation,
        "evaluation_receipt_validation": receipt_validation,
        "test_labels_read": False,
    }


def prepare_test512_confirmation(root: str | Path) -> dict[str, Any]:
    """Prepare four isolated configs only after every non-label input passes."""
    paths = _paths(root)
    if paths["generated_configs"].exists():
        raise ValueError("Test512 generated_configs already exists; refusing implicit overwrite")
    integrity = validate_test512_inputs(root)
    write_json(paths["integrity"], integrity)
    integrity_sha256 = sha256_file(paths["integrity"])
    cost_model = load_deployment_cost_model(paths["cost_model"]).payload
    fingerprint = _fingerprint({
        "experiment_id": TEST512_EXPERIMENT_ID,
        "protocol": TEST512_CONFIRMATION_RULE["rule_id"],
        "source_test_pairs_sha256": integrity["input_hashes"]["source_test_pairs"],
        "unlabeled_test_pairs_sha256": integrity["input_hashes"]["unlabeled_test_pairs"],
        "sanitization_manifest_sha256": integrity["input_hashes"]["sanitization_manifest"],
        "votes_sha256": integrity["input_hashes"]["votes"],
        "collection_manifest_sha256": integrity["collection"]["collection_manifest_sha256"],
        "collection_config_sha256": integrity["collection"]["collection_config_sha256"],
        "cost_model_sha256": integrity["cost_model"]["sha256"],
        "cost_model_scope": OFFLINE_BATCH_MEASUREMENT_SCOPE,
        "calibrator_sha256": integrity["calibrator"]["sha256"],
        "b0_name": TEST512_B0_NAME,
        "b0_gpu_hours": integrity["b0_gpu_hours"],
        "budget_ids": list(TEST512_BUDGET_IDS),
        "initial_votes_per_pair": 2,
        "initialization_judge": "cheap",
        "random_seed": TEST512_RANDOM_SEED,
        "max_votes_per_pair_per_judge": 8,
        "selection_cost_per_action": TEST512_SELECTION_COST,
        "bound_rule": cost_model["cost_bound_rule"],
    })
    runs = []
    for budget_id, scale in zip(TEST512_BUDGET_IDS, TEST512_BUDGET_SCALES):
        variant_id = "non_oracle_calibrated__equal"
        for method in TEST512_PRIMARY_METHODS:
            output_dir = paths["allocation"] / budget_id / variant_id / method
            config_path = paths["generated_config_dir"] / budget_id / variant_id / f"{method}.json"
            run = {
                "experiment_id": TEST512_EXPERIMENT_ID,
                "method": method,
                "budget_id": budget_id,
                "variant_id": variant_id,
                "cost_mode": "non_oracle_calibrated",
                "information_weight_mode": "equal",
                "screening_role": TEST512_SCREENING_ROLE,
                "status": "pending_allocation_not_run",
                "cost_model_sha256": integrity["cost_model"]["sha256"],
                "cost_model_scope": OFFLINE_BATCH_MEASUREMENT_SCOPE,
                "budget_fingerprint": fingerprint,
                "config_path": str(config_path.resolve()),
                "output_dir": str(output_dir.resolve()),
            }
            run["run_id"] = generated_allocation_run_id(run)
            config = {
                "experiment_id": TEST512_EXPERIMENT_ID,
                "split": "test",
                "run_id": run["run_id"],
                "method": method,
                "budget": integrity["b0_gpu_hours"] * scale,
                "budget_id": budget_id,
                "budget_scale": scale,
                "b0_name": TEST512_B0_NAME,
                "b0_definition": integrity["b0_definition"],
                "b0_measurement_scope": TEST512_B0_MEASUREMENT_SCOPE,
                "b0_gpu_hours": integrity["b0_gpu_hours"],
                "budget_fingerprint": fingerprint,
                "budget_scope": TEST512_BUDGET_SCOPE,
                "screening_role": TEST512_SCREENING_ROLE,
                "cost_mode": "non_oracle_calibrated",
                "information_weight_mode": "equal",
                "cost_model_path": integrity["cost_model"]["path"],
                "cost_model_sha256": integrity["cost_model"]["sha256"],
                "cost_model_scope": OFFLINE_BATCH_MEASUREMENT_SCOPE,
                "cost_unit": "gpu_hour",
                "pairs_path": integrity["input_paths"]["unlabeled_test_pairs"],
                "votes_path": integrity["input_paths"]["votes"],
                "collection_manifest_path": integrity["input_paths"]["collection_manifest"],
                "vote_collection_config_path": integrity["input_paths"]["collection_config"],
                "vote_collection_config_sha256": integrity["collection"]["collection_config_sha256"],
                "controller_cost_per_second": 1.0 / 3600.0,
                "calibrator_path": integrity["calibrator"]["path"],
                "calibrator_sha256": integrity["calibrator"]["sha256"],
                "output_dir": str(output_dir.resolve()),
                "default_judge": "cheap",
                "strong_judge": "strong",
                "judges": {
                    "cheap": {"information_weight": 1.0},
                    "strong": {"information_weight": 1.0},
                },
                "initial_votes_per_pair": 2,
                "max_votes_per_pair_per_judge": 8,
                "nonpositive_score_action": "continue",
                "beta_prior": 1.0,
                "selection_cost_per_action": TEST512_SELECTION_COST,
                "random_seed": TEST512_RANDOM_SEED,
                "run_metadata": {
                    "experiment_id": TEST512_EXPERIMENT_ID,
                    "split": "test",
                    "pairs_sha256": integrity["input_hashes"]["unlabeled_test_pairs"],
                    "source_test_pairs_sha256": integrity["input_hashes"]["source_test_pairs"],
                    "unlabeled_test_pairs_sha256": integrity["input_hashes"]["unlabeled_test_pairs"],
                    "sanitization_manifest_sha256": integrity["input_hashes"]["sanitization_manifest"],
                    "votes_sha256": integrity["input_hashes"]["votes"],
                    "seed": TEST512_RANDOM_SEED,
                    "budget": integrity["b0_gpu_hours"] * scale,
                    "b0_gpu_hours": integrity["b0_gpu_hours"],
                    "b0_name": TEST512_B0_NAME,
                    "budget_fingerprint": fingerprint,
                    "cost_model_sha256": integrity["cost_model"]["sha256"],
                    "cost_model_scope": OFFLINE_BATCH_MEASUREMENT_SCOPE,
                    "calibrator_sha256": integrity["calibrator"]["sha256"],
                },
            }
            if method == RANDOM_STRONG_CAP2_METHOD:
                config["max_allocation_strong_votes_per_pair"] = 2
            _assert_no_forbidden_config_keys(config)
            if config_path.exists():
                raise ValueError(f"Refusing to overwrite an existing test512 config: {config_path}")
            write_json(config_path, config)
            runs.append(run)
    manifest = {
        "schema_version": 1,
        "status": "prepared_offline_replay",
        "experiment_id": TEST512_EXPERIMENT_ID,
        "split": "test",
        "protocol_status": "pre_frozen_before_test_label_access",
        "methods": list(TEST512_PRIMARY_METHODS),
        "primary_methods": list(TEST512_PRIMARY_METHODS),
        "diagnostic_methods": [],
        "budget_ids": list(TEST512_BUDGET_IDS),
        "budget_scales": list(TEST512_BUDGET_SCALES),
        "expected_primary_run_count": 4,
        "selection_rule": TEST512_CONFIRMATION_RULE,
        "b0_name": TEST512_B0_NAME,
        "b0_definition": integrity["b0_definition"],
        "b0_measurement_scope": TEST512_B0_MEASUREMENT_SCOPE,
        "b0_gpu_hours": integrity["b0_gpu_hours"],
        "b0_budget_scope": TEST512_BUDGET_SCOPE,
        "budget_fingerprint": fingerprint,
        "development_b0_or_fingerprint_inherited": False,
        "sanitization": integrity["sanitization"],
        "cost_model": integrity["cost_model"],
        "calibrator": integrity["calibrator"],
        "input_integrity_path": str(paths["integrity"].resolve()),
        "input_integrity_sha256": integrity_sha256,
        "runs": runs,
        "formal_allocation_started": False,
        "online_execution": False,
        "sensitivity_required": False,
        "test_labels_read": False,
        "label_access_scope": "final_evaluation_only",
    }
    write_json(paths["generated_configs"], manifest)
    return manifest


def run_test512_confirmation(root: str | Path) -> dict[str, Any]:
    """Run and action-audit all four prepared offline replays without labels."""
    paths = _paths(root)
    report_path = paths["validation"]
    history: dict[str, dict[str, Any]] = {}
    expected_ids: list[str] = []

    def write_report(status: str, invocation_status: str, error: str | None = None) -> dict[str, Any]:
        completed = sorted(
            run_id for run_id in expected_ids
            if history.get(run_id, {}).get("validation_status") == "passed"
        )
        failed = sorted(
            run_id for run_id in expected_ids
            if history.get(run_id, {}).get("validation_status") == "failed"
        )
        missing = sorted(set(expected_ids) - set(completed) - set(failed))
        validated = (
            len(expected_ids) == 4 and not failed and not missing
            and invocation_status == "completed"
        )
        payload = {
            "schema_version": 1,
            "experiment_id": TEST512_EXPERIMENT_ID,
            "split": "test",
            "status": status,
            "invocation_status": invocation_status,
            "confirmation_status": "ready_for_final_evaluation" if validated else "incomplete",
            "validation_status": "validated" if validated else "failed" if failed else "incomplete",
            "expected_run_ids": sorted(expected_ids),
            "completed_run_ids": completed,
            "failed_run_ids": failed,
            "missing_run_ids": missing,
            "expected_run_count": len(expected_ids),
            "completed_run_count": len(completed),
            "runs": [history[run_id] for run_id in sorted(history)],
            "execution_mode": "offline_replay",
            "online_execution": False,
            "test_labels_read": False,
            "quality_conclusion_allowed": False,
            "warning": "Run/audit completion alone is not a test quality conclusion; final evaluation is separate.",
        }
        if error:
            payload["invocation_error"] = error
        write_json(report_path, payload)
        return payload

    try:
        manifest = read_json(paths["generated_configs"])
        _validate_manifest_scope(manifest)
        integrity = _fresh_integrity(paths, manifest)
        expected_ids = [generated_allocation_run_id(run) for run in manifest["runs"]]
        for run in manifest["runs"]:
            run_id = generated_allocation_run_id(run)
            config_path = Path(run["config_path"])
            output_dir = Path(run["output_dir"])
            base = {
                "run_id": run_id,
                "experiment_id": TEST512_EXPERIMENT_ID,
                "method": run["method"],
                "budget_id": run["budget_id"],
                "variant_id": run["variant_id"],
                "cost_mode": run["cost_mode"],
                "information_weight_mode": run["information_weight_mode"],
                "screening_role": run["screening_role"],
                "config_path": str(config_path),
                "output_dir": str(output_dir),
                "execution_mode": "offline_replay",
                "cost_model_sha256": run["cost_model_sha256"],
                "cost_model_scope": run["cost_model_scope"],
                "budget_fingerprint": run["budget_fingerprint"],
            }
            summary = None
            try:
                config = read_json(config_path)
                _validate_generated_config(config, run, manifest, integrity)
                summary = run_allocation(config_path, output_dir)
                if summary.get("status") != "completed_offline_replay":
                    raise ValueError(f"Test512 run {run_id} did not complete successfully")
                audit = audit_offline_actions(
                    config_path, output_dir / "allocation_summary.json",
                    output_dir / "allocation_trace.jsonl",
                )
                if audit.get("status") != "passed":
                    raise ValueError(f"Test512 action audit did not pass for {run_id}")
                write_json(output_dir / "action_audit.json", audit)
                write_json(output_dir / "cost_ledger.json", summary["cost_ledger"])
                history[run_id] = {
                    **base,
                    "status": summary["status"],
                    "action_audit": "passed",
                    "validation_status": "passed",
                    "spent": summary["spent"],
                    "revealed_vote_count": summary["revealed_vote_count"],
                    "labels_sha256": sha256_file(output_dir / "labels.jsonl"),
                    "trace_sha256": sha256_file(output_dir / "allocation_trace.jsonl"),
                    "summary_sha256": sha256_file(output_dir / "allocation_summary.json"),
                    "action_audit_sha256": sha256_file(output_dir / "action_audit.json"),
                    "cost_ledger_sha256": sha256_file(output_dir / "cost_ledger.json"),
                }
            except Exception as error:
                message = f"{type(error).__name__}: {error}"
                history[run_id] = {
                    **base,
                    "status": summary.get("status", "failed") if summary else "failed",
                    "validation_status": "failed",
                    "error": message,
                }
                write_report("failed_offline_action_validation", "failed", message)
                raise
        return write_report("completed_offline_action_validated", "completed")
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        if not history:
            write_report("failed_offline_action_validation", "failed", message)
        raise


def _incomplete_evaluation(
    paths: dict[str, Path], output_path: Path, reason: str,
    validation_path: Path, configs_path: Path,
    test_labels_read: bool = False, labels_path: Path | None = None,
) -> dict[str, Any]:
    input_hashes = {
        "validation_report": sha256_file(validation_path),
        "generated_configs": sha256_file(configs_path),
    }
    if test_labels_read and labels_path is not None and labels_path.is_file():
        input_hashes["historical_human_labels"] = sha256_file(labels_path)
    payload = {
        "schema_version": 1,
        "experiment_id": TEST512_EXPERIMENT_ID,
        "split": "test",
        "status": "incomplete_confirmation",
        "confirmation_status": "incomplete",
        "reason": reason,
        "point_estimate_replicated": None,
        "point_estimate_replication_status": "not_evaluated_incomplete_confirmation",
        "quality_conclusion_allowed": False,
        "selection_status": "not_applicable_frozen_confirmation",
        "selected_method": None,
        "cap_update_allowed": False,
        "test_labels_read": test_labels_read,
        "input_hashes": input_hashes,
    }
    # An incomplete result must never inherit a receipt from an earlier file.
    _evaluation_receipt_path(paths, output_path).unlink(missing_ok=True)
    write_json(output_path, payload)
    return payload


def _point_estimate_replication(budget_differences: dict[str, float]) -> dict[str, Any]:
    if set(budget_differences) != set(TEST512_BUDGET_IDS):
        raise ValueError("Point-estimate confirmation requires exactly both frozen budgets")
    average = math.fsum(budget_differences[budget] for budget in TEST512_BUDGET_IDS) / 2.0
    strictly_below = average < 0.0
    no_budget_above = all(budget_differences[budget] <= 0.0 for budget in TEST512_BUDGET_IDS)
    return {
        "budget_brier_differences_cap2_minus_random": dict(budget_differences),
        "average_brier_difference_cap2_minus_random": average,
        "strictly_below_zero_on_two_budget_average": strictly_below,
        "both_single_budget_differences_nonpositive": no_budget_above,
        "point_estimate_replicated": bool(strictly_below and no_budget_above),
    }


def _comparisons_and_replication(
    evaluated_runs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    by_budget: dict[str, dict[str, dict[str, Any]]] = {}
    for run in evaluated_runs:
        methods = by_budget.setdefault(run["budget_id"], {})
        if run["method"] in methods:
            raise ValueError("Duplicate test512 method within a budget")
        methods[run["method"]] = run
    if set(by_budget) != set(TEST512_BUDGET_IDS) or any(
        set(methods) != set(TEST512_PRIMARY_METHODS) for methods in by_budget.values()
    ):
        raise ValueError("Final confirmation requires both methods at both budgets")

    budget_results = []
    budget_differences = {}
    for budget_id in TEST512_BUDGET_IDS:
        methods = by_budget[budget_id]
        cap2 = methods[RANDOM_STRONG_CAP2_METHOD]
        random = methods[RANDOM_STRONG_VOTE_METHOD]
        comparison = _paired_bootstrap(cap2, random)
        comparison.update({
            "budget_id": budget_id,
            "ci_crosses_zero": comparison["ci_lower"] <= 0.0 <= comparison["ci_upper"],
            "statistical_superiority_claimed": False,
            "used_for_selection_or_tuning": False,
        })
        budget_differences[budget_id] = comparison["observed_mean_difference"]
        budget_results.append({
            "budget_id": budget_id,
            "pair_count": cap2["pair_count"],
            "methods": [
                _public_run(methods[method]) for method in TEST512_PRIMARY_METHODS
            ],
            "cap2_minus_random": comparison,
        })

    cap2_average = {}
    random_average = {}
    pair_ids = None
    for budget_id in TEST512_BUDGET_IDS:
        methods = by_budget[budget_id]
        current_ids = set(methods[RANDOM_STRONG_CAP2_METHOD]["_pair_brier"])
        if pair_ids is None:
            pair_ids = current_ids
        elif current_ids != pair_ids:
            raise ValueError("Both budgets must cover identical test pairs")
        for pair_id in pair_ids:
            cap2_average.setdefault(pair_id, []).append(
                methods[RANDOM_STRONG_CAP2_METHOD]["_pair_brier"][pair_id]
            )
            random_average.setdefault(pair_id, []).append(
                methods[RANDOM_STRONG_VOTE_METHOD]["_pair_brier"][pair_id]
            )
    if pair_ids is None or len(pair_ids) != TEST512_PAIR_COUNT:
        raise ValueError("Primary test512 contrast requires exactly 512 independent pairs")
    cap2_pair_means = {
        pair_id: math.fsum(cap2_average[pair_id]) / 2.0 for pair_id in pair_ids
    }
    random_pair_means = {
        pair_id: math.fsum(random_average[pair_id]) / 2.0 for pair_id in pair_ids
    }
    primary = _paired_bootstrap(
        {
            "method": RANDOM_STRONG_CAP2_METHOD,
            "run_id": "+".join(
                by_budget[budget][RANDOM_STRONG_CAP2_METHOD]["run_id"]
                for budget in TEST512_BUDGET_IDS
            ),
            "_pair_brier": cap2_pair_means,
        },
        {
            "method": RANDOM_STRONG_VOTE_METHOD,
            "run_id": "+".join(
                by_budget[budget][RANDOM_STRONG_VOTE_METHOD]["run_id"]
                for budget in TEST512_BUDGET_IDS
            ),
            "_pair_brier": random_pair_means,
        },
    )
    primary.update({
        "contrast": "two_budget_average_cap2_minus_random",
        "budget_ids": list(TEST512_BUDGET_IDS),
        "pair_aggregation": "mean_of_two_within_pair_budget_brier_values_before_resampling",
        "difference_aggregation": "equivalent_to_mean_of_two_within_pair_budget_differences",
        "independent_pair_count": TEST512_PAIR_COUNT,
        "budget_pair_observation_count": 2 * TEST512_PAIR_COUNT,
        "budget_pair_observations_are_independent": False,
        "ci_crosses_zero": primary["ci_lower"] <= 0.0 <= primary["ci_upper"],
        "statistical_superiority_claimed": False,
        "used_for_selection_or_tuning": False,
    })
    replication = _point_estimate_replication(budget_differences)
    if not math.isclose(
        primary["observed_mean_difference"],
        replication["average_brier_difference_cap2_minus_random"],
        rel_tol=1e-12, abs_tol=1e-15,
    ):
        raise RuntimeError("Primary contrast and frozen point-estimate average do not reconcile")
    replication["status"] = (
        "completed_point_estimate_replicated" if replication["point_estimate_replicated"]
        else "completed_point_estimate_not_replicated"
    )
    return budget_results, primary, replication


def evaluate_test512_confirmation(
    root: str | Path,
    human_labels_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate isolated test labels only after the complete protocol passes."""
    paths = _paths(root)
    validation_path = paths["validation"]
    configs_path = paths["generated_configs"]
    output_path = Path(output_path) if output_path is not None else paths["evaluation"]
    labels_path = Path(human_labels_path) if human_labels_path is not None else paths["test_labels"]
    labels_read = False
    try:
        credentials = validate_test512_confirmation_evidence(root)
        manifest = credentials["manifest"]
        report_runs = credentials["report_runs"]
        manifest_runs = credentials["manifest_runs"]
        expected_ids = sorted(manifest_runs)
        if labels_path.resolve() != paths["test_labels"].resolve():
            raise ValueError("Final confirmation accepts only the isolated test512 human-label file")
        # This is the protocol's first and only test-human-label read.
        labels_read = True
        human_labels = _load_human_labels(labels_path)
        test_pairs = _load_pairs(paths["test_pairs"], TEST512_PAIR_COUNT, "test", True)
        if len(human_labels) != TEST512_PAIR_COUNT or set(human_labels) != {
            pair["pair_id"] for pair in test_pairs
        }:
            raise ValueError("Test evaluation labels must be 512 unique binary labels matching test pairs")

        evaluated = [
            _evaluate_run(report_runs[run_id], manifest_runs[run_id], human_labels)
            for run_id in expected_ids
        ]
        budget_results, primary, replication = _comparisons_and_replication(evaluated)
        replicated = replication["point_estimate_replicated"]
        payload = {
            "schema_version": 1,
            "experiment_id": TEST512_EXPERIMENT_ID,
            "split": "test",
            "status": "complete_confirmation_replicated" if replicated else "complete_confirmation_not_replicated",
            "confirmation_status": "complete_replicated" if replicated else "complete_not_replicated",
            "execution_mode": "offline_replay",
            "evaluation_scope": "test512_offline_replay_training_label_brier_only",
            "quality_conclusion_allowed": True,
            "downstream_model_quality_evidence": False,
            "online_savings_evidence": False,
            "pair_count": TEST512_PAIR_COUNT,
            "primary_methods": list(TEST512_PRIMARY_METHODS),
            "diagnostic_methods": [],
            "selection_rule": TEST512_CONFIRMATION_RULE,
            "selection_status": "not_applicable_frozen_confirmation_no_method_or_cap_selection",
            "selected_method": None,
            "cap_update_allowed": False,
            "method_or_cap_tuning_performed": False,
            "point_estimate_replicated": replicated,
            "point_estimate_replication_status": replication["status"],
            "point_estimate_replication": replication,
            "budget_results": budget_results,
            "primary_contrast": primary,
            "paired_bootstrap": TEST512_CONFIRMATION_RULE["bootstrap"],
            "confidence_interval_role": "descriptive_only_never_used_for_selection_or_tuning",
            "input_integrity_sha256": manifest["input_integrity_sha256"],
            "input_hashes": {
                "validation_report": sha256_file(validation_path),
                "generated_configs": sha256_file(configs_path),
                "historical_human_labels": sha256_file(labels_path),
                "source_test_pairs": sha256_file(paths["source_test_pairs"]),
                "unlabeled_test_pairs": sha256_file(paths["test_pairs"]),
                "sanitization_manifest": sha256_file(paths["sanitization_manifest"]),
                "votes": sha256_file(paths["votes"]),
            },
            "test_labels_read": True,
            "test_label_access_scope": "final_evaluation_only",
            "warning": "This is the frozen test512 Brier confirmation only; no other method or cap may be selected.",
        }
        write_json(output_path, payload)
        # Issue the trust anchor only after the complete label-backed evaluation
        # and its final JSON serialization have both succeeded.
        _write_test512_evaluation_receipt(root, output_path)
        return payload
    except Exception as error:
        return _incomplete_evaluation(
            paths, output_path, f"{type(error).__name__}: {error}",
            validation_path, configs_path, labels_read, labels_path,
        )
