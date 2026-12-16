"""Finalize test512 repair costs without changing the frozen sampling protocol.

The frozen repair module creates the complete vote panel and its initial manifest.
This separate step derives the full collection-cost ledger from the preserved
original manifest and the one real repair output. It archives the exact prior
manifest before adding any derived fields and never modifies votes or raw records.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .cost_ledger import collection_costs
from .io_utils import read_json, sha256_file, write_json
from .test512_repair import (
    FINAL_VALID,
    VOTES_PER_PAIR,
    _code_hashes,
    _jsonl_sha256,
    _source_hashes,
    _valid_repair,
    _validated_policy,
)
from .vote_collection import _exclusive_run_lock
from .votes import load_votes, validate_complete_panel


COST_FINALIZATION_RULE = "original_plus_one_shot_test512_repair_v1"
DERIVED_COST_FIELDS = (
    "measured_invalid_generation_gpu_hours",
    "measured_model_load_gpu_hours",
    "measured_generation_gpu_hours",
    "measured_total_gpu_hours",
)
ALL_COST_FIELDS = (
    "measured_valid_generation_gpu_hours",
    *DERIVED_COST_FIELDS,
)


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-12)


def _expected_costs(source: dict[str, Any], repair: dict[str, Any]) -> dict[str, float]:
    original = source["manifest"]
    valid = math.fsum((
        float(original["measured_valid_generation_gpu_hours"]),
        float(repair["generation_gpu_hours"]),
    ))
    invalid = float(original["measured_invalid_generation_gpu_hours"])
    loading = math.fsum((
        float(original["measured_model_load_gpu_hours"]),
        float(repair["model_load"]["gpu_hours"]),
    ))
    generation = math.fsum((valid, invalid))
    total = math.fsum((generation, loading))
    return {
        "measured_valid_generation_gpu_hours": valid,
        "measured_invalid_generation_gpu_hours": invalid,
        "measured_model_load_gpu_hours": loading,
        "measured_generation_gpu_hours": generation,
        "measured_total_gpu_hours": total,
    }


def _verify_final_panel(
    current: dict[str, Any], paths: dict[str, Path], source: dict[str, Any], repair_vote: dict[str, Any],
) -> None:
    expected_votes = sorted(
        [*source["original_votes"], repair_vote],
        key=lambda row: (row["pair_id"], row["judge_id"], row["sample_index"], row["vote_id"]),
    )
    final_sha256 = _jsonl_sha256(expected_votes)
    if sha256_file(paths["final_votes"]) != final_sha256:
        raise ValueError("Test512 final vote bytes differ from the frozen original votes plus one repair")
    actual_votes = load_votes(paths["final_votes"], source["pair_ids"])
    if actual_votes != expected_votes:
        raise ValueError("Test512 final votes differ from the frozen original votes plus one repair")
    panel = validate_complete_panel(actual_votes, source["pair_ids"], {"cheap", "strong"})
    if len(actual_votes) != FINAL_VALID or panel["votes_per_pair_judge"] != VOTES_PER_PAIR or not panel["all_groups_balanced"]:
        raise ValueError("Test512 final panel is not complete and balanced")
    valid_output = current.get("outputs", {}).get("valid_votes", {})
    if (
        Path(valid_output.get("path", "")).resolve() != paths["final_votes"].resolve()
        or valid_output.get("sha256") != final_sha256
        or current.get("panel_validation") != panel
        or current.get("pre_hashes") != source["hashes"]
        or current.get("valid_vote_count") != FINAL_VALID
        or current.get("valid_panel_ready") is not True
        or current.get("valid_all_groups_balanced") is not True
    ):
        raise ValueError("Test512 final manifest lineage or panel validation mismatch")


def _archive_path(paths: dict[str, Path], manifest_sha256: str) -> Path:
    return paths["work"] / f"final_votes_manifest.pre_cost_finalization.{manifest_sha256}.json"


def _validate_completed_finalization(
    current: dict[str, Any], expected: dict[str, float], paths: dict[str, Path], policy_sha256: str,
    repair: dict[str, Any], source: dict[str, Any],
) -> None:
    for field, value in expected.items():
        if not _close(float(current[field]), value):
            raise ValueError(f"Finalized test512 cost differs from source evidence: {field}")
    collection_costs(current)
    metadata = current.get("cost_finalization")
    if not isinstance(metadata, dict) or metadata.get("rule") != COST_FINALIZATION_RULE:
        raise ValueError("Finalized test512 costs lack their finalization provenance")
    prior_sha256 = metadata.get("pre_finalization_manifest_sha256")
    archive = _archive_path(paths, str(prior_sha256))
    if (
        metadata.get("pre_finalization_manifest_path") != str(archive.resolve())
        or not archive.is_file()
        or sha256_file(archive) != prior_sha256
        or metadata.get("source_collection_manifest_sha256") != source["hashes"]["source_collection_manifest"]
        or metadata.get("repair_output_sha256") != sha256_file(paths["repair_output"])
        or metadata.get("repair_policy_sha256") != policy_sha256
        or metadata.get("code_hashes") != _code_hashes()
    ):
        raise ValueError("Test512 cost-finalization archive or lineage mismatch")


def finalize_test512_repair(policy_path: str | Path) -> dict[str, Any]:
    """Add and validate complete measured costs, idempotently and fail-closed."""
    _, policy, policy_sha256, paths, source = _validated_policy(policy_path)
    with _exclusive_run_lock(paths["lock"]):
        _, policy, policy_sha256, paths, source = _validated_policy(policy_path)
        repair, repair_vote = _valid_repair(policy, policy_sha256, paths, source)
        if not paths["final_votes"].is_file() or not paths["final_manifest"].is_file():
            raise ValueError("Test512 final votes and their initial manifest must both exist")
        current = read_json(paths["final_manifest"])
        _verify_final_panel(current, paths, source, repair_vote)
        expected = _expected_costs(source, repair)
        present = {field for field in ALL_COST_FIELDS if field in current}
        if present == set(ALL_COST_FIELDS):
            _validate_completed_finalization(current, expected, paths, policy_sha256, repair, source)
            return current
        if present != {"measured_valid_generation_gpu_hours"}:
            raise ValueError("Refusing to overwrite partial or unrecognized test512 cost fields")
        if not _close(float(current["measured_valid_generation_gpu_hours"]), expected["measured_valid_generation_gpu_hours"]):
            raise ValueError("Initial test512 valid-generation cost differs from source evidence")

        prior_bytes = paths["final_manifest"].read_bytes()
        prior_sha256 = sha256_file(paths["final_manifest"])
        archive = _archive_path(paths, prior_sha256)
        try:
            with archive.open("xb") as handle:
                handle.write(prior_bytes)
        except FileExistsError:
            if not archive.is_file() or sha256_file(archive) != prior_sha256:
                raise FileExistsError("Refusing to overwrite a different archived test512 final manifest")
        if source["hashes"] != _source_hashes(paths):
            raise RuntimeError("Original test512 collection changed during cost finalization")

        finalized = dict(current)
        finalized.update(expected)
        finalized["cost_finalization"] = {
            "schema_version": 1,
            "rule": COST_FINALIZATION_RULE,
            "pre_finalization_manifest_path": str(archive.resolve()),
            "pre_finalization_manifest_sha256": prior_sha256,
            "source_collection_manifest_sha256": source["hashes"]["source_collection_manifest"],
            "repair_output_sha256": sha256_file(paths["repair_output"]),
            "repair_policy_sha256": policy_sha256,
            "code_hashes": _code_hashes(),
        }
        collection_costs(finalized)
        write_json(paths["final_manifest"], finalized)
        return finalized
