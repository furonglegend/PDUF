"""Deterministic, single-pair calibration replacement after a failed vote repair.

``prepare`` freezes the first group after the original 1024-group deterministic
slice. ``finalize`` accepts only that pair's complete replacement collection and
never invokes the legacy one-vote repair or merge-repair path. Test labels and
test results are neither accepted nor read by either stage.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from .data import canonicalize_pair, prompt_key
from .io_utils import read_json, read_jsonl, sha256_file, stable_id
from .prepare import deterministic_slices, original_rows, write_pair_set
from .test512_confirmation import _pair_content_key
from .vote_collection import _first_valid, _validate_config, _vote_id
from .votes import load_votes, normalize_vote, validate_complete_panel


PANEL_PAIR_COUNT = 1024
VOTES_PER_PAIR_PER_JUDGE = 8
ORIGINAL_VALID_VOTE_COUNT = 16_383
REMOVED_ORIGINAL_VOTE_COUNT = 15
PRESERVED_ORIGINAL_VOTE_COUNT = 16_368
REPLACEMENT_VALID_VOTE_COUNT = 16
FINAL_VALID_VOTE_COUNT = 16_384
REMOVED_PAIR_ID = "helpsteer3_e8459d53e3400a46"
FAILED_VOTE_SUFFIX = "cheap:4:AB"
REQUEST_ID = "helpsteer3_calibration1024_replacement1"
SELECTION_RULE = "deterministic_slices/grouped-slice/v1"
PROMPT_BUILDER = "budgeted_pref.vote_collection.build_judge_messages"
PREPARED_NAMES = {
    "canonical": "canonical_pairs.jsonl",
    "labels": "historical_human_labels.jsonl",
    "pt": "pt-helpsteer3_calibration_1024.jsonl",
    "sft": "sft-helpsteer3_calibration_1024.jsonl",
    "panel_manifest": "panel_manifest.json",
}


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")


def _jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _record(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}


def _validate_record(record: dict[str, Any]) -> Path:
    path = Path(record["path"]).resolve()
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Frozen input is missing or not a regular file: {path}")
    if sha256_file(path) != record["sha256"] or path.stat().st_size != record["bytes"]:
        raise ValueError(f"Frozen input hash/size differs: {path}")
    return path


def _freeze_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        if not path.is_file() or path.is_symlink() or path.read_bytes() != payload:
            raise ValueError(f"Refusing to overwrite a different frozen output: {path}")
        return
    try:
        with path.open("xb") as handle:
            handle.write(payload)
    except FileExistsError:
        if path.read_bytes() != payload:
            raise ValueError(f"Refusing to overwrite a different frozen output: {path}")
    if sha256_file(path) != _sha256_bytes(payload):
        raise RuntimeError(f"Frozen output hash verification failed: {path}")


def _freeze_json(path: Path, value: Any) -> None:
    _freeze_bytes(path, _json_bytes(value))


def _freeze_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    _freeze_bytes(path, _jsonl_bytes(rows))


def _paths(root: str | Path) -> dict[str, Path]:
    root = Path(root).resolve()
    prepared = root / "artifacts/prepared/g1/helpsteer3_calibration1024"
    collection = root / "artifacts/vote_collection/helpsteer3_calibration1024"
    work = root / "artifacts/vote_collection/helpsteer3_calibration1024_replacement1"
    replacement_collection = work / "collection"
    return {
        "root": root,
        "full_pairs": root / "artifacts/prepared/helpsteer3/calibration/canonical_pairs.jsonl",
        "prepared": prepared,
        "development_pairs": root / "artifacts/prepared/g1/helpsteer3_development512/canonical_pairs.jsonl",
        "test_pairs": root / "artifacts/prepared/g1/helpsteer3_test512/canonical_pairs.unlabeled.jsonl",
        "collection": collection,
        "original_config": root / "code/configs/rebuild/collect_votes.helpsteer3.calibration1024.server.json",
        "original_snapshot": collection / "collection_config.json",
        "original_manifest": collection / "collection_manifest.json",
        "original_votes": collection / "votes.jsonl",
        "original_raw": collection / "raw_votes.jsonl",
        "repair_output": root / "artifacts/vote_collection/helpsteer3_calibration1024_repair/repair_output.json",
        "work": work,
        "policy": work / "replacement_policy.json",
        "selection_manifest": work / "selection_manifest.json",
        "replacement_pairs": work / "replacement_pairs.jsonl",
        "replacement_config": work / "collect_votes.replacement1.json",
        "replacement_collection": replacement_collection,
        "replacement_snapshot": replacement_collection / "collection_config.json",
        "replacement_manifest": replacement_collection / "collection_manifest.json",
        "replacement_votes": replacement_collection / "votes.jsonl",
        "replacement_raw": replacement_collection / "raw_votes.jsonl",
        "archive": root / "artifacts/prepared/g1/helpsteer3_calibration1024_pre_replacement1",
        "staging": work / "staging",
        "final_votes": collection / "final_votes.jsonl",
        "final_manifest": collection / "final_votes_manifest.json",
    }


def _load_request(request_path: str | Path) -> tuple[Path, dict[str, Any], str]:
    path = Path(request_path).resolve()
    request = read_json(path)
    expected = {
        "schema_version": 1,
        "request_id": REQUEST_ID,
        "status": "approved",
        "removed_pair_id": REMOVED_PAIR_ID,
        "selection_seed": 13,
        "selection_rule": SELECTION_RULE,
        "panel_pair_count": PANEL_PAIR_COUNT,
        "replacement_rank_after_panel": 1,
        "single_replacement_only": True,
        "no_second_candidate": True,
        "human_label_used_for_selection": False,
        "votes_used_for_selection": False,
        "cost_used_for_selection": False,
        "test_results_used_for_selection": False,
        "test_labels_read": False,
        "test_results_read_or_modified": False,
    }
    for field, value in expected.items():
        if request.get(field) != value:
            raise ValueError(f"Replacement request is not the approved frozen request: {field}")
    if not isinstance(request.get("removed_pair_id"), str) or not request["removed_pair_id"]:
        raise ValueError("Replacement request requires one nonempty removed_pair_id")
    return path, request, sha256_file(path)


def _canonical_rows(path: Path, expected_count: int | None = None) -> list[dict[str, Any]]:
    rows = list(read_jsonl(path))
    pairs = [canonicalize_pair(row, index) for index, row in enumerate(rows)]
    if pairs != rows:
        raise ValueError(f"Canonical pair rows differ from canonical schema: {path}")
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} pairs at {path}; found {len(rows)}")
    ids = [row.get("pair_id") for row in rows]
    if any(not isinstance(pair_id, str) or not pair_id for pair_id in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"Pair IDs must be unique and nonempty: {path}")
    groups = [row.get("group_id") for row in rows]
    if any(not isinstance(group, str) or not group for group in groups):
        raise ValueError(f"Every pair requires a nonempty group_id: {path}")
    return rows


def _content_overlap(candidate: dict[str, Any], other: list[dict[str, Any]], split: str) -> dict[str, Any]:
    candidate_id = candidate["pair_id"]
    group_overlap = sorted({row["group_id"] for row in other if row["group_id"] == candidate["group_id"]})
    id_overlap = sorted(row["pair_id"] for row in other if row["pair_id"] == candidate_id)
    prompt_overlap = sorted(row["pair_id"] for row in other if prompt_key(row) == prompt_key(candidate))
    content_overlap = sorted(
        row["pair_id"] for row in other if _pair_content_key(row) == _pair_content_key(candidate)
    )
    if group_overlap or id_overlap or prompt_overlap or content_overlap:
        raise ValueError(
            f"Replacement/{split} overlap is forbidden: group={group_overlap[:3]}, "
            f"pair_id={id_overlap[:3]}, prompt={prompt_overlap[:3]}, content={content_overlap[:3]}"
        )
    return {
        "split": split,
        "group_id_overlap_count": 0,
        "pair_id_overlap_count": 0,
        "prompt_overlap_count": 0,
        "pair_content_overlap_count": 0,
        "content_rule": "sha256_prompt_and_order_invariant_sorted_responses_v1",
        "disjoint": True,
    }


def _finite_positive(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _original_collection_evidence(
    paths: dict[str, Path], current_pair_ids: list[str], removed_pair_id: str,
) -> dict[str, Any]:
    config = read_json(paths["original_config"])
    _validate_config(config)
    if read_json(paths["original_snapshot"]) != config:
        raise ValueError("Original collection config snapshot differs from its source config")
    if (
        config.get("max_attempts", 4) != 4
        or config["votes_per_pair_per_judge"] != VOTES_PER_PAIR_PER_JUDGE
        or config["seed"] != 13
        or config["batch_size"] != 16
        or config["expected_pair_count"] != PANEL_PAIR_COUNT
    ):
        raise ValueError("Original calibration must use seed13/batch16/max_attempts4/8-vote protocol")
    manifest = read_json(paths["original_manifest"])
    if (
        manifest.get("status") != "completed"
        or manifest.get("valid_panel_ready") is not False
        or manifest.get("valid_vote_count") != ORIGINAL_VALID_VOTE_COUNT
        or manifest.get("pair_count") != PANEL_PAIR_COUNT
    ):
        raise ValueError("Replacement requires the completed original collection with exactly 16383 valid votes")
    original_cost = _finite_positive(manifest.get("measured_total_gpu_hours"), "Original collection cost")
    for name, path in (("valid_votes", paths["original_votes"]), ("raw_votes", paths["original_raw"])):
        evidence = manifest.get("outputs", {}).get(name, {})
        if Path(evidence.get("path", "")).resolve() != path.resolve() or evidence.get("sha256") != sha256_file(path):
            raise ValueError(f"Original collection output path/hash mismatch: {name}")

    rows = list(read_jsonl(paths["original_votes"]))
    votes = load_votes(paths["original_votes"], set(current_pair_ids))
    if rows != votes:
        raise ValueError("Original valid votes are not in canonical normalized form")
    expected_ids = {
        _vote_id(pair_id, judge_id, sample_index)
        for pair_id in current_pair_ids
        for judge_id in ("cheap", "strong")
        for sample_index in range(VOTES_PER_PAIR_PER_JUDGE)
    }
    failed_vote_id = f"{removed_pair_id}:{FAILED_VOTE_SUFFIX}"
    if {row["vote_id"] for row in votes} != expected_ids - {failed_vote_id}:
        raise ValueError("Original votes must lack only the failed target vote and contain every other vote")
    removed = [row for row in rows if row["pair_id"] == removed_pair_id]
    preserved = [row for row in rows if row["pair_id"] != removed_pair_id]
    if len(removed) != REMOVED_ORIGINAL_VOTE_COUNT or len(preserved) != PRESERVED_ORIGINAL_VOTE_COUNT:
        raise ValueError("Original replacement accounting must be 15 removed plus 16368 preserved votes")

    repair = read_json(paths["repair_output"])
    if (
        repair.get("status") != "completed"
        or repair.get("valid") is not False
        or repair.get("merge_eligible") is not False
        or repair.get("target", {}).get("pair_id") != removed_pair_id
        or repair.get("target", {}).get("vote_id") != failed_vote_id
        or repair.get("repair_record", {}).get("attempt") != 4
    ):
        raise ValueError("Replacement requires the frozen failed attempt=4 repair for the removed pair")
    repair_cost = _finite_positive(repair.get("repair_total_gpu_hours"), "Failed repair total cost")
    return {
        "config": config,
        "manifest": manifest,
        "rows": rows,
        "removed": removed,
        "preserved": preserved,
        "failed_vote_id": failed_vote_id,
        "original_cost": original_cost,
        "repair": repair,
        "repair_cost": repair_cost,
    }


def prepare_replacement_selection(root: str | Path, request_path: str | Path) -> dict[str, Any]:
    """Freeze the first eligible group after the original panel; never shift candidates."""
    request_file, request, request_sha256 = _load_request(request_path)
    paths = _paths(root)
    full_rows = _canonical_rows(paths["full_pairs"])
    current_rows = _canonical_rows(
        paths["prepared"] / PREPARED_NAMES["canonical"], PANEL_PAIR_COUNT,
    )
    development_rows = _canonical_rows(paths["development_pairs"], 512)
    test_rows = _canonical_rows(paths["test_pairs"], 512)
    slices = deterministic_slices(full_rows, 13, {"panel": PANEL_PAIR_COUNT, "replacement": 1})
    expected_current = slices["panel"]
    if current_rows != expected_current:
        raise ValueError("Current calibration1024 is not exactly the original deterministic first 1024 groups")
    if len({row["group_id"] for row in current_rows}) != PANEL_PAIR_COUNT:
        raise ValueError("Current calibration1024 must contain 1024 distinct groups")
    removed_id = request["removed_pair_id"]
    removed_matches = [row for row in current_rows if row["pair_id"] == removed_id]
    if len(removed_matches) != 1:
        raise ValueError("The requested removed pair must occur exactly once in the original panel")
    candidate = slices["replacement"][0]
    candidate_rank = PANEL_PAIR_COUNT + 1
    if candidate["pair_id"] in {row["pair_id"] for row in current_rows}:
        raise ValueError("Replacement candidate is not outside the current 1024-pair panel")
    overlap = [
        _content_overlap(candidate, current_rows, "current_calibration"),
        _content_overlap(candidate, development_rows, "development"),
        _content_overlap(candidate, test_rows, "test"),
    ]
    current_ids = sorted(row["pair_id"] for row in current_rows)
    original = _original_collection_evidence(paths, current_ids, removed_id)

    panel_manifest_path = paths["prepared"] / PREPARED_NAMES["panel_manifest"]
    panel_manifest = read_json(panel_manifest_path)
    if (
        panel_manifest.get("source_split") != "calibration"
        or Path(panel_manifest.get("source_pairs", "")).resolve() != paths["full_pairs"].resolve()
        or panel_manifest.get("source_pairs_sha256") != sha256_file(paths["full_pairs"])
        or panel_manifest.get("selection_seed") != 13
        or panel_manifest.get("selection_rule") != SELECTION_RULE
        or panel_manifest.get("pair_count") != PANEL_PAIR_COUNT
        or panel_manifest.get("group_count") != PANEL_PAIR_COUNT
        or panel_manifest.get("outputs", {}).get("canonical", {}).get("sha256") != sha256_file(paths["prepared"] / PREPARED_NAMES["canonical"])
    ):
        raise ValueError("Current panel manifest does not match the original deterministic calibration slice")
    prepared_paths = [paths["prepared"] / name for name in PREPARED_NAMES.values()]
    actual_prepared = sorted(path for path in paths["prepared"].rglob("*") if path.is_file())
    if sorted(path.resolve() for path in actual_prepared) != sorted(path.resolve() for path in prepared_paths):
        raise ValueError("Prepared calibration must contain exactly canonical/labels/pt/sft/panel_manifest")
    original_prepared_files = []
    for path in sorted(prepared_paths):
        record = _record(path)
        record["relative_path"] = path.relative_to(paths["prepared"]).as_posix()
        original_prepared_files.append(record)

    replacement_config = dict(original["config"])
    replacement_config.update({
        "pairs_path": str(paths["replacement_pairs"].resolve()),
        "expected_pair_count": 1,
        "output_dir": str(paths["replacement_collection"].resolve()),
    })
    allowed_changes = {
        key for key in set(replacement_config) | set(original["config"])
        if replacement_config.get(key) != original["config"].get(key)
    }
    if allowed_changes != {"pairs_path", "expected_pair_count", "output_dir"}:
        raise ValueError("Replacement collection config may change only pairs/count/output paths")
    replacement_pairs_payload = _jsonl_bytes([candidate])
    replacement_config_payload = _json_bytes(replacement_config)
    source = {
        "full_pairs": _record(paths["full_pairs"]),
        "current_pairs": _record(paths["prepared"] / PREPARED_NAMES["canonical"]),
        "current_panel_manifest": _record(panel_manifest_path),
        "development_pairs": _record(paths["development_pairs"]),
        "test_pairs": _record(paths["test_pairs"]),
        "original_collection_config": _record(paths["original_config"]),
        "original_collection_snapshot": _record(paths["original_snapshot"]),
        "original_collection_manifest": _record(paths["original_manifest"]),
        "original_votes": _record(paths["original_votes"]),
        "original_raw_votes": _record(paths["original_raw"]),
        "failed_repair_output": _record(paths["repair_output"]),
    }
    protected_files = []
    for path in sorted(paths["collection"].rglob("*")):
        if path.is_file() and path.name not in {"final_votes.jsonl", "final_votes_manifest.json"}:
            record = _record(path)
            record["relative_path"] = path.relative_to(paths["collection"]).as_posix()
            protected_files.append(record)
    policy = {
        "schema_version": 1,
        "policy_id": REQUEST_ID,
        "status": "frozen",
        "request_path": str(request_file),
        "request_sha256": request_sha256,
        "selection_seed": 13,
        "selection_rule": SELECTION_RULE,
        "candidate_rank": candidate_rank,
        "candidate_rank_after_current_panel": 1,
        "removed_pair_id": removed_id,
        "removed_group_id": removed_matches[0]["group_id"],
        "replacement_pair_id": candidate["pair_id"],
        "replacement_group_id": candidate["group_id"],
        "replacement_pair": candidate,
        "current_panel_pair_ids": current_ids,
        "source": source,
        "original_prepared_files": original_prepared_files,
        "original_collection_protected_files": protected_files,
        "original_collection_protocol": original["config"],
        "original_collection_total_gpu_hours": original["original_cost"],
        "failed_vote_id": original["failed_vote_id"],
        "failed_repair_total_gpu_hours": original["repair_cost"],
        "failed_repair_valid": False,
        "prompt_builder": PROMPT_BUILDER,
        "max_attempts": 4,
        "replacement_collection": {
            "pairs_path": str(paths["replacement_pairs"].resolve()),
            "pairs_sha256": _sha256_bytes(replacement_pairs_payload),
            "config_path": str(paths["replacement_config"].resolve()),
            "config_sha256": _sha256_bytes(replacement_config_payload),
            "output_dir": str(paths["replacement_collection"].resolve()),
            "config": replacement_config,
        },
        "prepared_dir": str(paths["prepared"].resolve()),
        "archive_dir": str(paths["archive"].resolve()),
        "staging_dir": str(paths["staging"].resolve()),
        "final_votes_path": str(paths["final_votes"].resolve()),
        "final_votes_manifest_path": str(paths["final_manifest"].resolve()),
        "expected": {
            "pair_count": PANEL_PAIR_COUNT,
            "original_valid_vote_count": ORIGINAL_VALID_VOTE_COUNT,
            "removed_original_vote_count": REMOVED_ORIGINAL_VOTE_COUNT,
            "preserved_original_vote_count": PRESERVED_ORIGINAL_VOTE_COUNT,
            "replacement_valid_vote_count": REPLACEMENT_VALID_VOTE_COUNT,
            "final_valid_vote_count": FINAL_VALID_VOTE_COUNT,
            "votes_per_pair_per_judge": VOTES_PER_PAIR_PER_JUDGE,
        },
        "single_replacement_only": True,
        "no_second_candidate": True,
        "human_label_used_for_selection": False,
        "votes_used_for_selection": False,
        "cost_used_for_selection": False,
        "test_results_used_for_selection": False,
        "test_labels_read": False,
        "test_results_read_or_modified": False,
        "legacy_repair_or_merge_repair_allowed": False,
        "incomplete_replacement_finalize_allowed": False,
        "downstream_rule": "finalize_then_fit_calibrator_then_online_cost",
    }
    _freeze_json(paths["policy"], policy)
    policy_sha256 = sha256_file(paths["policy"])
    _freeze_bytes(paths["replacement_pairs"], replacement_pairs_payload)
    _freeze_bytes(paths["replacement_config"], replacement_config_payload)
    selection_manifest = {
        "schema_version": 1,
        "status": "frozen",
        "selection_rule": SELECTION_RULE,
        "selection_seed": 13,
        "policy_path": str(paths["policy"].resolve()),
        "policy_sha256": policy_sha256,
        "source": source,
        "original_prepared_files": original_prepared_files,
        "current_panel_pair_count": PANEL_PAIR_COUNT,
        "current_panel_group_count": PANEL_PAIR_COUNT,
        "candidate_rank": candidate_rank,
        "candidate_rank_after_current_panel": 1,
        "removed_pair_id": removed_id,
        "removed_group_id": removed_matches[0]["group_id"],
        "replacement_pair_id": candidate["pair_id"],
        "replacement_group_id": candidate["group_id"],
        "replacement_pair_sha256": _sha256_bytes(_jsonl_bytes([candidate])),
        "overlap_validation": overlap,
        "replacement_pairs": _record(paths["replacement_pairs"]),
        "replacement_config": _record(paths["replacement_config"]),
        "original_collection_manifest_sha256": source["original_collection_manifest"]["sha256"],
        "original_votes_sha256": source["original_votes"]["sha256"],
        "failed_repair_output_sha256": source["failed_repair_output"]["sha256"],
        "failed_repair_valid": False,
        "single_replacement_only": True,
        "no_second_candidate": True,
        "human_label_used_for_selection": False,
        "votes_used_for_selection": False,
        "cost_used_for_selection": False,
        "test_results_used_for_selection": False,
        "test_labels_read": False,
        "test_results_read_or_modified": False,
    }
    _freeze_json(paths["selection_manifest"], selection_manifest)
    return selection_manifest


def _load_policy(policy_path: str | Path) -> tuple[Path, dict[str, Any], str]:
    path = Path(policy_path).resolve()
    policy = read_json(path)
    if (
        policy.get("schema_version") != 1
        or policy.get("policy_id") != REQUEST_ID
        or policy.get("status") != "frozen"
        or policy.get("selection_seed") != 13
        or policy.get("selection_rule") != SELECTION_RULE
        or policy.get("candidate_rank") != PANEL_PAIR_COUNT + 1
        or policy.get("candidate_rank_after_current_panel") != 1
        or policy.get("removed_pair_id") != REMOVED_PAIR_ID
        or policy.get("single_replacement_only") is not True
        or policy.get("no_second_candidate") is not True
        or policy.get("human_label_used_for_selection") is not False
        or policy.get("votes_used_for_selection") is not False
        or policy.get("cost_used_for_selection") is not False
        or policy.get("test_results_used_for_selection") is not False
        or policy.get("test_labels_read") is not False
        or policy.get("test_results_read_or_modified") is not False
        or policy.get("legacy_repair_or_merge_repair_allowed") is not False
        or policy.get("incomplete_replacement_finalize_allowed") is not False
        or policy.get("failed_repair_valid") is not False
        or policy.get("max_attempts") != 4
        or len(policy.get("current_panel_pair_ids", [])) != PANEL_PAIR_COUNT
    ):
        raise ValueError("Replacement policy is not the frozen single-candidate fail-closed policy")
    return path, policy, sha256_file(path)


def _recompute_frozen_selection(policy: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Independently prove that the policy still names deterministic rank 1025."""
    full_path = _validate_record(policy["source"]["full_pairs"])
    full_rows = _canonical_rows(full_path)
    slices = deterministic_slices(full_rows, 13, {"panel": PANEL_PAIR_COUNT, "replacement": 1})
    expected_ids = sorted(row["pair_id"] for row in slices["panel"])
    if (
        policy["current_panel_pair_ids"] != expected_ids
        or policy["replacement_pair"] != slices["replacement"][0]
        or policy["replacement_pair_id"] != slices["replacement"][0]["pair_id"]
        or policy["replacement_group_id"] != slices["replacement"][0]["group_id"]
        or policy["removed_pair_id"] not in expected_ids
    ):
        raise ValueError("Frozen policy does not match the independently recomputed rank-1025 candidate")
    return slices


def make_replacement_collection_config(policy_path: str | Path) -> dict[str, Any]:
    """Materialize only the already frozen pair/config; this never selects or samples."""
    _, policy, policy_sha256 = _load_policy(policy_path)
    _recompute_frozen_selection(policy)
    replacement = policy["replacement_collection"]
    pairs_path = Path(replacement["pairs_path"]).resolve()
    config_path = Path(replacement["config_path"]).resolve()
    _freeze_jsonl(pairs_path, [policy["replacement_pair"]])
    _freeze_json(config_path, replacement["config"])
    if sha256_file(pairs_path) != replacement["pairs_sha256"] or sha256_file(config_path) != replacement["config_sha256"]:
        raise ValueError("Frozen replacement pair/config hash mismatch")
    return {
        "status": "frozen",
        "policy_sha256": policy_sha256,
        "replacement_pair_id": policy["replacement_pair_id"],
        "pairs_path": str(pairs_path),
        "pairs_sha256": sha256_file(pairs_path),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "single_replacement_only": True,
        "no_second_candidate": True,
    }


def _validate_replacement_collection(policy: dict[str, Any]) -> dict[str, Any]:
    replacement = policy["replacement_collection"]
    pairs_path = Path(replacement["pairs_path"]).resolve()
    config_path = Path(replacement["config_path"]).resolve()
    if sha256_file(pairs_path) != replacement["pairs_sha256"] or sha256_file(config_path) != replacement["config_sha256"]:
        raise ValueError("Replacement collection pairs/config differ from frozen policy")
    if list(read_jsonl(pairs_path)) != [policy["replacement_pair"]]:
        raise ValueError("Replacement collection must contain only the frozen candidate")
    config = read_json(config_path)
    if config != replacement["config"]:
        raise ValueError("Replacement collection config content differs from frozen policy")
    _validate_config(config)
    output = Path(replacement["output_dir"]).resolve()
    snapshot_path = output / "collection_config.json"
    manifest_path = output / "collection_manifest.json"
    votes_path = output / "votes.jsonl"
    raw_path = output / "raw_votes.jsonl"
    if read_json(snapshot_path) != config:
        raise ValueError("Replacement collection snapshot differs from frozen config")
    manifest = read_json(manifest_path)
    signature = stable_id("vote_collection", {"config": config, "pairs_sha256": sha256_file(pairs_path)}, length=64)
    if (
        manifest.get("status") != "completed"
        or manifest.get("valid_panel_ready") is not True
        or manifest.get("valid_vote_count") != REPLACEMENT_VALID_VOTE_COUNT
        or manifest.get("pair_count") != 1
        or manifest.get("planned_vote_count") != REPLACEMENT_VALID_VOTE_COUNT
        or manifest.get("max_attempts") != 4
        or manifest.get("collection_signature") != signature
        or manifest.get("pairs_sha256") != sha256_file(pairs_path)
        or manifest.get("judges") != config["judges"]
        or manifest.get("sampling") != config["sampling"]
        or manifest.get("chat_template_kwargs", {}) != config.get("chat_template_kwargs", {})
    ):
        raise ValueError("Replacement collection must be completed with a valid balanced 16-vote panel")
    replacement_cost = _finite_positive(manifest.get("measured_total_gpu_hours"), "Replacement collection cost")
    for name, path in (("valid_votes", votes_path), ("raw_votes", raw_path)):
        evidence = manifest.get("outputs", {}).get(name, {})
        if Path(evidence.get("path", "")).resolve() != path.resolve() or evidence.get("sha256") != sha256_file(path):
            raise ValueError(f"Replacement collection output path/hash mismatch: {name}")
    raw_rows = list(read_jsonl(raw_path))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        grouped[str(row.get("vote_id"))].append(row)
    pair_id = policy["replacement_pair_id"]
    expected_ids = {
        _vote_id(pair_id, judge_id, sample_index)
        for judge_id in ("cheap", "strong")
        for sample_index in range(VOTES_PER_PAIR_PER_JUDGE)
    }
    if set(grouped) != expected_ids:
        raise ValueError("Replacement raw votes must cover exactly the candidate's 16 vote IDs")
    for vote_id, attempts in grouped.items():
        attempts.sort(key=lambda row: row["attempt"])
        if [row["attempt"] for row in attempts] != list(range(len(attempts))):
            raise ValueError(f"Replacement raw attempts are duplicate or non-contiguous: {vote_id}")
        if any(row.get("collection_signature") != signature for row in attempts):
            raise ValueError("Replacement raw vote collection signature mismatch")
    selected = sorted(
        (
            normalize_vote(first_valid)
            for vote_id in expected_ids
            if (first_valid := _first_valid(grouped[vote_id])) is not None
        ),
        key=lambda row: (row["pair_id"], row["judge_id"], row["sample_index"], row["vote_id"]),
    )
    votes = load_votes(votes_path, {pair_id})
    if len(selected) != REPLACEMENT_VALID_VOTE_COUNT or votes != selected:
        raise ValueError("Replacement valid votes must be exactly the 16 first-valid raw attempts")
    panel = validate_complete_panel(votes, {pair_id}, {"cheap", "strong"})
    if panel["votes_per_pair_judge"] != VOTES_PER_PAIR_PER_JUDGE:
        raise ValueError("Replacement panel must have eight votes per judge")
    return {
        "config": config,
        "manifest": manifest,
        "votes": votes,
        "panel": panel,
        "cost": replacement_cost,
        "signature": signature,
        "paths": {
            "pairs": pairs_path,
            "config": config_path,
            "snapshot": snapshot_path,
            "manifest": manifest_path,
            "votes": votes_path,
            "raw": raw_path,
        },
    }


def _archive_manifest(policy: dict[str, Any]) -> dict[str, Any]:
    prepared = Path(policy["prepared_dir"]).resolve()
    archive = Path(policy["archive_dir"]).resolve()
    files = []
    for old in policy["original_prepared_files"]:
        relative = old["relative_path"]
        files.append({
            "relative_path": relative,
            "source_path": str((prepared / relative).resolve()),
            "archive_path": str((archive / relative).resolve()),
            "sha256": old["sha256"],
            "bytes": old["bytes"],
        })
    return {
        "schema_version": 1,
        "status": "completed",
        "archive_type": "pre_replacement_prepared_panel_v1",
        "source_dir": str(prepared),
        "archive_dir": str(archive),
        "files": sorted(files, key=lambda row: row["relative_path"]),
        "overwrite_allowed": False,
    }


def _ensure_archive(policy: dict[str, Any]) -> dict[str, Any]:
    prepared = Path(policy["prepared_dir"]).resolve()
    archive = Path(policy["archive_dir"]).resolve()
    expected = _archive_manifest(policy)
    manifest_path = archive / "archive_manifest.json"
    if archive.exists():
        if read_json(manifest_path) != expected:
            raise ValueError("Existing replacement archive differs; refusing to overwrite it")
    else:
        current = _prepared_records(prepared)
        if current != sorted(policy["original_prepared_files"], key=lambda row: row["relative_path"]):
            raise ValueError("Prepared panel differs from frozen pre-replacement hashes; archive refused")
        for record in expected["files"]:
            source = prepared / record["relative_path"]
            destination = archive / record["relative_path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as src, destination.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            if sha256_file(destination) != record["sha256"]:
                raise RuntimeError("Archived prepared file hash verification failed")
        _freeze_json(manifest_path, expected)
    expected_paths = {
        (archive / record["relative_path"]).resolve() for record in expected["files"]
    } | {manifest_path.resolve()}
    actual_paths = {path.resolve() for path in archive.rglob("*") if path.is_file()}
    if actual_paths != expected_paths:
        raise ValueError("Replacement archive contains missing or extra files")
    for record in expected["files"]:
        path = archive / record["relative_path"]
        if sha256_file(path) != record["sha256"] or path.stat().st_size != record["bytes"]:
            raise ValueError("Replacement archive content differs from frozen original")
    return {"manifest": expected, "manifest_path": manifest_path, "manifest_sha256": sha256_file(manifest_path)}


def _prepared_records(prepared: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted(prepared.rglob("*")):
        if path.is_file():
            record = _record(path)
            record["relative_path"] = path.relative_to(prepared).as_posix()
            records.append(record)
    return sorted(records, key=lambda row: row["relative_path"])


def _content_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare prepared content independently of staging/committed absolute paths."""
    return [
        {
            "relative_path": record["relative_path"],
            "sha256": record["sha256"],
            "bytes": record["bytes"],
        }
        for record in sorted(records, key=lambda row: row["relative_path"])
    ]


def _derived_panel_rows(new_rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    pt_rows, sft_rows = [], []
    for pair in new_rows:
        pt, sft = original_rows(pair)
        pt_rows.append(pt)
        sft_rows.append(sft)
    return {
        "canonical": new_rows,
        "labels": [{"pair_id": row["pair_id"], "human_label": row["human_label"]} for row in new_rows],
        "pt": pt_rows,
        "sft": sft_rows,
    }


def _build_staging(
    policy: dict[str, Any], policy_sha256: str, archive: dict[str, Any], paths: dict[str, Path],
) -> dict[str, Any]:
    archive_dir = Path(policy["archive_dir"]).resolve()
    prepared = Path(policy["prepared_dir"]).resolve()
    staging = Path(policy["staging_dir"]).resolve() / "prepared"
    old_rows = _canonical_rows(archive_dir / PREPARED_NAMES["canonical"], PANEL_PAIR_COUNT)
    matches = [index for index, row in enumerate(old_rows) if row["pair_id"] == policy["removed_pair_id"]]
    if len(matches) != 1 or policy["replacement_pair_id"] in {row["pair_id"] for row in old_rows}:
        raise ValueError("Staging replacement must remove exactly one old pair and add one new pair")
    new_rows = list(old_rows)
    new_rows[matches[0]] = policy["replacement_pair"]
    if len(new_rows) != PANEL_PAIR_COUNT or len({row["group_id"] for row in new_rows}) != PANEL_PAIR_COUNT:
        raise ValueError("Replacement staging must retain exactly 1024 distinct pair/group IDs")
    development = _canonical_rows(paths["development_pairs"], 512)
    test = _canonical_rows(paths["test_pairs"], 512)
    existing = {_pair_content_key(row) for row in new_rows}
    prompts = {prompt_key(row) for row in new_rows}
    ids = {row["pair_id"] for row in new_rows}
    groups = {row["group_id"] for row in new_rows}
    for split, rows in (("development", development), ("test", test)):
        if (
            ids.intersection(row["pair_id"] for row in rows)
            or groups.intersection(row["group_id"] for row in rows)
            or prompts.intersection(prompt_key(row) for row in rows)
            or existing.intersection(_pair_content_key(row) for row in rows)
        ):
            raise ValueError(f"Final calibration panel overlaps {split} by ID/group/prompt/content")
    derived = _derived_panel_rows(new_rows)
    expected_payloads = {name: _jsonl_bytes(rows) for name, rows in derived.items()}
    if not staging.exists():
        write_pair_set(staging, "helpsteer3_calibration_1024", new_rows, labels=True)
    for name, payload in expected_payloads.items():
        path = staging / PREPARED_NAMES[name]
        if not path.is_file() or path.read_bytes() != payload:
            raise ValueError(f"Staging derived file differs from write_pair_set/original_rows: {name}")
    if list(read_jsonl(staging / PREPARED_NAMES["canonical"])) != new_rows:
        raise ValueError("Staging canonical pairs do not implement the single replacement")
    if list(read_jsonl(staging / PREPARED_NAMES["labels"])) != derived["labels"]:
        raise ValueError("Staging labels do not match the replacement canonical pairs")
    for index, (old, new) in enumerate(zip(old_rows, new_rows)):
        if index != matches[0] and old != new:
            raise ValueError("Staging modified a non-target canonical pair")
    old_panel = read_json(archive_dir / PREPARED_NAMES["panel_manifest"])
    outputs = {
        name: {
            "path": str((prepared / PREPARED_NAMES[name]).resolve()),
            "sha256": _sha256_bytes(payload),
        }
        for name, payload in expected_payloads.items()
    }
    panel_manifest = dict(old_panel)
    panel_manifest.update({
        "pair_count": PANEL_PAIR_COUNT,
        "group_count": PANEL_PAIR_COUNT,
        "outputs": outputs,
        "replacement": {
            "policy_sha256": policy_sha256,
            "candidate_rank": policy["candidate_rank"],
            "removed_pair_id": policy["removed_pair_id"],
            "replacement_pair_id": policy["replacement_pair_id"],
            "selection_rule": SELECTION_RULE,
            "single_replacement_only": True,
            "no_second_candidate": True,
            "archive_manifest_sha256": archive["manifest_sha256"],
            "pre_replacement_panel_manifest_sha256": sha256_file(archive_dir / PREPARED_NAMES["panel_manifest"]),
        },
    })
    _freeze_json(staging / PREPARED_NAMES["panel_manifest"], panel_manifest)
    expected_files = sorted(PREPARED_NAMES.values())
    actual_files = sorted(path.name for path in staging.iterdir() if path.is_file())
    if actual_files != expected_files:
        raise ValueError("Staging prepared panel has missing or extra files")
    post_records = _prepared_records(staging)
    return {
        "old_rows": old_rows,
        "new_rows": new_rows,
        "derived": derived,
        "panel_manifest": panel_manifest,
        "staging": staging,
        "post_records": post_records,
        "final_votes_pair_ids": {row["pair_id"] for row in new_rows},
    }


def _commit_prepared(policy: dict[str, Any], staging: dict[str, Any]) -> None:
    prepared = Path(policy["prepared_dir"]).resolve()
    old_records = _content_records(policy["original_prepared_files"])
    new_records = _content_records(staging["post_records"])
    current = _content_records(_prepared_records(prepared))
    if current == new_records:
        return
    if current != old_records:
        raise ValueError("Refusing to replace a prepared panel that is neither frozen old nor expected new")
    backup = Path(policy["staging_dir"]).resolve() / "prepared_commit_backup"
    if backup.exists():
        raise ValueError("A previous prepared commit backup requires manual recovery")
    backup.parent.mkdir(parents=True, exist_ok=True)
    os.replace(prepared, backup)
    try:
        os.replace(staging["staging"], prepared)
    except BaseException:
        os.replace(backup, prepared)
        raise
    if _content_records(_prepared_records(prepared)) != new_records:
        raise RuntimeError("Committed prepared panel hash verification failed")
    shutil.rmtree(backup)


def finalize_calibration_replacement(policy_path: str | Path) -> dict[str, Any]:
    """Finalize only the frozen candidate's complete collection; never select another."""
    _, policy, policy_sha256 = _load_policy(policy_path)
    root = Path(policy["source"]["full_pairs"]["path"]).resolve().parents[4]
    paths = _paths(root)
    if paths["policy"].resolve() != Path(policy_path).resolve():
        raise ValueError("Replacement policy must be at the frozen replacement1 path")
    selection = read_json(paths["selection_manifest"])
    if (
        selection.get("status") != "frozen"
        or selection.get("policy_sha256") != policy_sha256
        or selection.get("replacement_pair_id") != policy["replacement_pair_id"]
        or selection.get("removed_pair_id") != policy["removed_pair_id"]
        or selection.get("no_second_candidate") is not True
    ):
        raise ValueError("Replacement selection manifest does not match frozen policy")
    for name, record in policy["source"].items():
        if name not in {"current_pairs", "current_panel_manifest"}:
            _validate_record(record)
    expected_selection = _recompute_frozen_selection(policy)
    original = _original_collection_evidence(
        paths, policy["current_panel_pair_ids"], policy["removed_pair_id"],
    )
    replacement = _validate_replacement_collection(policy)
    archive = _ensure_archive(policy)
    archived_rows = _canonical_rows(
        Path(policy["archive_dir"]).resolve() / PREPARED_NAMES["canonical"], PANEL_PAIR_COUNT,
    )
    if archived_rows != expected_selection["panel"]:
        raise ValueError("Archived panel is not the original deterministic first 1024 groups")
    staging = _build_staging(policy, policy_sha256, archive, paths)
    final_votes = sorted(
        [*original["preserved"], *replacement["votes"]],
        key=lambda row: (row["pair_id"], row["judge_id"], row["sample_index"], row["vote_id"]),
    )
    if (
        len(original["removed"]) != REMOVED_ORIGINAL_VOTE_COUNT
        or len(original["preserved"]) != PRESERVED_ORIGINAL_VOTE_COUNT
        or len(replacement["votes"]) != REPLACEMENT_VALID_VOTE_COUNT
        or len(final_votes) != FINAL_VALID_VOTE_COUNT
        or len({row["vote_id"] for row in final_votes}) != FINAL_VALID_VOTE_COUNT
    ):
        raise ValueError("Replacement vote accounting must be 16383-15+16=16384")
    panel = validate_complete_panel(final_votes, staging["final_votes_pair_ids"], {"cheap", "strong"})
    if panel["votes_per_pair_judge"] != VOTES_PER_PAIR_PER_JUDGE:
        raise ValueError("Final replacement panel is not complete at 1024x2x8")
    final_payload = _jsonl_bytes(final_votes)
    final_sha256 = _sha256_bytes(final_payload)
    combined_cost = math.fsum([
        original["original_cost"], original["repair_cost"], replacement["cost"],
    ])
    if not math.isfinite(combined_cost) or combined_cost <= 0:
        raise ValueError("Combined replacement cost must be finite and positive")
    old_prepared = sorted(policy["original_prepared_files"], key=lambda row: row["relative_path"])
    current_prepared = _content_records(_prepared_records(paths["prepared"]))
    if current_prepared not in (
        _content_records(old_prepared), _content_records(staging["post_records"]),
    ):
        raise ValueError("Current prepared panel is neither the archived old nor expected new panel")
    _freeze_bytes(paths["final_votes"], final_payload)
    for record in policy["original_collection_protected_files"]:
        path = paths["collection"] / record["relative_path"]
        if sha256_file(path) != record["sha256"] or path.stat().st_size != record["bytes"]:
            raise RuntimeError("Original collection/raw/votes/shards changed during replacement finalize")
    if sha256_file(paths["repair_output"]) != policy["source"]["failed_repair_output"]["sha256"]:
        raise RuntimeError("Failed repair provenance changed during replacement finalize")
    _commit_prepared(policy, staging)
    post_prepared = []
    for record in staging["post_records"]:
        committed = dict(record)
        committed["path"] = str((paths["prepared"] / record["relative_path"]).resolve())
        post_prepared.append(committed)
    final_manifest = {
        "schema_version": 1,
        "status": "completed",
        "replacement_type": "single_deterministic_pair_replacement_v1",
        "finalization_id": stable_id("calibration_replacement", {
            "policy_sha256": policy_sha256,
            "removed_pair_id": policy["removed_pair_id"],
            "replacement_pair_id": policy["replacement_pair_id"],
        }, length=64),
        "policy_path": str(paths["policy"].resolve()),
        "policy_sha256": policy_sha256,
        "selection_manifest_path": str(paths["selection_manifest"].resolve()),
        "selection_manifest_sha256": sha256_file(paths["selection_manifest"]),
        "candidate_rank": policy["candidate_rank"],
        "removed_pair_id": policy["removed_pair_id"],
        "removed_group_id": policy["removed_group_id"],
        "replacement_pair_id": policy["replacement_pair_id"],
        "replacement_group_id": policy["replacement_group_id"],
        "pair_count": PANEL_PAIR_COUNT,
        "judge_ids": ["cheap", "strong"],
        "votes_per_pair_per_judge": VOTES_PER_PAIR_PER_JUDGE,
        "pre_replacement_valid_vote_count": ORIGINAL_VALID_VOTE_COUNT,
        "removed_original_vote_count": REMOVED_ORIGINAL_VOTE_COUNT,
        "preserved_original_vote_count": PRESERVED_ORIGINAL_VOTE_COUNT,
        "replacement_valid_vote_count": REPLACEMENT_VALID_VOTE_COUNT,
        "post_replacement_valid_vote_count": FINAL_VALID_VOTE_COUNT,
        "vote_accounting_rule": "16383_original_minus_15_removed_pair_plus_16_first_valid_replacement_equals_16384",
        "duplicate_vote_count": 0,
        "copied_vote_count": 0,
        "synthetic_vote_count": 0,
        "valid_panel_ready": True,
        "valid_all_groups_balanced": True,
        "panel_validation": panel,
        "final_votes_path": str(paths["final_votes"].resolve()),
        "final_votes_sha256": final_sha256,
        "archive": {
            "archive_dir": archive["manifest"]["archive_dir"],
            "archive_manifest_path": str(archive["manifest_path"].resolve()),
            "archive_manifest_sha256": archive["manifest_sha256"],
            "files": archive["manifest"]["files"],
            "overwrite_allowed": False,
        },
        "prepared": {
            "pre_replacement_files": old_prepared,
            "post_replacement_files": post_prepared,
            "panel_manifest": staging["panel_manifest"],
            "training_pair_ids": sorted(staging["final_votes_pair_ids"]),
        },
        "cost": {
            "cost_unit": "gpu_hour",
            "original_collection_total_gpu_hours": original["original_cost"],
            "failed_repair_total_gpu_hours": original["repair_cost"],
            "replacement_collection_total_gpu_hours": replacement["cost"],
            "combined_total_gpu_hours": combined_cost,
            "scope": "original_all_attempts_loads_plus_failed_repair_plus_replacement_all_attempts_loads",
        },
        "lineage": {
            "source": policy["source"],
            "original_collection_protected_files": policy["original_collection_protected_files"],
            "original_collection_signature": original["manifest"]["collection_signature"],
            "failed_vote_id": original["failed_vote_id"],
            "failed_repair_output_sha256": sha256_file(paths["repair_output"]),
            "failed_repair_run_id": original["repair"].get("repair_run_id"),
            "failed_repair_valid": False,
            "replacement_collection_signature": replacement["signature"],
            "replacement_collection": {
                name: _record(path) for name, path in replacement["paths"].items()
            },
            "replacement_selection_rule": "first_valid_attempt_per_vote_id",
            "original_vote_selection_rule": "drop_entire_removed_pair_and_preserve_every_other_record",
            "prompt_builder": PROMPT_BUILDER,
            "max_attempts": 4,
        },
        "original_collection_artifacts_modified": False,
        "original_repair_artifacts_modified": False,
        "single_replacement_only": True,
        "no_second_candidate": True,
        "legacy_repair_or_merge_repair_allowed": False,
        "test_labels_read": False,
        "test_results_read_or_modified": False,
        "downstream_rule": "finalize_then_fit_calibrator_then_online_cost",
    }
    _freeze_json(paths["final_manifest"], final_manifest)
    if read_json(paths["final_manifest"]) != final_manifest or sha256_file(paths["final_votes"]) != final_sha256:
        raise RuntimeError("Final replacement output verification failed")
    if _content_records(_prepared_records(paths["prepared"])) != _content_records(staging["post_records"]):
        raise RuntimeError("Final prepared panel does not match validated staging")
    return final_manifest
