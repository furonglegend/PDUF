"""One-shot real repair for a single missing calibration vote.

The source vote bank, raw attempts, shards, and collection manifest are strictly
read-only.  ``run`` writes one independent repair output; ``merge`` alone may
create final_votes.jsonl and final_votes_manifest.json.  No label or test-result
input is accepted by either stage.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .io_utils import read_json, read_jsonl, sha256_file, stable_id, write_json, write_jsonl
from .vote_collection import (
    _default_llm_factory,
    _default_sampling_factory,
    _exclusive_run_lock,
    _first_valid,
    _load_pairs,
    _validate_config,
    _vote_id,
    build_judge_messages,
)
from .votes import choice_to_canonical, load_votes, normalize_vote, parse_raw_choice, validate_complete_panel


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _payload_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _code_hashes() -> dict[str, dict[str, str]]:
    package = Path(__file__).resolve().parent
    paths = {
        "calibration_repair": Path(__file__).resolve(),
        "vote_collection": package / "vote_collection.py",
        "votes": package / "votes.py",
        "repair_entrypoint": package.parent / "scripts/repair_calibration_vote.py",
    }
    return {
        name: {"path": str(path), "sha256": sha256_file(path)}
        for name, path in paths.items()
    }


def _load_policy(policy_path: str | Path) -> tuple[Path, dict[str, Any], str]:
    path = Path(policy_path).resolve()
    policy = read_json(path)
    if policy.get("schema_version") != 1 or policy.get("status") != "frozen":
        raise ValueError("Calibration repair policy must have schema_version=1 and status=frozen")
    for field in (
        "policy_frozen_before_sampling",
        "original_artifacts_mutation_allowed",
        "copy_or_synthetic_allowed",
        "calibration_human_labels_used_by_repair",
        "test_labels_read",
        "test_results_read_or_modified",
    ):
        expected = field == "policy_frozen_before_sampling"
        if policy.get(field) is not expected:
            raise ValueError(f"Frozen repair policy audit field is invalid: {field}")
    if policy.get("source_manifest_status_required") != "completed":
        raise ValueError("Repair requires a completed source collection manifest")
    if policy.get("source_valid_panel_ready_required") is not False:
        raise ValueError("Repair requires an incomplete source valid panel")
    target = policy.get("target", {})
    vote_id = _vote_id(target["pair_id"], target["judge_id"], target["sample_index"])
    if target.get("vote_id") != vote_id or target.get("order") != vote_id.rsplit(":", 1)[1]:
        raise ValueError("Frozen target vote identity is inconsistent")
    if target.get("parent_attempt_indices") != [0, 1, 2, 3]:
        raise ValueError("Repair requires exactly the original four invalid parent attempts")
    repair = policy.get("repair", {})
    if (
        repair.get("max_repair_attempts") != 1
        or repair.get("attempt") != 4
        or repair.get("batch_size") != 1
        or repair.get("physical_gpu") != 1
    ):
        raise ValueError("Repair is frozen to one batch=1 attempt=4 sample on physical GPU1")
    parents = policy.get("parent_raw_sha256", [])
    if len(parents) != 4 or [row.get("attempt") for row in parents] != [0, 1, 2, 3]:
        raise ValueError("Frozen policy must contain four ordered parent raw hashes")
    if any(not isinstance(row.get("sha256"), str) or len(row["sha256"]) != 64 for row in parents):
        raise ValueError("Frozen parent raw hashes must be SHA256 values")
    panel = policy.get("expected_panel", {})
    if (
        panel.get("pair_count", 0) <= 0
        or panel.get("judge_ids") != ["cheap", "strong"]
        or panel.get("votes_per_pair_per_judge", 0) <= 0
        or panel.get("post_repair_valid_vote_count") != panel.get("pre_repair_valid_vote_count", 0) + 1
        or panel.get("post_repair_valid_vote_count") != (
            panel["pair_count"] * 2 * panel["votes_per_pair_per_judge"]
        )
    ):
        raise ValueError("Frozen expected-panel counts are inconsistent")
    source_dir = Path(policy["source_collection_output_dir"]).resolve()
    repair_output = Path(policy["repair_output_path"]).resolve()
    final_votes = Path(policy["final_votes_path"]).resolve()
    final_manifest = Path(policy["final_votes_manifest_path"]).resolve()
    if source_dir == repair_output or source_dir in repair_output.parents:
        raise ValueError("Repair output must be independent of the source collection directory")
    if final_votes != source_dir / "final_votes.jsonl" or final_manifest != source_dir / "final_votes_manifest.json":
        raise ValueError("Final outputs have fixed names inside the source collection directory")
    protected = {
        source_dir / name for name in (
            "votes.jsonl", "raw_votes.jsonl", "collection_manifest.json", "collection_config.json",
        )
    }
    if repair_output in protected or final_votes in protected or final_manifest in protected:
        raise ValueError("Repair/final outputs must not replace original collection artifacts")
    return path, policy, sha256_file(path)


def _validate_source(policy: dict[str, Any]) -> dict[str, Any]:
    config_path = Path(policy["source_collection_config_path"]).resolve()
    pairs_path = Path(policy["source_pairs_path"]).resolve()
    source_dir = Path(policy["source_collection_output_dir"]).resolve()
    votes_path = source_dir / "votes.jsonl"
    raw_path = source_dir / "raw_votes.jsonl"
    manifest_path = source_dir / "collection_manifest.json"
    snapshot_path = source_dir / "collection_config.json"
    if (
        votes_path != Path(policy["source_votes_path"]).resolve()
        or raw_path != Path(policy["source_raw_votes_path"]).resolve()
        or manifest_path != Path(policy["source_collection_manifest_path"]).resolve()
    ):
        raise ValueError("Frozen source paths do not match the collection output directory")
    if sha256_file(config_path) != policy["source_collection_config_sha256"]:
        raise ValueError("Source collection config hash differs from frozen policy")
    if sha256_file(snapshot_path) != policy["source_collection_config_snapshot_sha256"]:
        raise ValueError("Source collection config snapshot hash differs from frozen policy")
    if sha256_file(pairs_path) != policy["source_pairs_sha256"]:
        raise ValueError("Canonical pairs hash differs from frozen policy")
    config = read_json(config_path)
    _validate_config(config)
    if read_json(snapshot_path) != config:
        raise ValueError("Source collection config snapshot content differs from source config")
    if Path(config["pairs_path"]).resolve() != pairs_path or Path(config["output_dir"]).resolve() != source_dir:
        raise ValueError("Source config pairs/output paths differ from frozen policy")
    pairs = _load_pairs(config)
    pair_ids = {pair["pair_id"] for pair in pairs}
    panel = policy["expected_panel"]
    if (
        len(pairs) != panel["pair_count"]
        or config["votes_per_pair_per_judge"] != panel["votes_per_pair_per_judge"]
        or sorted(config["judges"]) != panel["judge_ids"]
    ):
        raise ValueError("Source config/pairs do not match frozen expected-panel dimensions")
    signature = stable_id(
        "vote_collection", {"config": config, "pairs_sha256": sha256_file(pairs_path)}, length=64,
    )
    if signature != policy["source_collection_signature"]:
        raise ValueError("Source collection signature differs from frozen policy")
    target = policy["target"]
    judge = config["judges"][target["judge_id"]]
    if (
        judge["model"] != policy["model"]["model"]
        or judge["revision"] != policy["model"]["revision"]
        or judge.get("tensor_parallel_size", 1) != 1
    ):
        raise ValueError("Repair model/revision/TP differs from the frozen source judge")
    for field in ("sampling", "chat_template_kwargs", "max_model_len", "gpu_memory_utilization"):
        if config.get(field, {}) != policy.get(field, {}):
            raise ValueError(f"Repair {field} differs from the source protocol")
    judge_index = sorted(config["judges"]).index(target["judge_id"])
    expected_seed = (
        config["seed"] + judge_index * 1_000_000 + target["sample_index"]
        + policy["repair"]["attempt"] * 1_000_000_000
    )
    if policy["repair"]["seed"] != expected_seed:
        raise ValueError("Repair seed is not the original protocol's next seed")

    manifest = read_json(manifest_path)
    if manifest.get("status") != "completed" or manifest.get("valid_panel_ready") is not False:
        raise ValueError("Repair requires a completed source collection with valid_panel_ready=false")
    if manifest.get("valid_vote_count") != panel["pre_repair_valid_vote_count"]:
        raise ValueError("Source valid vote count differs from frozen pre-repair count")
    if (
        manifest.get("collection_signature") != signature
        or Path(manifest.get("pairs_path", "")).resolve() != pairs_path
        or manifest.get("pairs_sha256") != sha256_file(pairs_path)
        or manifest.get("judges") != config["judges"]
        or manifest.get("sampling") != config["sampling"]
        or manifest.get("chat_template_kwargs", {}) != config.get("chat_template_kwargs", {})
    ):
        raise ValueError("Source manifest lineage differs from config/pairs")
    for name, path in (("raw_votes", raw_path), ("valid_votes", votes_path)):
        evidence = manifest.get("outputs", {}).get(name, {})
        if Path(evidence.get("path", "")).resolve() != path or evidence.get("sha256") != sha256_file(path):
            raise ValueError(f"Source manifest output path/hash mismatch: {name}")

    raw_rows = list(read_jsonl(raw_path))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        grouped[str(row.get("vote_id"))].append(row)
    expected_ids = {
        _vote_id(pair_id, judge_id, sample_index)
        for pair_id in pair_ids
        for judge_id in panel["judge_ids"]
        for sample_index in range(panel["votes_per_pair_per_judge"])
    }
    if set(grouped) != expected_ids:
        raise ValueError("Raw panel has missing or non-target vote IDs")
    for vote_id, attempts in grouped.items():
        attempts.sort(key=lambda row: row["attempt"])
        if [row["attempt"] for row in attempts] != list(range(len(attempts))):
            raise ValueError(f"Raw attempts are duplicate or non-contiguous: {vote_id}")
    parents = grouped[target["vote_id"]]
    if len(parents) != 4 or any(row.get("valid") is not False for row in parents):
        raise ValueError("Target must have exactly four original invalid raw attempts")
    for index, row in enumerate(parents):
        if (
            row.get("pair_id") != target["pair_id"]
            or row.get("judge_id") != target["judge_id"]
            or row.get("sample_index") != target["sample_index"]
            or row.get("order") != target["order"]
            or row.get("collection_signature") != signature
            or row.get("model") != judge["model"]
            or row.get("model_revision") != judge["revision"]
            or row.get("sampling_params", {}).get("seed") != (
                config["seed"] + judge_index * 1_000_000 + target["sample_index"] + index * 1_000_000_000
            )
        ):
            raise ValueError(f"Target parent identity/protocol mismatch at attempt {index}")
        if _payload_sha256(row) != policy["parent_raw_sha256"][index]["sha256"]:
            raise ValueError(f"Target parent raw hash mismatch at attempt {index}")

    original_votes = load_votes(votes_path, pair_ids)
    original_ids = {vote["vote_id"] for vote in original_votes}
    if original_ids != expected_ids - {target["vote_id"]}:
        raise ValueError("Original valid panel must contain every non-target vote and lack only the target")
    selected = sorted(
        (
            normalize_vote(_first_valid(grouped[vote_id]))
            for vote_id in expected_ids - {target["vote_id"]}
        ),
        key=lambda row: (row["pair_id"], row["judge_id"], row["sample_index"], row["vote_id"]),
    )
    if original_votes != selected:
        raise ValueError("Original valid votes differ from first-valid raw selection; non-target changes are forbidden")
    return {
        "config_path": config_path,
        "config": config,
        "pairs_path": pairs_path,
        "pairs": pairs,
        "pair_ids": pair_ids,
        "source_dir": source_dir,
        "votes_path": votes_path,
        "raw_path": raw_path,
        "manifest_path": manifest_path,
        "snapshot_path": snapshot_path,
        "manifest": manifest,
        "signature": signature,
        "original_votes": original_votes,
        "parents": parents,
        "hashes": {
            "source_collection_config": sha256_file(config_path),
            "source_collection_config_snapshot": sha256_file(snapshot_path),
            "source_pairs": sha256_file(pairs_path),
            "source_collection_manifest": sha256_file(manifest_path),
            "source_raw_votes": sha256_file(raw_path),
            "source_valid_votes": sha256_file(votes_path),
        },
    }


def run_calibration_repair(
    policy_path: str | Path, *, llm_factory=None, sampling_factory=None,
) -> dict[str, Any]:
    """Execute the sole frozen real sample; an existing output forbids resampling."""
    policy_file, policy, policy_sha256 = _load_policy(policy_path)
    source = _validate_source(policy)
    output_path = Path(policy["repair_output_path"]).resolve()
    lock_path = Path(policy["repair_lock_path"]).resolve()
    if lock_path.parent != output_path.parent:
        raise ValueError("Repair lock must be colocated with the independent repair output")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with _exclusive_run_lock(lock_path):
        if output_path.exists() or output_path.is_symlink():
            raise FileExistsError("Repair output already exists; the sole extra sample cannot be repeated")
        target = policy["target"]
        pair = next(pair for pair in source["pairs"] if pair["pair_id"] == target["pair_id"])
        messages = build_judge_messages(pair, source["config"]["task"], target["order"])
        run_id = f"{time.time_ns()}-{os.getpid()}"
        payload = {
            "schema_version": 1,
            "repair_type": "single_missing_calibration_vote_real_sample_v1",
            "status": "sampling_started",
            "policy_path": str(policy_file),
            "policy_sha256": policy_sha256,
            "policy_frozen_before_sampling": True,
            "calibration_human_labels_used_by_repair": False,
            "test_labels_read": False,
            "test_results_read_or_modified": False,
            "target": target,
            "repair_run_id": run_id,
            "repair_id": stable_id("calibration_repair", {
                "policy_sha256": policy_sha256, "vote_id": target["vote_id"],
                "seed": policy["repair"]["seed"],
            }, length=64),
            "started_at": _utc_now(),
            "source": source["hashes"],
            "source_collection_signature": source["signature"],
            "parent_raw_sha256": policy["parent_raw_sha256"],
            "parent_raw_combined_sha256": hashlib.sha256(
                "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in source["parents"]).encode()
            ).hexdigest(),
            "code_hashes": _code_hashes(),
            "prompt_sha256": _payload_sha256(pair["prompt"]),
            "messages_sha256": _payload_sha256(messages),
            "messages": messages,
            "device_mapping": {
                "physical_gpu": 1,
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "tensor_parallel_size": 1,
            },
        }
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
            raise ValueError("Real repair requires CUDA_VISIBLE_DEVICES=1 (physical GPU1)")
        write_json(output_path, payload)
        llm = None
        try:
            llm_factory = llm_factory or _default_llm_factory
            sampling_factory = sampling_factory or _default_sampling_factory
            judge = source["config"]["judges"][target["judge_id"]]
            load_started = time.perf_counter()
            llm = llm_factory(
                model=judge["model"], revision=judge["revision"], tensor_parallel_size=1,
                max_model_len=source["config"]["max_model_len"], max_num_seqs=1,
                gpu_memory_utilization=float(source["config"].get("gpu_memory_utilization", 0.85)),
            )
            load_seconds = time.perf_counter() - load_started
            if not math.isfinite(load_seconds) or load_seconds <= 0:
                raise RuntimeError("Repair model load timing must be positive")
            sampling_dict = {**source["config"]["sampling"], "n": 1, "seed": policy["repair"]["seed"]}
            sampling_params = sampling_factory(**sampling_dict)
            generation_started = time.perf_counter()
            results = llm.chat(
                [messages], sampling_params=sampling_params, use_tqdm=False,
                chat_template_kwargs=source["config"].get("chat_template_kwargs", {}),
            )
            elapsed = time.perf_counter() - generation_started
            if len(results) != 1 or len(results[0].outputs) != 1 or not math.isfinite(elapsed) or elapsed <= 0:
                raise RuntimeError("Repair requires exactly one output and positive measured elapsed time")
            result = results[0]
            completion = result.outputs[0]
            raw_response = completion.text if isinstance(completion.text, str) else str(completion.text)
            parse_error = None
            try:
                displayed = parse_raw_choice(raw_response)
            except ValueError as exc:
                displayed, parse_error = None, str(exc)
            generation_gpu_hours = elapsed / 3600.0
            record = {
                "vote_id": target["vote_id"], "attempt": 4,
                "pair_id": target["pair_id"], "judge_id": target["judge_id"],
                "sample_index": target["sample_index"], "order": target["order"],
                "displayed_choice": displayed,
                "canonical_choice": choice_to_canonical(displayed, target["order"]) if displayed else None,
                "raw_response": raw_response, "valid": displayed is not None,
                "parse_status": "valid" if displayed else "invalid", "parse_error": parse_error,
                "input_tokens": len(result.prompt_token_ids), "output_tokens": len(completion.token_ids),
                "latency_seconds": elapsed, "latency_scope": "repair_single_output",
                "cost": generation_gpu_hours, "cost_unit": "gpu_hour",
                "cost_allocation": "measured_single_output_gpu_hours",
                "batch_id": f"{run_id}:repair:0", "batch_elapsed_seconds": elapsed,
                "gpu_count": 1, "model": judge["model"], "model_revision": judge["revision"],
                "sampling_params": sampling_dict,
                "chat_template_kwargs": source["config"].get("chat_template_kwargs", {}),
                "run_id": run_id, "collection_signature": source["signature"],
            }
            if displayed:
                normalize_vote(record)
            load_gpu_hours = load_seconds / 3600.0
            payload.update({
                "status": "completed", "finished_at": _utc_now(),
                "valid": displayed is not None, "merge_eligible": displayed is not None,
                "repair_record": record, "repair_record_sha256": _payload_sha256(record),
                "model_load": {
                    "seconds": load_seconds, "gpu_hours": load_gpu_hours,
                    "gpu_count": 1, "physical_gpu": 1,
                },
                "generation_seconds": elapsed, "generation_gpu_hours": generation_gpu_hours,
                "repair_total_gpu_hours": generation_gpu_hours + load_gpu_hours,
            })
            write_json(output_path, payload)
            return payload
        except BaseException as exc:
            payload.update({
                "status": "failed", "finished_at": _utc_now(), "valid": False,
                "merge_eligible": False, "error": f"{type(exc).__name__}: {exc}",
            })
            write_json(output_path, payload)
            raise
        finally:
            if llm is not None:
                del llm
            gc.collect()


def _validate_repair_for_merge(
    policy: dict[str, Any], policy_sha256: str, source: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], Path]:
    repair_path = Path(policy["repair_output_path"]).resolve()
    repair = read_json(repair_path)
    if repair.get("status") != "completed" or repair.get("valid") is not True:
        raise ValueError("Invalid or incomplete repair cannot be merged")
    if (
        repair.get("policy_sha256") != policy_sha256
        or repair.get("policy_frozen_before_sampling") is not True
        or repair.get("calibration_human_labels_used_by_repair") is not False
        or repair.get("test_labels_read") is not False
        or repair.get("test_results_read_or_modified") is not False
        or repair.get("target") != policy["target"]
        or repair.get("source") != source["hashes"]
        or repair.get("source_collection_signature") != source["signature"]
        or repair.get("parent_raw_sha256") != policy["parent_raw_sha256"]
        or repair.get("code_hashes") != _code_hashes()
    ):
        raise ValueError("Repair output lineage/code/source hashes do not match frozen policy")
    record = repair.get("repair_record")
    if not isinstance(record, dict) or repair.get("repair_record_sha256") != _payload_sha256(record):
        raise ValueError("Repair record hash is missing or invalid")
    target = policy["target"]
    judge = source["config"]["judges"][target["judge_id"]]
    if (
        record.get("vote_id") != target["vote_id"]
        or record.get("pair_id") != target["pair_id"]
        or record.get("judge_id") != target["judge_id"]
        or record.get("sample_index") != target["sample_index"]
        or record.get("order") != target["order"]
        or record.get("attempt") != 4
        or record.get("valid") is not True
        or record.get("model") != judge["model"]
        or record.get("model_revision") != judge["revision"]
        or record.get("gpu_count") != 1
        or record.get("collection_signature") != source["signature"]
        or record.get("sampling_params") != {
            **source["config"]["sampling"], "n": 1, "seed": policy["repair"]["seed"],
        }
        or record.get("chat_template_kwargs", {}) != source["config"].get("chat_template_kwargs", {})
        or repair.get("device_mapping", {}).get("physical_gpu") != 1
        or repair.get("device_mapping", {}).get("CUDA_VISIBLE_DEVICES") != "1"
    ):
        raise ValueError("Repair vote identity/model/sampling/GPU does not match frozen protocol")
    vote = normalize_vote(record)
    generation = float(repair.get("generation_gpu_hours"))
    load = float(repair["model_load"]["gpu_hours"])
    total = float(repair.get("repair_total_gpu_hours"))
    if (
        not math.isfinite(generation + load + total)
        or generation <= 0 or load <= 0
        or not math.isclose(generation, vote["cost"], rel_tol=1e-12, abs_tol=1e-15)
        or not math.isclose(total, generation + load, rel_tol=1e-12, abs_tol=1e-15)
    ):
        raise ValueError("Repair generation/load costs are missing or inconsistent")
    return repair, vote, repair_path


def merge_calibration_repair(policy_path: str | Path) -> dict[str, Any]:
    """Add exactly one valid target vote, preserving every source artifact byte."""
    _, policy, policy_sha256 = _load_policy(policy_path)
    source = _validate_source(policy)
    repair, repair_vote, repair_path = _validate_repair_for_merge(policy, policy_sha256, source)
    target_id = policy["target"]["vote_id"]
    final_votes = sorted(
        [*source["original_votes"], repair_vote],
        key=lambda row: (row["pair_id"], row["judge_id"], row["sample_index"], row["vote_id"]),
    )
    panel = validate_complete_panel(final_votes, source["pair_ids"], {"cheap", "strong"})
    expected = policy["expected_panel"]
    if (
        len(final_votes) != expected["post_repair_valid_vote_count"]
        or panel["votes_per_pair_judge"] != expected["votes_per_pair_per_judge"]
        or not panel["all_groups_balanced"]
        or len({vote["vote_id"] for vote in final_votes}) != len(final_votes)
    ):
        raise ValueError("Merged panel is not the frozen complete balanced panel")

    final_path = Path(policy["final_votes_path"]).resolve()
    manifest_path = Path(policy["final_votes_manifest_path"]).resolve()
    final_bytes = "".join(
        json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in final_votes
    ).encode("utf-8")
    final_sha256 = hashlib.sha256(final_bytes).hexdigest()
    if final_path.exists() and sha256_file(final_path) != final_sha256:
        raise ValueError("Refusing to overwrite a different final_votes.jsonl")
    original_total = float(source["manifest"]["measured_total_gpu_hours"])
    repair_generation = float(repair["generation_gpu_hours"])
    repair_load = float(repair["model_load"]["gpu_hours"])
    combined = original_total + repair_generation + repair_load
    manifest = {
        "schema_version": 1,
        "status": "completed",
        "repair_type": "single_missing_calibration_vote_real_sample_v1",
        "created_at": repair["finished_at"],
        "pair_count": expected["pair_count"],
        "judge_ids": ["cheap", "strong"],
        "votes_per_pair_per_judge": expected["votes_per_pair_per_judge"],
        "pre_repair_valid_vote_count": expected["pre_repair_valid_vote_count"],
        "post_repair_valid_vote_count": expected["post_repair_valid_vote_count"],
        "added_valid_vote_count": 1,
        "duplicate_vote_count": 0,
        "copied_vote_count": 0,
        "synthetic_vote_count": 0,
        "changed_vote_ids": [target_id],
        "valid_panel_ready": True,
        "valid_all_groups_balanced": True,
        "panel_validation": panel,
        "final_votes_path": str(final_path),
        "final_votes_sha256": final_sha256,
        "pre_hashes": source["hashes"],
        "post_hashes": {"final_votes": final_sha256},
        "repair_hashes": {
            "repair_output": sha256_file(repair_path),
            "repair_record": repair["repair_record_sha256"],
            "parent_raw_sha256": repair["parent_raw_sha256"],
            "parent_raw_combined": repair["parent_raw_combined_sha256"],
            "policy": policy_sha256,
        },
        "cost": {
            "cost_unit": "gpu_hour",
            "original_total_gpu_hours": original_total,
            "repair_generation_gpu_hours": repair_generation,
            "repair_model_load_gpu_hours": repair_load,
            "repair_total_gpu_hours": repair_generation + repair_load,
            "combined_total_gpu_hours": combined,
            "scope": "original_all_attempts_and_loads_plus_actual_repair_generation_and_load",
        },
        "lineage": {
            "source_collection_signature": source["signature"],
            "source_collection_manifest_sha256": source["hashes"]["source_collection_manifest"],
            "source_raw_votes_sha256": source["hashes"]["source_raw_votes"],
            "source_valid_votes_sha256": source["hashes"]["source_valid_votes"],
            "repair_run_id": repair["repair_run_id"],
            "repair_id": repair["repair_id"],
            "repair_seed": policy["repair"]["seed"],
            "repair_attempt": 4,
            "prompt_sha256": repair["prompt_sha256"],
            "messages_sha256": repair["messages_sha256"],
            "code_hashes": repair["code_hashes"],
            "device_mapping": repair["device_mapping"],
            "selection_rule": "preserve_original_first_valid_votes_and_add_only_real_valid_repair",
        },
        "original_artifacts_modified": False,
        "policy_frozen_before_sampling": True,
        "calibration_human_labels_used_by_repair": False,
        "test_labels_read": False,
        "test_results_read_or_modified": False,
    }
    if manifest_path.exists():
        if not final_path.exists() or read_json(manifest_path) != manifest:
            raise ValueError("Refusing to overwrite a different or orphaned final_votes_manifest.json")
        return manifest
    if not final_path.exists():
        write_jsonl(final_path, final_votes)
    if sha256_file(final_path) != final_sha256:
        raise RuntimeError("Final vote output hash verification failed")
    if source["hashes"] != {
        "source_collection_config": sha256_file(source["config_path"]),
        "source_collection_config_snapshot": sha256_file(source["snapshot_path"]),
        "source_pairs": sha256_file(source["pairs_path"]),
        "source_collection_manifest": sha256_file(source["manifest_path"]),
        "source_raw_votes": sha256_file(source["raw_path"]),
        "source_valid_votes": sha256_file(source["votes_path"]),
    }:
        raise RuntimeError("Original collection artifacts changed during repair merge")
    write_json(manifest_path, manifest)
    return manifest
