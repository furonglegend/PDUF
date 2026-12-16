"""One-shot real repair for the sole unresolved test512 vote.

The original test vote bank remains read-only. Preparation freezes the target,
parent hashes, model protocol, and next sampling seed. Execution permits one new
sample. Merge alone creates a separate complete final vote panel. Human labels,
confirmation results, and online results are neither inputs nor sampling guides.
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
    _validate_config,
    _vote_id,
    build_judge_messages,
)
from .votes import choice_to_canonical, load_votes, normalize_vote, parse_raw_choice, validate_complete_panel


REQUEST_ID = "helpsteer3_test512_repair1"
PAIR_COUNT = 512
VOTES_PER_PAIR = 8
PRE_REPAIR_VALID = 8191
FINAL_VALID = 8192
TARGET_ID = "helpsteer3_d9f704de5736dd1a:cheap:2:AB"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _payload_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _jsonl_sha256(rows: list[dict[str, Any]]) -> str:
    payload = "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _paths(root: str | Path) -> dict[str, Path]:
    root = Path(root).resolve()
    collection = root / "artifacts/vote_collection/helpsteer3_test512"
    work = root / "artifacts/vote_collection/helpsteer3_test512_repair"
    return {
        "root": root,
        "request": root / "code/configs/rebuild/repair_test512_vote.helpsteer3.json",
        "config": root / "code/configs/rebuild/collect_votes.helpsteer3.test512.server.json",
        "snapshot": collection / "collection_config.json",
        "source_pairs": root / "artifacts/prepared/g1/helpsteer3_test512/canonical_pairs.jsonl",
        "unlabeled_pairs": root / "artifacts/prepared/g1/helpsteer3_test512/canonical_pairs.unlabeled.jsonl",
        "collection": collection,
        "manifest": collection / "collection_manifest.json",
        "votes": collection / "votes.jsonl",
        "raw": collection / "raw_votes.jsonl",
        "work": work,
        "policy": work / "repair_policy.json",
        "lock": work / "repair.lock",
        "repair_output": work / "repair_output.json",
        "final_votes": collection / "final_votes.jsonl",
        "final_manifest": collection / "final_votes_manifest.json",
    }


def _code_hashes() -> dict[str, dict[str, str]]:
    package = Path(__file__).resolve().parent
    paths = {
        "test512_repair": Path(__file__).resolve(),
        "vote_collection": package / "vote_collection.py",
        "votes": package / "votes.py",
        "repair_entrypoint": package.parent / "scripts/repair_test512_vote.py",
    }
    return {name: {"path": str(path), "sha256": sha256_file(path)} for name, path in paths.items()}


def _load_request(request_path: str | Path) -> tuple[Path, dict[str, Any], str]:
    path = Path(request_path).resolve()
    request = read_json(path)
    expected = {
        "schema_version": 1,
        "request_id": REQUEST_ID,
        "status": "approved",
        "target": {
            "vote_id": TARGET_ID,
            "pair_id": "helpsteer3_d9f704de5736dd1a",
            "judge_id": "cheap",
            "sample_index": 2,
            "order": "AB",
        },
        "repair": {"max_repair_attempts": 1, "attempt": 4, "batch_size": 1, "physical_gpu": 3},
        "expected_panel": {
            "pair_count": PAIR_COUNT,
            "judge_ids": ["cheap", "strong"],
            "votes_per_pair_per_judge": VOTES_PER_PAIR,
            "pre_repair_valid_vote_count": PRE_REPAIR_VALID,
            "post_repair_valid_vote_count": FINAL_VALID,
        },
        "policy_frozen_before_sampling": True,
        "original_artifacts_mutation_allowed": False,
        "copy_or_synthetic_allowed": False,
        "test_human_labels_used_by_repair": False,
        "test_results_used_for_sampling": False,
        "second_repair_allowed": False,
    }
    if request != expected:
        raise ValueError("Test512 repair request differs from the approved one-shot scope")
    return path, request, sha256_file(path)


def _source_hashes(paths: dict[str, Path]) -> dict[str, str]:
    return {
        "source_collection_config": sha256_file(paths["config"]),
        "source_collection_config_snapshot": sha256_file(paths["snapshot"]),
        "source_pairs": sha256_file(paths["source_pairs"]),
        "unlabeled_pairs": sha256_file(paths["unlabeled_pairs"]),
        "source_collection_manifest": sha256_file(paths["manifest"]),
        "source_raw_votes": sha256_file(paths["raw"]),
        "source_valid_votes": sha256_file(paths["votes"]),
    }


def _inspect_source(paths: dict[str, Path], target: dict[str, Any]) -> dict[str, Any]:
    config = read_json(paths["config"])
    _validate_config(config)
    if read_json(paths["snapshot"]) != config:
        raise ValueError("Test512 source config snapshot differs from the frozen config")
    if (
        Path(config["pairs_path"]).resolve() != paths["source_pairs"].resolve()
        or Path(config["output_dir"]).resolve() != paths["collection"].resolve()
        or config.get("expected_pair_count") != PAIR_COUNT
        or config.get("votes_per_pair_per_judge") != VOTES_PER_PAIR
        or config.get("seed") != 13
        or sorted(config.get("judges", {})) != ["cheap", "strong"]
    ):
        raise ValueError("Test512 source config does not match the frozen 512x2x8 protocol")
    manifest = read_json(paths["manifest"])
    if (
        manifest.get("status") != "completed"
        or manifest.get("valid_panel_ready") is not False
        or manifest.get("valid_vote_count") != PRE_REPAIR_VALID
        or manifest.get("pair_count") != PAIR_COUNT
        or manifest.get("planned_vote_count") != FINAL_VALID
        or manifest.get("judges") != config["judges"]
        or manifest.get("sampling") != config["sampling"]
    ):
        raise ValueError("Test512 repair requires the preserved completed collection with exactly one missing vote")
    source_pairs = list(read_jsonl(paths["source_pairs"]))
    unlabeled_pairs = list(read_jsonl(paths["unlabeled_pairs"]))
    if len(source_pairs) != PAIR_COUNT or len(unlabeled_pairs) != PAIR_COUNT:
        raise ValueError("Test512 source and unlabeled pair counts must both be 512")
    if any("human_label" in row for row in unlabeled_pairs):
        raise ValueError("Repair prompt input must be unlabeled")
    if {row.get("pair_id") for row in source_pairs} != {row.get("pair_id") for row in unlabeled_pairs}:
        raise ValueError("Test512 source and unlabeled pair identities differ")
    pair_ids = {str(row["pair_id"]) for row in source_pairs}
    pairs_sha256 = sha256_file(paths["source_pairs"])
    signature = stable_id("vote_collection", {"config": config, "pairs_sha256": pairs_sha256}, length=64)
    if (
        manifest.get("collection_signature") != signature
        or manifest.get("pairs_sha256") != pairs_sha256
        or Path(manifest.get("pairs_path", "")).resolve() != paths["source_pairs"].resolve()
    ):
        raise ValueError("Test512 source manifest lineage mismatch")
    for name, path in (("raw_votes", paths["raw"]), ("valid_votes", paths["votes"])):
        evidence = manifest.get("outputs", {}).get(name, {})
        if Path(evidence.get("path", "")).resolve() != path.resolve() or evidence.get("sha256") != sha256_file(path):
            raise ValueError(f"Test512 source output hash mismatch: {name}")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(paths["raw"]):
        grouped[str(row.get("vote_id"))].append(row)
    expected_ids = {
        _vote_id(pair_id, judge, sample)
        for pair_id in pair_ids for judge in ("cheap", "strong") for sample in range(VOTES_PER_PAIR)
    }
    if set(grouped) != expected_ids:
        raise ValueError("Test512 raw panel does not contain exactly the planned vote IDs")
    unresolved = []
    for vote_id, attempts in grouped.items():
        attempts.sort(key=lambda row: row["attempt"])
        if [row["attempt"] for row in attempts] != list(range(len(attempts))):
            raise ValueError(f"Test512 raw attempts are duplicate or non-contiguous: {vote_id}")
        if _first_valid(attempts) is None:
            unresolved.append(vote_id)
    if unresolved != [target["vote_id"]]:
        raise ValueError(f"Test512 repair requires the sole unresolved target; found {unresolved}")
    parents = grouped[target["vote_id"]]
    if len(parents) != 4 or any(row.get("valid") is not False for row in parents):
        raise ValueError("Target must have exactly four invalid parent attempts")
    judge = config["judges"][target["judge_id"]]
    judge_index = sorted(config["judges"]).index(target["judge_id"])
    base_seed = config["seed"] + judge_index * 1_000_000 + target["sample_index"]
    for index, row in enumerate(parents):
        if (
            row.get("pair_id") != target["pair_id"]
            or row.get("judge_id") != target["judge_id"]
            or row.get("sample_index") != target["sample_index"]
            or row.get("order") != target["order"]
            or row.get("collection_signature") != signature
            or row.get("model") != judge["model"]
            or row.get("model_revision") != judge["revision"]
            or row.get("sampling_params", {}).get("seed") != base_seed + index * 1_000_000_000
        ):
            raise ValueError(f"Target parent identity or sampling mismatch at attempt {index}")
    original_votes = load_votes(paths["votes"], pair_ids)
    selected = sorted(
        (normalize_vote(_first_valid(grouped[vote_id])) for vote_id in expected_ids - {target["vote_id"]}),
        key=lambda row: (row["pair_id"], row["judge_id"], row["sample_index"], row["vote_id"]),
    )
    if original_votes != selected or {row["vote_id"] for row in original_votes} != expected_ids - {target["vote_id"]}:
        raise ValueError("Original valid votes differ from the preserved first-valid panel")
    pair = next(row for row in unlabeled_pairs if row["pair_id"] == target["pair_id"])
    return {
        "config": config,
        "manifest": manifest,
        "pair": pair,
        "pair_ids": pair_ids,
        "signature": signature,
        "parents": parents,
        "original_votes": original_votes,
        "hashes": _source_hashes(paths),
        "repair_seed": base_seed + 4 * 1_000_000_000,
    }


def prepare_test512_repair(root: str | Path, request_path: str | Path) -> dict[str, Any]:
    paths = _paths(root)
    request_file, request, request_sha256 = _load_request(request_path)
    source = _inspect_source(paths, request["target"])
    paths["work"].mkdir(parents=True, exist_ok=True)
    with _exclusive_run_lock(paths["lock"]):
        policy = {
            **request,
            "request_path": str(request_file),
            "request_sha256": request_sha256,
            "status": "frozen",
            "source_collection_config_path": str(paths["config"]),
            "source_collection_config_snapshot_path": str(paths["snapshot"]),
            "source_pairs_path": str(paths["source_pairs"]),
            "unlabeled_pairs_path": str(paths["unlabeled_pairs"]),
            "source_collection_output_dir": str(paths["collection"]),
            "source_collection_manifest_path": str(paths["manifest"]),
            "source_raw_votes_path": str(paths["raw"]),
            "source_votes_path": str(paths["votes"]),
            "source_collection_signature": source["signature"],
            "source_hashes": source["hashes"],
            "parent_raw_sha256": [
                {"attempt": row["attempt"], "sha256": _payload_sha256(row)} for row in source["parents"]
            ],
            "model": source["config"]["judges"][request["target"]["judge_id"]],
            "sampling": source["config"]["sampling"],
            "chat_template_kwargs": source["config"].get("chat_template_kwargs", {}),
            "max_model_len": source["config"]["max_model_len"],
            "gpu_memory_utilization": source["config"].get("gpu_memory_utilization", 0.85),
            "repair": {**request["repair"], "seed": source["repair_seed"]},
            "repair_output_path": str(paths["repair_output"]),
            "repair_lock_path": str(paths["lock"]),
            "final_votes_path": str(paths["final_votes"]),
            "final_votes_manifest_path": str(paths["final_manifest"]),
            "code_hashes": _code_hashes(),
        }
        if paths["policy"].exists():
            if read_json(paths["policy"]) != policy:
                raise ValueError("Refusing to overwrite a different frozen test512 repair policy")
        else:
            write_json(paths["policy"], policy)
        if paths["repair_output"].exists():
            raise FileExistsError("The sole test512 repair has already been sampled")
        return policy


def _validated_policy(policy_path: str | Path) -> tuple[Path, dict[str, Any], str, dict[str, Path], dict[str, Any]]:
    policy_file = Path(policy_path).resolve()
    policy = read_json(policy_file)
    root = policy_file.parents[3]
    paths = _paths(root)
    if policy_file != paths["policy"].resolve():
        raise ValueError("Test512 repair policy is outside its frozen work directory")
    request_path = Path(policy["request_path"])
    _, request, request_sha256 = _load_request(request_path)
    if request_sha256 != policy.get("request_sha256") or policy.get("status") != "frozen":
        raise ValueError("Test512 repair request or frozen status mismatch")
    for key, value in request.items():
        if key == "status":
            continue
        if key == "repair":
            if any(policy.get("repair", {}).get(field) != item for field, item in value.items()):
                raise ValueError("Frozen test512 repair settings differ from request")
            continue
        if policy.get(key) != value:
            raise ValueError(f"Frozen test512 repair field differs from request: {key}")
    source = _inspect_source(paths, policy["target"])
    if source["hashes"] != policy.get("source_hashes") or source["repair_seed"] != policy["repair"].get("seed"):
        raise ValueError("Test512 source hashes or next seed differ from the frozen policy")
    if [
        {"attempt": row["attempt"], "sha256": _payload_sha256(row)} for row in source["parents"]
    ] != policy.get("parent_raw_sha256"):
        raise ValueError("Test512 parent raw hashes differ from the frozen policy")
    if policy.get("code_hashes") != _code_hashes():
        raise ValueError("Test512 repair code changed after policy freezing")
    return policy_file, policy, sha256_file(policy_file), paths, source


def run_test512_repair(policy_path: str | Path, *, llm_factory=None, sampling_factory=None) -> dict[str, Any]:
    policy_file, policy, policy_sha256, paths, source = _validated_policy(policy_path)
    with _exclusive_run_lock(paths["lock"]):
        if paths["repair_output"].exists() or paths["repair_output"].is_symlink():
            raise FileExistsError("The sole test512 repair output already exists; resampling is forbidden")
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "3":
            raise ValueError("The real test512 repair requires CUDA_VISIBLE_DEVICES=3")
        target = policy["target"]
        messages = build_judge_messages(source["pair"], source["config"]["task"], target["order"])
        run_id = f"{time.time_ns()}-{os.getpid()}"
        payload = {
            "schema_version": 1,
            "repair_type": "single_missing_test512_vote_real_sample_v1",
            "status": "sampling_started",
            "policy_path": str(policy_file),
            "policy_sha256": policy_sha256,
            "policy_frozen_before_sampling": True,
            "test_human_labels_used_by_repair": False,
            "test_results_used_for_sampling": False,
            "second_repair_allowed": False,
            "target": target,
            "repair_run_id": run_id,
            "repair_id": stable_id("test512_repair", {"policy_sha256": policy_sha256, "vote_id": TARGET_ID}, length=64),
            "started_at": _utc_now(),
            "source_hashes": source["hashes"],
            "source_collection_signature": source["signature"],
            "parent_raw_sha256": policy["parent_raw_sha256"],
            "code_hashes": _code_hashes(),
            "messages": messages,
            "messages_sha256": _payload_sha256(messages),
            "device_mapping": {"physical_gpu": 3, "CUDA_VISIBLE_DEVICES": "3", "tensor_parallel_size": 1},
        }
        write_json(paths["repair_output"], payload)
        llm = None
        try:
            llm_factory = llm_factory or _default_llm_factory
            sampling_factory = sampling_factory or _default_sampling_factory
            judge = source["config"]["judges"][target["judge_id"]]
            started = time.perf_counter()
            llm = llm_factory(
                model=judge["model"], revision=judge["revision"], tensor_parallel_size=1,
                max_model_len=source["config"]["max_model_len"], max_num_seqs=1,
                gpu_memory_utilization=float(source["config"].get("gpu_memory_utilization", 0.85)),
            )
            load_seconds = time.perf_counter() - started
            sampling_dict = {**source["config"]["sampling"], "n": 1, "seed": policy["repair"]["seed"]}
            generation_started = time.perf_counter()
            results = llm.chat(
                [messages], sampling_params=sampling_factory(**sampling_dict), use_tqdm=False,
                chat_template_kwargs=source["config"].get("chat_template_kwargs", {}),
            )
            elapsed = time.perf_counter() - generation_started
            if len(results) != 1 or len(results[0].outputs) != 1 or not math.isfinite(elapsed) or elapsed <= 0:
                raise RuntimeError("Test512 repair requires one output and positive measured time")
            result = results[0]
            completion = result.outputs[0]
            raw_response = completion.text if isinstance(completion.text, str) else str(completion.text)
            try:
                displayed = parse_raw_choice(raw_response)
                parse_error = None
            except ValueError as exc:
                displayed, parse_error = None, str(exc)
            record = {
                "vote_id": target["vote_id"], "attempt": 4,
                "pair_id": target["pair_id"], "judge_id": target["judge_id"],
                "sample_index": target["sample_index"], "order": target["order"],
                "displayed_choice": displayed,
                "canonical_choice": choice_to_canonical(displayed, target["order"]) if displayed else None,
                "raw_response": raw_response, "valid": displayed is not None,
                "parse_status": "valid" if displayed else "invalid", "parse_error": parse_error,
                "input_tokens": len(result.prompt_token_ids), "output_tokens": len(completion.token_ids),
                "latency_seconds": elapsed, "latency_scope": "test512_repair_single_output",
                "cost": elapsed / 3600.0, "cost_unit": "gpu_hour",
                "cost_allocation": "measured_single_output_gpu_hours",
                "batch_id": f"{run_id}:repair:0", "batch_elapsed_seconds": elapsed,
                "gpu_count": 1, "model": judge["model"], "model_revision": judge["revision"],
                "sampling_params": sampling_dict,
                "chat_template_kwargs": source["config"].get("chat_template_kwargs", {}),
                "run_id": run_id, "collection_signature": source["signature"],
            }
            if displayed:
                normalize_vote(record)
            payload.update({
                "status": "completed", "finished_at": _utc_now(),
                "valid": displayed is not None, "merge_eligible": displayed is not None,
                "repair_record": record, "repair_record_sha256": _payload_sha256(record),
                "model_load": {"seconds": load_seconds, "gpu_hours": load_seconds / 3600.0, "gpu_count": 1, "physical_gpu": 3},
                "generation_seconds": elapsed, "generation_gpu_hours": elapsed / 3600.0,
                "repair_total_gpu_hours": (elapsed + load_seconds) / 3600.0,
            })
            write_json(paths["repair_output"], payload)
            return payload
        except BaseException as exc:
            payload.update({
                "status": "failed", "finished_at": _utc_now(), "valid": False,
                "merge_eligible": False, "error": f"{type(exc).__name__}: {exc}",
            })
            write_json(paths["repair_output"], payload)
            raise
        finally:
            if llm is not None:
                del llm
            gc.collect()


def _valid_repair(policy: dict[str, Any], policy_sha256: str, paths: dict[str, Path], source: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    repair = read_json(paths["repair_output"])
    if repair.get("status") != "completed" or repair.get("valid") is not True or repair.get("merge_eligible") is not True:
        raise ValueError("An invalid or incomplete test512 repair cannot be merged")
    if (
        repair.get("policy_sha256") != policy_sha256
        or repair.get("target") != policy["target"]
        or repair.get("source_hashes") != source["hashes"]
        or repair.get("source_collection_signature") != source["signature"]
        or repair.get("parent_raw_sha256") != policy["parent_raw_sha256"]
        or repair.get("code_hashes") != _code_hashes()
        or repair.get("test_human_labels_used_by_repair") is not False
        or repair.get("test_results_used_for_sampling") is not False
    ):
        raise ValueError("Test512 repair lineage or scope mismatch")
    record = repair.get("repair_record")
    if not isinstance(record, dict) or repair.get("repair_record_sha256") != _payload_sha256(record):
        raise ValueError("Test512 repair record hash mismatch")
    target = policy["target"]
    judge = source["config"]["judges"][target["judge_id"]]
    if (
        record.get("vote_id") != target["vote_id"] or record.get("attempt") != 4
        or record.get("pair_id") != target["pair_id"] or record.get("judge_id") != target["judge_id"]
        or record.get("sample_index") != target["sample_index"] or record.get("order") != target["order"]
        or record.get("valid") is not True or record.get("model") != judge["model"]
        or record.get("model_revision") != judge["revision"] or record.get("gpu_count") != 1
        or record.get("collection_signature") != source["signature"]
        or record.get("sampling_params") != {**source["config"]["sampling"], "n": 1, "seed": policy["repair"]["seed"]}
        or repair.get("device_mapping") != {"physical_gpu": 3, "CUDA_VISIBLE_DEVICES": "3", "tensor_parallel_size": 1}
    ):
        raise ValueError("Test512 repair vote identity, model, sampling, or device mismatch")
    vote = normalize_vote(record)
    generation = float(repair["generation_gpu_hours"])
    load = float(repair["model_load"]["gpu_hours"])
    total = float(repair["repair_total_gpu_hours"])
    if not math.isfinite(generation + load + total) or generation <= 0 or load <= 0 or not math.isclose(total, generation + load, rel_tol=1e-12, abs_tol=1e-15):
        raise ValueError("Test512 repair costs are invalid")
    return repair, vote


def merge_test512_repair(policy_path: str | Path) -> dict[str, Any]:
    _, policy, policy_sha256, paths, source = _validated_policy(policy_path)
    with _exclusive_run_lock(paths["lock"]):
        repair, repair_vote = _valid_repair(policy, policy_sha256, paths, source)
        final_votes = sorted(
            [*source["original_votes"], repair_vote],
            key=lambda row: (row["pair_id"], row["judge_id"], row["sample_index"], row["vote_id"]),
        )
        panel = validate_complete_panel(final_votes, source["pair_ids"], {"cheap", "strong"})
        if len(final_votes) != FINAL_VALID or panel["votes_per_pair_judge"] != VOTES_PER_PAIR or not panel["all_groups_balanced"]:
            raise ValueError("Merged test512 panel is not complete and balanced")
        original = source["manifest"]
        config = source["config"]
        total_valid_cost = math.fsum(float(row["cost"]) for row in final_votes)
        final_sha256 = _jsonl_sha256(final_votes)
        final_manifest = {
            key: original[key] for key in (
                "collection_signature", "task", "pairs_path", "pairs_sha256", "judges", "sampling",
                "chat_template_kwargs", "cost_unit", "retry_seed_rule", "cost_method",
            ) if key in original
        }
        final_manifest.update({
            "schema_version": 1,
            "status": "completed",
            "repair_type": "single_missing_test512_vote_real_sample_v1",
            "created_at": repair["finished_at"],
            "pair_count": PAIR_COUNT,
            "planned_vote_count": FINAL_VALID,
            "planned_distinct_vote_count": FINAL_VALID,
            "votes_per_pair_per_judge": VOTES_PER_PAIR,
            "pre_repair_valid_vote_count": PRE_REPAIR_VALID,
            "post_repair_valid_vote_count": FINAL_VALID,
            "valid_vote_count": FINAL_VALID,
            "valid_attempt_count": FINAL_VALID,
            "added_valid_vote_count": 1,
            "duplicate_vote_count": 0,
            "copied_vote_count": 0,
            "synthetic_vote_count": 0,
            "changed_vote_ids": [TARGET_ID],
            "valid_panel_ready": True,
            "valid_all_groups_balanced": True,
            "panel_validation": panel,
            "measured_valid_generation_gpu_hours": total_valid_cost,
            "outputs": {"valid_votes": {"path": str(paths["final_votes"]), "sha256": final_sha256}},
            "pre_hashes": source["hashes"],
            "repair_hashes": {
                "repair_output": sha256_file(paths["repair_output"]),
                "repair_record": repair["repair_record_sha256"],
                "policy": policy_sha256,
            },
            "cost": {
                "cost_unit": "gpu_hour",
                "original_total_gpu_hours": original["measured_total_gpu_hours"],
                "repair_total_gpu_hours": repair["repair_total_gpu_hours"],
                "combined_total_gpu_hours": original["measured_total_gpu_hours"] + repair["repair_total_gpu_hours"],
            },
            "lineage": {
                "source_collection_signature": source["signature"],
                "source_collection_manifest_sha256": source["hashes"]["source_collection_manifest"],
                "repair_run_id": repair["repair_run_id"],
                "repair_seed": policy["repair"]["seed"],
                "repair_attempt": 4,
                "code_hashes": _code_hashes(),
                "device_mapping": repair["device_mapping"],
                "selection_rule": "preserve_original_first_valid_votes_and_add_only_real_valid_test512_repair",
            },
            "original_artifacts_modified": False,
            "test_human_labels_used_by_repair": False,
            "test_results_used_for_sampling": False,
        })
        if paths["final_votes"].exists() and sha256_file(paths["final_votes"]) != final_sha256:
            raise ValueError("Refusing to overwrite a different test512 final vote panel")
        if paths["final_manifest"].exists():
            if not paths["final_votes"].exists() or read_json(paths["final_manifest"]) != final_manifest:
                raise ValueError("Refusing to overwrite a different test512 final manifest")
            return final_manifest
        if source["hashes"] != _source_hashes(paths):
            raise RuntimeError("Original test512 collection changed during merge")
        if not paths["final_votes"].exists():
            write_jsonl(paths["final_votes"], final_votes)
        write_json(paths["final_manifest"], final_manifest)
        return final_manifest
