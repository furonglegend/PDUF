"""Reusable synthetic evidence for online cost fitting; no real model calls."""

import hashlib
import json

from budgeted_pref.deployment_cost_model import CONFORMAL_SPLIT_RULE
from budgeted_pref.io_utils import read_json, read_jsonl, sha256_file, stable_id, write_json, write_jsonl
from budgeted_pref.vote_collection import _vote_id
from budgeted_pref.votes import normalize_vote
from test_deployment_cost_model import make_vote, write_pairs


def write_full_information_inputs(votes_path, labels_path):
    """Write exactly 1024 pairs with eight valid votes per cheap/strong judge."""
    rows = []
    labels = []
    for pair_index in range(1024):
        pair_id = f"calibration-{pair_index:04d}"
        label = int(pair_index >= 512)
        labels.append({"pair_id": pair_id, "human_label": label})
        for judge in ("cheap", "strong"):
            for sample_index in range(8):
                choice = "A" if label else "B"
                if judge == "strong" and pair_index % 4 == 0 and sample_index == 7:
                    choice = "B" if choice == "A" else "A"
                rows.append(make_vote(
                    pair_id, judge, sample_index, choice,
                    cost=0.1 + pair_index / 10000.0,
                    input_tokens=10 + pair_index % 32,
                ))
    write_jsonl(votes_path, rows)
    write_jsonl(labels_path, labels)


def refresh_online_cost_manifest(fixture):
    """Refresh synthetic evidence after a deliberate raw/valid fixture mutation."""
    raw_rows = list(read_jsonl(fixture["raw_votes_path"]))
    valid_rows = list(read_jsonl(fixture["valid_votes_path"]))
    manifest = read_json(fixture["manifest_path"])
    manifest.update({
        "status": "completed",
        "valid_panel_ready": True,
        "raw_attempt_count": len(raw_rows),
        "raw_vote_count": len(raw_rows),
        "valid_attempt_count": sum(row["valid"] for row in raw_rows),
        "valid_vote_count": len(valid_rows),
        "invalid_attempt_count": sum(not row["valid"] for row in raw_rows),
        "invalid_vote_count": sum(not row["valid"] for row in raw_rows),
        "outputs": {
            "raw_votes": {
                "path": str(fixture["raw_votes_path"]),
                "sha256": sha256_file(fixture["raw_votes_path"]),
            },
            "valid_votes": {
                "path": str(fixture["valid_votes_path"]),
                "sha256": sha256_file(fixture["valid_votes_path"]),
            },
        },
    })
    write_json(fixture["manifest_path"], manifest)


def make_online_cost_fixture(root):
    """Build 40 single-request pairs, including one invalid then valid retry."""
    pairs_path = root / "online_pairs.jsonl"
    pair_ids = tuple(f"online-p{index:02d}" for index in range(40))
    write_pairs(pairs_path, pair_ids)
    fit_pair_ids = sorted(pair_ids, key=lambda pair_id: hashlib.sha256(
        f"{CONFORMAL_SPLIT_RULE}\0{pair_id}".encode("utf-8"),
    ).hexdigest())[:20]
    retry_pair_id = fit_pair_ids[0]
    output_dir = root / "artifacts/vote_collection/helpsteer3_online_cost_calibration128"
    raw_votes_path = output_dir / "raw_votes.jsonl"
    valid_votes_path = output_dir / "votes.jsonl"
    manifest_path = output_dir / "collection_manifest.json"
    snapshot_path = output_dir / "collection_config.json"
    config_path = root / "code/configs/collect_votes.helpsteer3.online_cost_calibration128.server.json"
    config = {
        "task": "helpfulness",
        "pairs_path": str(pairs_path.resolve()),
        "pair_limit": 40,
        "output_dir": str(output_dir.resolve()),
        "votes_per_pair_per_judge": 2,
        "judges": {
            "cheap": {
                "model": "Qwen/Qwen3-8B", "revision": "a" * 40,
                "tensor_parallel_size": 1,
            },
            "strong": {
                "model": "Qwen/Qwen3-32B", "revision": "b" * 40,
                "tensor_parallel_size": 2,
            },
        },
        "sampling": {
            "min_tokens": 10, "max_tokens": 64, "temperature": 0.6,
            "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5,
        },
        "chat_template_kwargs": {"enable_thinking": True},
        "seed": 13,
        "batch_size": 1,
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.85,
        "max_attempts": 4,
    }
    write_json(config_path, config)
    write_json(snapshot_path, config)
    signature = stable_id("vote_collection", {
        "config": config, "pairs_sha256": sha256_file(pairs_path),
    }, length=64)
    raw_rows = []
    for pair_index, pair_id in enumerate(pair_ids):
        for judge_index, judge in enumerate(sorted(config["judges"])):
            engine = config["judges"][judge]
            gpu_count = engine["tensor_parallel_size"]
            for sample_index in range(2):
                order = "AB" if sample_index % 2 == 0 else "BA"
                vote_id = _vote_id(pair_id, judge, sample_index)
                retry = pair_id == retry_pair_id and judge == "cheap" and sample_index == 0
                for attempt in range(2 if retry else 1):
                    valid = not retry or attempt == 1
                    canonical = "A" if (pair_index + sample_index) % 2 == 0 else "B"
                    displayed = canonical if order == "AB" else ("B" if canonical == "A" else "A")
                    input_tokens = 10 + pair_index * 10 + sample_index * 5 + judge_index * 20
                    cost = 0.2 + judge_index * 0.3 + input_tokens * 0.001
                    if not valid:
                        cost += 2.0 + input_tokens * 0.01
                    elapsed = cost * 3600.0 / gpu_count
                    raw_rows.append({
                        "vote_id": vote_id,
                        "attempt": attempt,
                        "pair_id": pair_id,
                        "judge_id": judge,
                        "sample_index": sample_index,
                        "order": order,
                        "displayed_choice": displayed if valid else None,
                        "canonical_choice": canonical if valid else None,
                        "raw_response": json.dumps({"answer": displayed}) if valid else "not-json",
                        "valid": valid,
                        "parse_status": "valid" if valid else "invalid",
                        "parse_error": None if valid else "synthetic invalid response",
                        "input_tokens": input_tokens,
                        "output_tokens": 2,
                        "latency_seconds": elapsed,
                        "latency_scope": "sample_batch",
                        "cost": cost,
                        "cost_unit": "gpu_hour",
                        "cost_allocation": "measured_batch_gpu_hours_divided_by_batch_outputs",
                        "batch_id": f"fixture:{judge}:{sample_index}:{attempt}",
                        "batch_elapsed_seconds": elapsed,
                        "gpu_count": gpu_count,
                        "model": engine["model"],
                        "model_revision": engine["revision"],
                        "sampling_params": {
                            **config["sampling"], "n": 1,
                            "seed": (
                                config["seed"] + judge_index * 1_000_000
                                + sample_index + attempt * 1_000_000_000
                            ),
                        },
                        "chat_template_kwargs": config["chat_template_kwargs"],
                        "run_id": "synthetic-online-cost-collection",
                        "collection_signature": signature,
                    })
    write_jsonl(raw_votes_path, raw_rows)
    write_jsonl(valid_votes_path, [normalize_vote(row) for row in raw_rows if row["valid"]])
    manifest = {
        "schema_version": 1,
        "status": "completed",
        "valid_panel_ready": True,
        "collection_signature": signature,
        "task": config["task"],
        "pairs_path": str(pairs_path.resolve()),
        "pairs_sha256": sha256_file(pairs_path),
        "pair_count": 40,
        "planned_vote_count": 160,
        "planned_distinct_vote_count": 160,
        "max_attempts": 4,
        "votes_per_pair_per_judge": 2,
        "judges": config["judges"],
        "sampling": config["sampling"],
        "chat_template_kwargs": config["chat_template_kwargs"],
        "cost_unit": "gpu_hour",
    }
    write_json(manifest_path, manifest)
    information_votes_path = root / "artifacts/vote_collection/helpsteer3_calibration1024/votes.jsonl"
    information_labels_path = (
        root / "artifacts/prepared/g1/helpsteer3_calibration1024/historical_human_labels.jsonl"
    )
    write_full_information_inputs(information_votes_path, information_labels_path)
    fixture = {
        "root": root,
        "pairs_path": pairs_path,
        "config_path": config_path,
        "snapshot_path": snapshot_path,
        "manifest_path": manifest_path,
        "output_dir": output_dir,
        "raw_votes_path": raw_votes_path,
        "valid_votes_path": valid_votes_path,
        "information_votes_path": information_votes_path,
        "information_labels_path": information_labels_path,
        "output_path": root / "online_cost_model.json",
        "collection_signature": signature,
    }
    refresh_online_cost_manifest(fixture)
    return fixture


def fit_fixture(fixture, output_path=None):
    from budgeted_pref.deployment_cost_model import fit_online_single_request_deployment_cost_model

    return fit_online_single_request_deployment_cost_model(
        raw_votes_path=fixture["raw_votes_path"],
        collection_config_path=fixture["config_path"],
        calibration_votes_path=fixture["information_votes_path"],
        labels_path=fixture["information_labels_path"],
        output_path=output_path or fixture["output_path"],
    )
