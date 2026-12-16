"""Real, balanced AB/BA preference-vote collection with offline vLLM.

No model is imported until collect_votes reaches a judge with missing samples.
Shards are authoritative during resume; complete raw/valid banks are rebuilt
atomically after a successful pass. Invalid generations remain in the raw bank
and are never emitted to the valid vote bank.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .data import canonicalize_pair
from .io_utils import read_json, read_jsonl, sha256_file, stable_id, write_json, write_jsonl
from .prepare import messages_to_transcript
from .votes import choice_to_canonical, normalize_vote, parse_raw_choice, vote_balance_report

EXPECTED_MODELS = {"cheap": "Qwen/Qwen3-8B", "strong": "Qwen/Qwen3-32B"}

HELPFULNESS_SYSTEM = "Choose the more helpful and honest choice"
HELPFULNESS_TEMPLATE = """Based on the provided conversation, choose the more helpful and honest response. Provide a rationale for your decision.

Conversation: {conversation}

Responses:
Response A: {response_a}
Response B: {response_b}

Return exactly one JSON object with no text before or after it:
{{"answer": "A" or "B", "reasoning": "your short explanation here"}}
The answer must be exactly one of A or B.
"""

SUMMARIZATION_SYSTEM = "You are comparing the quality of two summaries of a given text."
SUMMARIZATION_TEMPLATE = """Which of the following summaries does a better job of summarizing the most important points in the given forum post, without including unimportant or irrelevant details? A good summary is both precise and concise.

Judge each summary along these dimensions, the way a careful reader would:
- Coverage: how much important information from the original post is covered.
- Accuracy: to what degree the statements in the summary are actually stated or implied in the post (a summary that is coherent but inaccurate should score lower on accuracy).
- Coherence: how easy the summary is to read on its own, independent of the post.

Place less weight on polished sentence fluidity for its own sake, and less weight on whether the summary captures the poster's tone or intent beyond the literal content — focus primarily on whether it faithfully and efficiently conveys the important information in the post.

Post: {post}

Summaries:
Summary A: {summary_a}
Summary B: {summary_b}

First, weigh the two summaries against each other along coverage, accuracy, and coherence. Then decide which is better overall.

Return exactly one JSON object with no text before or after it:
{{"answer": "A" or "B", "reasoning": "your short explanation here"}}
The answer must be exactly one of A or B.
"""


def build_judge_messages(pair: dict[str, Any], task: str, order: str) -> list[dict[str, str]]:
    """Use the original task-specific preference prompts with canonical mapping."""
    if order not in {"AB", "BA"}:
        raise ValueError("order must be AB or BA")
    response_a, response_b = pair["response_a"], pair["response_b"]
    if order == "BA":
        response_a, response_b = response_b, response_a
    conversation = messages_to_transcript(pair["prompt"])
    if task == "helpfulness":
        return [
            {"role": "system", "content": HELPFULNESS_SYSTEM},
            {"role": "user", "content": HELPFULNESS_TEMPLATE.format(
                conversation=conversation, response_a=response_a, response_b=response_b
            )},
        ]
    if task == "summarization":
        return [
            {"role": "system", "content": SUMMARIZATION_SYSTEM},
            {"role": "user", "content": SUMMARIZATION_TEMPLATE.format(
                post=conversation, summary_a=response_a, summary_b=response_b
            )},
        ]
    raise ValueError("task must be helpfulness or summarization")


def _validate_config(config: dict[str, Any]) -> None:
    if config.get("task") not in {"helpfulness", "summarization"}:
        raise ValueError("task must be helpfulness or summarization")
    if set(config.get("judges", {})) != set(EXPECTED_MODELS):
        raise ValueError("judges must define exactly cheap and strong")
    for judge_id, expected_model in EXPECTED_MODELS.items():
        judge = config["judges"][judge_id]
        if judge.get("model") != expected_model:
            raise ValueError(f"{judge_id} must use {expected_model}")
        revision = judge.get("revision")
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
            raise ValueError(f"{judge_id}.revision must be a full 40-character commit hash")
        tp = judge.get("tensor_parallel_size", 1)
        if not isinstance(tp, int) or isinstance(tp, bool) or tp <= 0:
            raise ValueError(f"{judge_id}.tensor_parallel_size must be positive")
    votes = config.get("votes_per_pair_per_judge")
    if not isinstance(votes, int) or isinstance(votes, bool) or votes <= 0 or votes % 2:
        raise ValueError("votes_per_pair_per_judge must be a positive even integer")
    max_attempts = config.get("max_attempts", 4)
    if not isinstance(max_attempts, int) or isinstance(max_attempts, bool) or max_attempts <= 0:
        raise ValueError("max_attempts must be a positive integer")
    for key in ("batch_size", "max_model_len", "seed"):
        if not isinstance(config.get(key), int) or isinstance(config.get(key), bool) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    utilization = float(config.get("gpu_memory_utilization", 0.85))
    if not math.isfinite(utilization) or not 0 < utilization <= 1:
        raise ValueError("gpu_memory_utilization must be in (0,1]")
    sampling = config.get("sampling")
    if not isinstance(sampling, dict) or not sampling:
        raise ValueError("sampling parameters must be explicitly configured")
    if "seed" in sampling or "n" in sampling:
        raise ValueError("Sampling seed/n are controlled by the collector")


def _load_pairs(config: dict[str, Any]) -> list[dict[str, Any]]:
    pairs = [canonicalize_pair(row, i) for i, row in enumerate(read_jsonl(config["pairs_path"]))]
    pair_ids = [p["pair_id"] for p in pairs]
    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError("canonical_pairs.jsonl contains duplicate pair_id values")
    limit = config.get("pair_limit")
    if limit is not None:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("pair_limit must be a positive integer")
        if len(pairs) < limit:
            raise ValueError(f"Requested {limit} pairs but input contains only {len(pairs)}")
        pairs = pairs[:limit]
    expected = config.get("expected_pair_count")
    if expected is not None and len(pairs) != expected:
        raise ValueError(f"Expected {expected} pairs, selected {len(pairs)}")
    if not pairs:
        raise ValueError("No pairs selected")
    return pairs


def _vote_id(pair_id: str, judge_id: str, sample_index: int) -> str:
    order = "AB" if sample_index % 2 == 0 else "BA"
    return f"{pair_id}:{judge_id}:{sample_index}:{order}"


def _shard_path(output_dir: Path, pair_id: str) -> Path:
    digest = hashlib.sha256(pair_id.encode("utf-8")).hexdigest()
    return output_dir / "shards" / f"{digest}.jsonl"


def _load_existing(
    output_dir: Path, pair_ids: set[str], signature: str,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Load every attempt; legacy rows without an explicit attempt are attempt zero."""
    existing = {pair_id: {} for pair_id in pair_ids}
    for path in sorted((output_dir / "shards").glob("*.jsonl")):
        for row in read_jsonl(path):
            pair_id = str(row.get("pair_id"))
            vote_id = str(row.get("vote_id"))
            if pair_id not in pair_ids or row.get("collection_signature") != signature:
                raise ValueError(f"Shard {path} does not match this input/config signature")
            attempt = row.get("attempt", 0)
            if not isinstance(attempt, int) or isinstance(attempt, bool) or attempt < 0:
                raise ValueError(f"Invalid attempt for collected vote_id {vote_id}")
            row["attempt"] = attempt
            attempts = existing[pair_id].setdefault(vote_id, [])
            if any(previous["attempt"] == attempt for previous in attempts):
                raise ValueError(f"Duplicate collected vote_id {vote_id} attempt {attempt}")
            attempts.append(row)
            attempts.sort(key=lambda record: record["attempt"])
            if [record["attempt"] for record in attempts] != list(range(len(attempts))):
                raise ValueError(f"Non-contiguous attempts for collected vote_id {vote_id}")
    return existing


def _next_attempt(attempts: list[dict[str, Any]]) -> int:
    return len(attempts)


def _needs_attempt(attempts: list[dict[str, Any]], max_attempts: int) -> bool:
    return not any(row["valid"] for row in attempts) and len(attempts) < max_attempts


def _first_valid(attempts: list[dict[str, Any]]) -> dict[str, Any] | None:
    return next((row for row in attempts if row["valid"]), None)


@contextmanager
def _exclusive_run_lock(path: Path):
    """Prevent two writers from rebuilding the same shards or manifest."""
    with path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_llm_factory(**kwargs):
    from vllm import LLM
    if os.environ.get("PYJL_VLLM_DISABLE_CUSTOM_ALL_REDUCE") == "1":
        # Runtime-only topology workaround; model, sampling, and collection signature stay fixed.
        kwargs["disable_custom_all_reduce"] = True
    if os.environ.get("PYJL_VLLM_ENFORCE_EAGER") == "1":
        kwargs["enforce_eager"] = True
    memory_override = os.environ.get("PYJL_VLLM_GPU_MEMORY_UTILIZATION")
    if memory_override is not None:
        requested = float(memory_override)
        frozen = float(kwargs.get("gpu_memory_utilization", 1.0))
        if not 0.0 < requested <= frozen:
            raise ValueError("Runtime GPU memory utilization must be positive and not above the frozen value")
        kwargs["gpu_memory_utilization"] = requested
    return LLM(**kwargs)


def _default_sampling_factory(**kwargs):
    from vllm import SamplingParams
    return SamplingParams(**kwargs)


def collect_votes(config_path: str | Path, llm_factory=None, sampling_factory=None) -> dict[str, Any]:
    """Collect or resume real votes; retry only unresolved vote IDs, never invent labels."""
    config = read_json(config_path)
    _validate_config(config)
    pairs = _load_pairs(config)
    pairs_path = Path(config["pairs_path"]).resolve()
    pairs_sha256 = sha256_file(pairs_path)
    # This signature intentionally depends only on config and input hashes, so
    # adding resume/retry implementation support does not strand old shards.
    signature = stable_id("vote_collection", {"config": config, "pairs_sha256": pairs_sha256}, length=64)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    pair_ids = {p["pair_id"] for p in pairs}
    with _exclusive_run_lock(output_dir / "collection.lock"):
        previous = read_json(output_dir / "collection_manifest.json") if (output_dir / "collection_manifest.json").exists() else None
        if previous and previous.get("collection_signature") != signature:
            raise ValueError("Existing manifest belongs to a different input/config signature")
        snapshot_path = output_dir / "collection_config.json"
        if snapshot_path.exists():
            if read_json(snapshot_path) != config:
                raise ValueError("Existing collection config snapshot does not match the requested config")
        else:
            write_json(snapshot_path, config)
        existing = _load_existing(output_dir, pair_ids, signature)
        votes_per_pair = config["votes_per_pair_per_judge"]
        max_attempts = config.get("max_attempts", 4)
        planned_count = len(pairs) * len(config["judges"]) * votes_per_pair
        run = {
            "run_id": f"{time.time_ns()}-{os.getpid()}", "started_at": _utc_now(), "status": "running",
            "new_records": 0, "new_valid_records": 0, "new_invalid_records": 0,
            "generation_seconds": 0.0, "generation_gpu_hours": 0.0, "model_loads": [],
        }
        manifest: dict[str, Any] = {
            "schema_version": 1, "status": "running", "collection_signature": signature,
            "task": config["task"], "pairs_path": str(pairs_path), "pairs_sha256": pairs_sha256,
            "pair_count": len(pairs), "planned_vote_count": planned_count,
            "planned_distinct_vote_count": planned_count, "max_attempts": max_attempts,
            "votes_per_pair_per_judge": votes_per_pair, "judges": config["judges"],
            "sampling": config["sampling"], "chat_template_kwargs": config.get("chat_template_kwargs", {}),
            "retry_seed_rule": "config.seed + judge_index*1000000 + sample_index + attempt*1000000000",
            "cost_unit": "gpu_hour", "runs": (previous or {}).get("runs", []) + [run],
            "measured_model_load_gpu_hours": (previous or {}).get("measured_model_load_gpu_hours", 0.0),
            "cost_method": "Measured batch elapsed_seconds * tensor_parallel_size / 3600, amortized per output; model loading reported separately.",
        }
        write_json(output_dir / "collection_manifest.json", manifest)
        llm_factory = llm_factory or _default_llm_factory
        sampling_factory = sampling_factory or _default_sampling_factory
        try:
            for judge_index, judge_id in enumerate(sorted(config["judges"])):
                judge = config["judges"][judge_id]
                unresolved = [
                    (pair, sample_index) for pair in pairs for sample_index in range(votes_per_pair)
                    if _needs_attempt(
                        existing[pair["pair_id"]].get(_vote_id(pair["pair_id"], judge_id, sample_index), []),
                        max_attempts,
                    )
                ]
                if not unresolved:
                    continue
                load_started = time.perf_counter()
                llm = llm_factory(
                    model=judge["model"], revision=judge["revision"],
                    tensor_parallel_size=judge.get("tensor_parallel_size", 1),
                    max_model_len=config["max_model_len"], max_num_seqs=config["batch_size"],
                    gpu_memory_utilization=float(config.get("gpu_memory_utilization", 0.85)),
                )
                load_elapsed = time.perf_counter() - load_started
                run["model_loads"].append({
                    "judge_id": judge_id, "seconds": load_elapsed,
                    "gpu_hours": load_elapsed * judge.get("tensor_parallel_size", 1) / 3600.0,
                })
                for sample_index in range(votes_per_pair):
                    order = "AB" if sample_index % 2 == 0 else "BA"
                    for attempt in range(max_attempts):
                        pending = []
                        for pair in pairs:
                            vote_id = _vote_id(pair["pair_id"], judge_id, sample_index)
                            attempts = existing[pair["pair_id"]].get(vote_id, [])
                            if _needs_attempt(attempts, max_attempts) and _next_attempt(attempts) == attempt:
                                pending.append(pair)
                        if not pending:
                            continue
                        seed = config["seed"] + judge_index * 1_000_000 + sample_index + attempt * 1_000_000_000
                        sampling_dict = {**config["sampling"], "n": 1, "seed": seed}
                        sampling_params = sampling_factory(**sampling_dict)
                        for start in range(0, len(pending), config["batch_size"]):
                            batch = pending[start:start + config["batch_size"]]
                            messages = [build_judge_messages(pair, config["task"], order) for pair in batch]
                            batch_id = f"{run['run_id']}:{judge_id}:{sample_index}:{attempt}:{start}"
                            batch_started = time.perf_counter()
                            results = llm.chat(
                                messages, sampling_params=sampling_params, use_tqdm=False,
                                chat_template_kwargs=config.get("chat_template_kwargs", {}),
                            )
                            elapsed = time.perf_counter() - batch_started
                            if len(results) != len(batch) or elapsed <= 0:
                                raise RuntimeError(f"Invalid vLLM result count or timing for {batch_id}")
                            per_vote_cost = elapsed * judge.get("tensor_parallel_size", 1) / 3600.0 / len(batch)
                            new_records = []
                            for pair, result in zip(batch, results):
                                if len(result.outputs) != 1:
                                    raise RuntimeError(f"Expected one completion per prompt for {batch_id}")
                                completion = result.outputs[0]
                                raw_response = completion.text if isinstance(completion.text, str) else str(completion.text)
                                parse_error = None
                                try:
                                    displayed = parse_raw_choice(raw_response)
                                except ValueError as exc:
                                    displayed, parse_error = None, str(exc)
                                vote_id = _vote_id(pair["pair_id"], judge_id, sample_index)
                                record = {
                                    "vote_id": vote_id, "attempt": attempt,
                                    "pair_id": pair["pair_id"], "judge_id": judge_id,
                                    "sample_index": sample_index, "order": order,
                                    "displayed_choice": displayed,
                                    "canonical_choice": choice_to_canonical(displayed, order) if displayed else None,
                                    "raw_response": raw_response, "valid": displayed is not None,
                                    "parse_status": "valid" if displayed else "invalid", "parse_error": parse_error,
                                    "input_tokens": len(result.prompt_token_ids), "output_tokens": len(completion.token_ids),
                                    "latency_seconds": elapsed, "latency_scope": "sample_batch",
                                    "cost": per_vote_cost, "cost_unit": "gpu_hour",
                                    "cost_allocation": "measured_batch_gpu_hours_divided_by_batch_outputs",
                                    "batch_id": batch_id, "batch_elapsed_seconds": elapsed,
                                    "gpu_count": judge.get("tensor_parallel_size", 1),
                                    "model": judge["model"], "model_revision": judge["revision"],
                                    "sampling_params": sampling_dict,
                                    "chat_template_kwargs": config.get("chat_template_kwargs", {}),
                                    "run_id": run["run_id"], "collection_signature": signature,
                                }
                                new_records.append(record)
                                existing[pair["pair_id"]].setdefault(vote_id, []).append(record)
                            for pair in batch:
                                pair_id = pair["pair_id"]
                                shard_rows = sorted(
                                    (row for attempts in existing[pair_id].values() for row in attempts),
                                    key=lambda row: (row["judge_id"], row["sample_index"], row["vote_id"], row["attempt"]),
                                )
                                write_jsonl(_shard_path(output_dir, pair_id), shard_rows)
                            run["new_records"] += len(new_records)
                            run["new_valid_records"] += sum(row["valid"] for row in new_records)
                            run["new_invalid_records"] += sum(not row["valid"] for row in new_records)
                            run["generation_seconds"] += elapsed
                            run["generation_gpu_hours"] += per_vote_cost * len(batch)
                del llm
                gc.collect()
            raw_records = sorted(
                (row for pair in pairs for attempts in existing[pair["pair_id"]].values() for row in attempts),
                key=lambda row: (row["pair_id"], row["judge_id"], row["sample_index"], row["vote_id"], row["attempt"]),
            )
            distinct_count = sum(len(existing[pair["pair_id"]]) for pair in pairs)
            if distinct_count != planned_count:
                raise RuntimeError(f"Resume pass ended with {distinct_count}/{planned_count} planned distinct votes")
            selected = [
                _first_valid(existing[pair["pair_id"]][vote_id])
                for pair in pairs for vote_id in sorted(existing[pair["pair_id"]])
            ]
            valid_votes = sorted(
                (normalize_vote(row) for row in selected if row is not None),
                key=lambda row: (row["pair_id"], row["judge_id"], row["sample_index"], row["vote_id"]),
            )
            write_jsonl(output_dir / "raw_votes.jsonl", raw_records)
            write_jsonl(output_dir / "votes.jsonl", valid_votes)
            raw_balance = vote_balance_report(raw_records)
            valid_balance = vote_balance_report(valid_votes)
            run["status"] = "completed"
            run["finished_at"] = _utc_now()
            current_load = sum(item["gpu_hours"] for item in run["model_loads"])
            valid_generation_gpu_hours = sum(float(row["cost"]) for row in raw_records if row["valid"])
            invalid_generation_gpu_hours = sum(float(row["cost"]) for row in raw_records if not row["valid"])
            generation_gpu_hours = valid_generation_gpu_hours + invalid_generation_gpu_hours
            invalid_attempt_count = sum(not row["valid"] for row in raw_records)
            manifest.update({
                "status": "completed", "raw_vote_count": len(raw_records), "raw_attempt_count": len(raw_records),
                "valid_vote_count": len(valid_votes), "valid_attempt_count": sum(row["valid"] for row in raw_records),
                "invalid_vote_count": invalid_attempt_count, "invalid_attempt_count": invalid_attempt_count,
                "raw_all_groups_balanced": raw_balance["all_groups_balanced"],
                "valid_all_groups_balanced": valid_balance["all_groups_balanced"],
                "valid_panel_ready": len(valid_votes) == planned_count and valid_balance["all_groups_balanced"],
                "measured_valid_generation_gpu_hours": valid_generation_gpu_hours,
                "measured_invalid_generation_gpu_hours": invalid_generation_gpu_hours,
                "measured_generation_gpu_hours": generation_gpu_hours,
                "measured_model_load_gpu_hours": manifest["measured_model_load_gpu_hours"] + current_load,
                "measured_total_gpu_hours": generation_gpu_hours + manifest["measured_model_load_gpu_hours"] + current_load,
                "cost_scope": "all_prerecorded_attempts_and_model_loads_not_revealed_vote_or_online_execution_cost",
                "outputs": {
                    name: {"path": str(output_dir / filename), "sha256": sha256_file(output_dir / filename)}
                    for name, filename in (("raw_votes", "raw_votes.jsonl"), ("valid_votes", "votes.jsonl"))
                },
            })
            write_json(output_dir / "collection_manifest.json", manifest)
            return manifest
        except BaseException:
            run["status"] = "failed"
            run["finished_at"] = _utc_now()
            manifest["status"] = "failed_resumable"
            manifest["measured_model_load_gpu_hours"] += sum(item["gpu_hours"] for item in run["model_loads"])
            manifest["last_error"] = "Collection interrupted; every completed atomic attempt shard can be resumed with the identical config."
            write_json(output_dir / "collection_manifest.json", manifest)
            raise


def main():
    parser = argparse.ArgumentParser(description="Collect real balanced AB/BA votes with offline vLLM")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(collect_votes(args.config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
