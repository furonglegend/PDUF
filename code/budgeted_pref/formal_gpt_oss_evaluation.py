"""Independent, pre-frozen GPT-OSS evaluation for formal downstream runs.

The module never reads human labels. It reuses the original task prompts and
A/B parser, but owns manifest freezing, position assignment, response binding,
vLLM execution, invalid/oversized losses, and measured judge-cost accounting.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

from .io_utils import read_json, read_jsonl, sha256_file, write_json
from .model_loading import directory_sha256
from .vote_collection import build_judge_messages
from .votes import choice_to_canonical, parse_raw_choice

PROTOCOL = "independent_gpt_oss_pairwise_v1"
FORMAL_PAIR_COUNT = 2048
JUDGE_SAMPLING_SEED = 13
POSITION_SEED = 42
RESPONSE_GENERATION_SEED = 55
TEMPERATURE = 0.8
MIN_TOKENS = 10
MAX_TOKENS = 4096
MAX_MODEL_LEN = 8192
PROMPT_TOKEN_BUDGET = 4032
JUDGE_CHAT_TEMPLATE = {
    "tokenize": True,
    "add_generation_prompt": True,
    "messages": "original_build_judge_messages_including_system_responses_and_position",
}
INVALID_RULE = "invalid_is_trained_loss_without_retry"
OVERSIZED_RULE = "full_judge_prompt_over_4032_or_response_over_4096_is_trained_loss_without_judge_call"
COST_RULE = "each_judge_batch_generation_cost_is_equal_shared_across_its_outcomes"
FIXED_COST_RULE = "judge_load_and_unload_cost_is_equal_shared_across_all_2048_outcomes"
FULL_REVISION = re.compile(r"[0-9a-f]{40}")
LABEL_FIELDS = {"human_label", "training_label", "label", "labels", "preference_label"}


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _text_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _is_hash(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _reference(path: str | Path, sha256: str) -> dict[str, str]:
    return {"path": str(Path(path).resolve()), "sha256": sha256}


def _file_reference(path: str | Path) -> dict[str, str]:
    return _reference(path, sha256_file(path))


def _directory_reference(path: str | Path) -> dict[str, str]:
    return _reference(path, directory_sha256(path))


def _read_file_reference(reference: Any, label: str) -> dict[str, Any]:
    if (
        not isinstance(reference, dict) or set(reference) != {"path", "sha256"}
        or not isinstance(reference.get("path"), str) or not _is_hash(reference.get("sha256"))
    ):
        raise ValueError(f"{label} requires exactly path and SHA256")
    path = Path(reference["path"])
    if not path.is_absolute() or path.resolve() != path or sha256_file(path) != reference["sha256"]:
        raise ValueError(f"{label} path/hash does not match the actual file")
    return read_json(path)


def _validate_directory_reference(reference: Any, label: str) -> None:
    if (
        not isinstance(reference, dict) or set(reference) != {"path", "sha256"}
        or not isinstance(reference.get("path"), str) or not _is_hash(reference.get("sha256"))
    ):
        raise ValueError(f"{label} requires exactly path and directory SHA256")
    path = Path(reference["path"])
    if not path.is_absolute() or path.resolve() != path or directory_sha256(path) != reference["sha256"]:
        raise ValueError(f"{label} path/hash does not match the actual adapter directory")


def _read_unlabeled_pairs(path: str | Path) -> list[dict[str, Any]]:
    pairs = []
    for index, row in enumerate(read_jsonl(path)):
        if LABEL_FIELDS & set(row):
            raise ValueError("Held-out GPT-OSS evaluation pairs must be unlabeled")
        prompt = row.get("prompt")
        if (
            not isinstance(row.get("pair_id"), str) or not row["pair_id"]
            or not isinstance(prompt, list) or not prompt
            or any(not isinstance(message, dict) or not isinstance(message.get("content"), str) for message in prompt)
            or not isinstance(row.get("response_a"), str) or not isinstance(row.get("response_b"), str)
        ):
            raise ValueError(f"Invalid held-out pair at row {index}")
        pairs.append(row)
    if len(pairs) != FORMAL_PAIR_COUNT:
        raise ValueError(f"GPT-OSS evaluation requires exactly {FORMAL_PAIR_COUNT} held-out pairs")
    return pairs


def _pair_entries(pairs: list[dict[str, Any]]) -> list[dict[str, str]]:
    entries = []
    for pair in pairs:
        content = {
            "prompt": pair["prompt"], "response_a": pair["response_a"], "response_b": pair["response_b"],
        }
        entries.append({
            "pair_id": pair["pair_id"],
            "content_id": "content_" + _canonical_hash(pair["prompt"]),
            "pair_sha256": _canonical_hash(content),
        })
    if len({entry["pair_id"] for entry in entries}) != FORMAL_PAIR_COUNT:
        raise ValueError("GPT-OSS evaluation pair IDs must be unique")
    if len({entry["content_id"] for entry in entries}) != FORMAL_PAIR_COUNT:
        raise ValueError("GPT-OSS evaluation content IDs must be unique")
    return entries


def _validate_manifest(manifest: dict[str, Any]) -> None:
    judge = manifest.get("judge")
    sampling = manifest.get("sampling")
    entries = manifest.get("pairs")
    if (
        manifest.get("schema_version") != 1 or manifest.get("protocol") != PROTOCOL
        or manifest.get("status") != "pre_frozen"
        or manifest.get("task") not in {"helpfulness", "summarization"}
        or manifest.get("pair_count") != FORMAL_PAIR_COUNT
        or not isinstance(entries, list) or len(entries) != FORMAL_PAIR_COUNT
    ):
        raise ValueError("GPT-OSS manifest must pre-freeze exactly 2048 held-out pairs")
    if (
        not isinstance(judge, dict) or not isinstance(judge.get("model"), str)
        or "gpt-oss" not in judge["model"].lower()
        or not isinstance(judge.get("revision"), str) or not FULL_REVISION.fullmatch(judge["revision"])
        or not isinstance(judge.get("tokenizer_model"), str) or not judge["tokenizer_model"]
        or not isinstance(judge.get("tokenizer_revision"), str)
        or not FULL_REVISION.fullmatch(judge["tokenizer_revision"])
    ):
        raise ValueError("GPT-OSS judge and tokenizer require pinned models and full revisions")
    if (
        manifest.get("judge_sampling_seed") != JUDGE_SAMPLING_SEED
        or manifest.get("position_seed") != POSITION_SEED
        or manifest.get("response_generation_seed") != RESPONSE_GENERATION_SEED
        or not isinstance(sampling, dict)
        or sampling.get("temperature") != TEMPERATURE
        or sampling.get("min_tokens") != MIN_TOKENS
        or sampling.get("max_tokens") != MAX_TOKENS
        or sampling.get("max_model_len") != MAX_MODEL_LEN
        or manifest.get("prompt_token_budget") != PROMPT_TOKEN_BUDGET
        or manifest.get("judge_chat_template") != JUDGE_CHAT_TEMPLATE
        or type(manifest.get("batch_size")) is not int or manifest["batch_size"] <= 0
        or manifest.get("invalid_rule") != INVALID_RULE
        or manifest.get("oversized_rule") != OVERSIZED_RULE
    ):
        raise ValueError("GPT-OSS manifest differs from the frozen seeds, sampling, batch, or loss rules")
    from .formal_response_generation import _validate_response_protocol

    _validate_response_protocol(manifest.get("response_generation"))
    pair_ids = [entry.get("pair_id") for entry in entries]
    content_ids = [entry.get("content_id") for entry in entries]
    if (
        len(set(pair_ids)) != FORMAL_PAIR_COUNT or len(set(content_ids)) != FORMAL_PAIR_COUNT
        or any(not isinstance(entry.get("pair_sha256"), str) or not _is_hash(entry["pair_sha256"]) for entry in entries)
        or manifest.get("pair_ids_sha256") != _canonical_hash(pair_ids)
        or manifest.get("content_ids_sha256") != _canonical_hash(content_ids)
        or manifest.get("pair_content_sha256") != _canonical_hash([entry["pair_sha256"] for entry in entries])
    ):
        raise ValueError("GPT-OSS manifest pair/content ID coverage or hashes do not recompute")


def _response_protocol(config: dict[str, Any]) -> dict[str, Any]:
    from .formal_response_generation import response_protocol

    return response_protocol(config)


def freeze_evaluation_manifest(
    config_path: str | Path, output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Freeze a real or synthetic unlabeled 2048-pair input without executing a model."""
    config = read_json(config_path)
    pairs_path = Path(config["held_out_pairs_path"]).resolve()
    pairs = _read_unlabeled_pairs(pairs_path)
    entries = _pair_entries(pairs)
    judge = config.get("judge")
    if isinstance(judge, dict):
        judge = {
            "model": judge.get("model"), "revision": judge.get("revision"),
            "tokenizer_model": judge.get("tokenizer_model", judge.get("model")),
            "tokenizer_revision": judge.get("tokenizer_revision", judge.get("revision")),
        }
    sampling = {
        "temperature": config.get("temperature", TEMPERATURE),
        "min_tokens": config.get("min_tokens", MIN_TOKENS),
        "max_tokens": config.get("max_tokens", MAX_TOKENS),
        "max_model_len": config.get("max_model_len", MAX_MODEL_LEN),
    }
    manifest = {
        "schema_version": 1, "protocol": PROTOCOL, "status": "pre_frozen",
        "task": config.get("task"), "pair_count": FORMAL_PAIR_COUNT,
        "held_out_pairs": _file_reference(pairs_path), "pairs": entries,
        "pair_ids_sha256": _canonical_hash([entry["pair_id"] for entry in entries]),
        "content_ids_sha256": _canonical_hash([entry["content_id"] for entry in entries]),
        "pair_content_sha256": _canonical_hash([entry["pair_sha256"] for entry in entries]),
        "judge": judge, "judge_sampling_seed": config.get("judge_sampling_seed", JUDGE_SAMPLING_SEED),
        "position_seed": config.get("position_seed", POSITION_SEED),
        "response_generation_seed": config.get("response_generation_seed", RESPONSE_GENERATION_SEED),
        "response_generation": _response_protocol(config),
        "sampling": sampling, "batch_size": config.get("batch_size"),
        "prompt_token_budget": config.get("prompt_token_budget", PROMPT_TOKEN_BUDGET),
        "judge_chat_template": copy.deepcopy(JUDGE_CHAT_TEMPLATE),
        "invalid_rule": config.get("invalid_rule", INVALID_RULE),
        "oversized_rule": config.get("oversized_rule", OVERSIZED_RULE),
        "tuning_role": "fixed_common_evaluation_protocol_not_a_tuning_parameter",
    }
    _validate_manifest(manifest)
    destination = Path(output_path or config["output_path"]).resolve()
    write_json(destination, manifest)
    return {"path": str(destination), "sha256": sha256_file(destination)}


def _load_manifest(reference: dict[str, str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = _read_file_reference(reference, "GPT-OSS evaluation manifest")
    _validate_manifest(manifest)
    pairs_reference = manifest.get("held_out_pairs")
    pairs_path = Path(pairs_reference["path"])
    if sha256_file(pairs_path) != pairs_reference["sha256"]:
        raise ValueError("GPT-OSS held-out pair file hash does not match its manifest")
    pairs = _read_unlabeled_pairs(pairs_path)
    if _pair_entries(pairs) != manifest["pairs"]:
        raise ValueError("GPT-OSS held-out pair/content entries differ from the frozen manifest")
    return manifest, pairs


def _positions(manifest: dict[str, Any]) -> dict[str, str]:
    rng = random.Random(POSITION_SEED)
    return {
        entry["pair_id"]: "AB" if rng.random() < 0.5 else "BA"
        for entry in manifest["pairs"]
    }


def _load_responses(path: str | Path, pair_ids: list[str], label: str) -> dict[str, str]:
    responses = {}
    for row in read_jsonl(path):
        pair_id = row.get("pair_id")
        response = row.get("response")
        if not isinstance(pair_id, str) or pair_id in responses or not isinstance(response, str):
            raise ValueError(f"{label} contains a duplicate or invalid response row")
        responses[pair_id] = response
    if set(responses) != set(pair_ids) or len(responses) != FORMAL_PAIR_COUNT:
        raise ValueError(f"{label} must cover exactly the same 2048 pair IDs")
    return responses


def _validate_generation_pair(
    trained: dict[str, Any], base: dict[str, Any], *, manifest: dict[str, Any],
) -> None:
    from .formal_response_generation import validate_response_generation_pair

    validate_response_generation_pair(trained, base, manifest=manifest)


def _default_llm_factory(**kwargs):
    from vllm import LLM
    return LLM(**kwargs)


def _default_sampling_factory(**kwargs):
    from vllm import SamplingParams
    return SamplingParams(**kwargs)


def _default_tokenizer_factory(model: str, revision: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model, revision=revision)


def _token_count(tokenizer: Any, text: str) -> int:
    if hasattr(tokenizer, "encode"):
        return len(tokenizer.encode(text, add_special_tokens=False))
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _judge_prompt_token_count(
    tokenizer: Any, pair: dict[str, Any], trained: str, base: str, task: str, position: str,
) -> int:
    messages = build_judge_messages(
        {"prompt": pair["prompt"], "response_a": trained, "response_b": base}, task, position,
    )
    token_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
    )
    return len(token_ids)


def _nonnegative_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric, finite, and nonnegative")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{label} must be numeric, finite, and nonnegative")
    return result


def _cost(seconds: float, gpu_count: int, label: str) -> float:
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"{label} measured seconds must be finite and nonnegative")
    return seconds * gpu_count / 3600.0


def run_gpt_oss_evaluation(
    config_path: str | Path,
    *,
    llm_factory=None,
    tokenizer_factory=None,
    sampling_factory=None,
    clock=time.perf_counter,
) -> dict[str, Any]:
    """Execute the frozen protocol with real vLLM or injected synthetic factories."""
    config = read_json(config_path)
    manifest, pairs = _load_manifest(config.get("evaluation_manifest"))
    for field in ("run_id", "task", "model", "budget_id", "method"):
        if not isinstance(config.get(field), str) or not config[field]:
            raise ValueError(f"GPT-OSS evaluation run lacks {field}")
    if config["task"] != manifest["task"] or type(config.get("matrix_seed")) is not int:
        raise ValueError("GPT-OSS evaluation task or matrix seed is invalid")
    from .formal_response_generation import load_response_generation_pair

    trained_generation, base_generation = load_response_generation_pair(
        config.get("trained_response_generation"), config.get("base_response_generation"), manifest=manifest,
    )
    for field in ("run_id", "task", "model", "budget_id", "method", "matrix_seed"):
        if trained_generation[field] != config[field]:
            raise ValueError(f"Response generation evidence differs from evaluation {field}")
    trained_reference = trained_generation["responses"]
    base_reference = base_generation["responses"]
    pair_ids = [entry["pair_id"] for entry in manifest["pairs"]]
    trained_responses = _load_responses(trained_reference["path"], pair_ids, "Trained responses")
    base_responses = _load_responses(base_reference["path"], pair_ids, "Base responses")

    llm_factory = llm_factory or _default_llm_factory
    tokenizer_factory = tokenizer_factory or _default_tokenizer_factory
    sampling_factory = sampling_factory or _default_sampling_factory
    gpu_count = config.get("tensor_parallel_size", 1)
    if type(gpu_count) is not int or gpu_count <= 0:
        raise ValueError("GPT-OSS tensor_parallel_size must be a positive integer")
    tokenizer_started = clock()
    tokenizer = tokenizer_factory(manifest["judge"]["tokenizer_model"], manifest["judge"]["tokenizer_revision"])
    tokenizer_seconds = _nonnegative_number(
        clock() - tokenizer_started, "Judge tokenizer load seconds",
    )
    positions = _positions(manifest)
    pending = []
    outcomes = {}
    for pair, entry in zip(pairs, manifest["pairs"]):
        pair_id = pair["pair_id"]
        trained_text, base_text = trained_responses[pair_id], base_responses[pair_id]
        prompt_tokens = _judge_prompt_token_count(
            tokenizer, pair, trained_text, base_text, manifest["task"], positions[pair_id],
        )
        trained_tokens = _token_count(tokenizer, trained_text)
        base_tokens = _token_count(tokenizer, base_text)
        oversized = (
            prompt_tokens > manifest["prompt_token_budget"]
            or trained_tokens > MAX_TOKENS or base_tokens > MAX_TOKENS
        )
        outcome = {
            "pair_id": pair_id, "content_id": entry["content_id"], "pair_sha256": entry["pair_sha256"],
            "outcome": 0, "trained_won": False, "verdict": "Oversized" if oversized else None,
            "position": positions[pair_id], "displayed_choice": None, "canonical_choice": None,
            "raw_output": None, "raw_output_sha256": None,
            "status": "oversized" if oversized else "pending", "invalid": False, "oversized": oversized,
            "judge_called": False, "judge_call_count": 0, "invalid_reason": "response_oversized" if oversized else None,
            "prompt_tokens": prompt_tokens, "trained_response_tokens": trained_tokens,
            "base_response_tokens": base_tokens, "generation_judging_cost": 0.0,
            "batch_id": None,
        }
        outcomes[pair_id] = outcome
        if not oversized:
            pending.append((pair, trained_text, base_text))

    llm = None
    load_cost = unload_cost = 0.0
    batches = []
    if pending:
        load_started = clock()
        llm = llm_factory(
            model=manifest["judge"]["model"], revision=manifest["judge"]["revision"],
            tokenizer=manifest["judge"]["tokenizer_model"],
            tokenizer_revision=manifest["judge"]["tokenizer_revision"],
            max_model_len=MAX_MODEL_LEN, max_num_seqs=manifest["batch_size"],
            tensor_parallel_size=gpu_count,
            gpu_memory_utilization=float(config.get("gpu_memory_utilization", 0.85)),
            enforce_eager=bool(config.get("enforce_eager", True)),
        )
        load_cost = _cost(clock() - load_started, gpu_count, "Judge model load")
        sampling = sampling_factory(
            temperature=TEMPERATURE, min_tokens=MIN_TOKENS, max_tokens=MAX_TOKENS,
            seed=JUDGE_SAMPLING_SEED, n=1,
        )
        for start in range(0, len(pending), manifest["batch_size"]):
            batch = pending[start:start + manifest["batch_size"]]
            messages = [
                build_judge_messages({"prompt": pair["prompt"], "response_a": trained, "response_b": base}, manifest["task"], positions[pair["pair_id"]])
                for pair, trained, base in batch
            ]
            batch_id = f"judge-batch-{start // manifest['batch_size']:06d}"
            started = clock()
            results = llm.chat(messages, sampling_params=sampling, use_tqdm=False)
            batch_cost = _cost(clock() - started, gpu_count, "Judge generation")
            if len(results) != len(batch) or batch_cost <= 0:
                raise RuntimeError("GPT-OSS judge returned an invalid result count or nonpositive generation cost")
            pair_cost = batch_cost / len(batch)
            batches.append({
                "batch_id": batch_id, "pair_ids": [pair["pair_id"] for pair, _, _ in batch],
                "generation_gpu_hours": batch_cost, "cost_rule": COST_RULE,
            })
            for (pair, _, _), result in zip(batch, results):
                pair_id = pair["pair_id"]
                if len(result.outputs) != 1:
                    raise RuntimeError("GPT-OSS judge must return exactly one completion per pair")
                completion = result.outputs[0]
                raw = completion.text
                outcome = outcomes[pair_id]
                outcome.update({
                    "raw_output": raw, "raw_output_sha256": _text_hash(raw),
                    "judge_called": True, "judge_call_count": 1,
                    "generation_judging_cost": pair_cost, "batch_id": batch_id,
                })
                try:
                    displayed = parse_raw_choice(raw)
                    canonical = choice_to_canonical(displayed, positions[pair_id])
                except ValueError:
                    outcome.update({"status": "invalid", "invalid": True, "verdict": "Invalid", "invalid_reason": "unparseable_judge_output"})
                    continue
                won = canonical == "A"
                outcome.update({
                    "outcome": 1 if won else 0, "trained_won": won,
                    "verdict": "trained_win" if won else "trained_loss",
                    "displayed_choice": displayed, "canonical_choice": canonical,
                    "status": "valid", "invalid_reason": None,
                })
        unload_started = clock()
        del llm
        llm = None
        gc.collect()
        unload_cost = _cost(clock() - unload_started, gpu_count, "Judge model unload")

    fixed_cost = load_cost + unload_cost
    fixed_share = fixed_cost / FORMAL_PAIR_COUNT
    generation_total = math.fsum(batch["generation_gpu_hours"] for batch in batches)
    ordered_outcomes = []
    for pair_id in pair_ids:
        outcome = outcomes[pair_id]
        outcome["fixed_judging_cost"] = fixed_share
        outcome["judging_cost"] = outcome["generation_judging_cost"] + fixed_share
        outcome["cost_rule"] = COST_RULE + "; " + FIXED_COST_RULE
        ordered_outcomes.append(outcome)
    total_cost = fixed_cost + generation_total
    win_rate = math.fsum(outcome["outcome"] for outcome in ordered_outcomes) / FORMAL_PAIR_COUNT
    trained_generation["responses"] = trained_reference
    base_generation["responses"] = base_reference
    result = {
        "schema_version": 1, "protocol": PROTOCOL, "status": "completed", "execution_mode": "online",
        "run_id": config["run_id"], "task": config["task"], "model": config["model"],
        "budget_id": config["budget_id"], "seed": config["matrix_seed"], "matrix_seed": config["matrix_seed"],
        "method": config["method"], "evaluation_manifest": copy.deepcopy(config["evaluation_manifest"]),
        "evaluation_manifest_sha256": config["evaluation_manifest"]["sha256"],
        "trained_responses": trained_reference, "base_responses": base_reference,
        "response_generation_seed": RESPONSE_GENERATION_SEED,
        "response_generation": copy.deepcopy(manifest["response_generation"]),
        "trained_response_generation": trained_generation, "base_response_generation": base_generation,
        "trained_response_generation_evidence": copy.deepcopy(config["trained_response_generation"]),
        "base_response_generation_evidence": copy.deepcopy(config["base_response_generation"]),
        "shared_sft_adapter": copy.deepcopy(trained_generation["sft_adapter"]),
        "judge": copy.deepcopy(manifest["judge"]), "judge_sampling_seed": JUDGE_SAMPLING_SEED,
        "position_seed": POSITION_SEED, "sampling": copy.deepcopy(manifest["sampling"]),
        "batch_size": manifest["batch_size"], "invalid_rule": INVALID_RULE, "oversized_rule": OVERSIZED_RULE,
        "pair_outcomes": ordered_outcomes, "pair_count": FORMAL_PAIR_COUNT,
        "valid_count": sum(outcome["status"] == "valid" for outcome in ordered_outcomes),
        "invalid_count": sum(outcome["status"] == "invalid" for outcome in ordered_outcomes),
        "oversized_count": sum(outcome["status"] == "oversized" for outcome in ordered_outcomes),
        "win_rate": win_rate, "judge_batches": batches,
        "judge_costs": {
            "cost_unit": "gpu_hour", "model_load_gpu_hours": load_cost,
            "generation_gpu_hours": generation_total, "model_unload_gpu_hours": unload_cost,
            "tokenizer_load_seconds": tokenizer_seconds, "tokenizer_gpu_hours": 0.0,
            "fixed_gpu_hours": fixed_cost, "fixed_cost_per_outcome": fixed_share,
            "total_gpu_hours": total_cost, "generation_cost_rule": COST_RULE,
            "fixed_cost_rule": FIXED_COST_RULE,
            "valid_outcome_rule": "measured generation batch share plus fixed load/unload share",
            "invalid_outcome_rule": "same cost as a valid judged outcome; no retry; trained loss",
            "oversized_outcome_rule": "zero judge-generation cost plus fixed load/unload share; no judge call; trained loss",
        },
        "cost_unit": "gpu_hour", "measured_final_judging_gpu_hours": total_cost,
    }
    validate_final_evaluation(result, tokenizer_factory=tokenizer_factory)
    output_path = Path(config["output_path"]).resolve()
    write_json(output_path, result)
    return result


def validate_final_evaluation(evaluation: dict[str, Any], *, tokenizer_factory=None) -> None:
    """Reload pinned inputs and recompute coverage, Oversized, verdicts, and costs."""
    if evaluation.get("protocol") != PROTOCOL:
        raise ValueError("Not an independent GPT-OSS evaluation artifact")
    manifest, pairs = _load_manifest(evaluation.get("evaluation_manifest"))
    if (
        evaluation.get("schema_version") != 1 or evaluation.get("status") != "completed"
        or evaluation.get("execution_mode") != "online" or evaluation.get("cost_unit") != "gpu_hour"
        or evaluation.get("judge") != manifest["judge"]
        or evaluation.get("judge_sampling_seed") != manifest["judge_sampling_seed"]
        or evaluation.get("position_seed") != manifest["position_seed"]
        or evaluation.get("response_generation_seed") != manifest["response_generation_seed"]
        or evaluation.get("response_generation") != manifest["response_generation"]
        or evaluation.get("sampling") != manifest["sampling"]
        or evaluation.get("batch_size") != manifest["batch_size"]
        or evaluation.get("invalid_rule") != manifest["invalid_rule"]
        or evaluation.get("oversized_rule") != manifest["oversized_rule"]
    ):
        raise ValueError("GPT-OSS final evaluation does not match the frozen judge protocol")
    if evaluation.get("evaluation_manifest_sha256") != evaluation["evaluation_manifest"]["sha256"]:
        raise ValueError("GPT-OSS final evaluation manifest hash alias mismatch")
    from .formal_response_generation import load_response_generation_pair

    trained_generation, base_generation = load_response_generation_pair(
        evaluation.get("trained_response_generation_evidence"),
        evaluation.get("base_response_generation_evidence"), manifest=manifest,
    )
    for field in ("run_id", "task", "model", "budget_id", "method", "matrix_seed"):
        if trained_generation.get(field) != evaluation.get(field):
            raise ValueError(f"Trained response generation identity differs from final evaluation {field}")
    if (
        evaluation.get("trained_response_generation") != trained_generation
        or evaluation.get("base_response_generation") != base_generation
    ):
        raise ValueError("Embedded response generation differs from its hashed evidence file")
    pair_ids = [entry["pair_id"] for entry in manifest["pairs"]]
    trained_reference = evaluation.get("trained_responses")
    base_reference = evaluation.get("base_responses")
    response_rows = {}
    for reference, label in ((trained_reference, "Trained responses"), (base_reference, "Base responses")):
        path = Path(reference["path"])
        if not path.is_absolute() or path.resolve() != path or sha256_file(path) != reference.get("sha256"):
            raise ValueError(f"{label} path/hash does not match the final evaluation")
        response_rows[label] = _load_responses(path, pair_ids, label)
    pinned_tokenizer = (tokenizer_factory or _default_tokenizer_factory)(
        manifest["judge"]["tokenizer_model"], manifest["judge"]["tokenizer_revision"],
    )
    if trained_generation.get("responses") != trained_reference or base_generation.get("responses") != base_reference:
        raise ValueError("GPT-OSS response generation and response file references differ")
    if evaluation.get("shared_sft_adapter") != trained_generation["sft_adapter"]:
        raise ValueError("GPT-OSS shared SFT adapter identity mismatch")
    outcomes = evaluation.get("pair_outcomes")
    if not isinstance(outcomes, list) or len(outcomes) != FORMAL_PAIR_COUNT or evaluation.get("pair_count") != FORMAL_PAIR_COUNT:
        raise ValueError("GPT-OSS final evaluation must contain exactly 2048 outcomes")
    positions = _positions(manifest)
    batch_rows = evaluation.get("judge_batches")
    if not isinstance(batch_rows, list):
        raise ValueError("GPT-OSS judge_batches must be a list")
    batches = {}
    for batch in batch_rows:
        batch_id = batch.get("batch_id") if isinstance(batch, dict) else None
        batch_cost = batch.get("generation_gpu_hours") if isinstance(batch, dict) else None
        if (
            not isinstance(batch_id, str) or not batch_id or batch_id in batches
            or not isinstance(batch.get("pair_ids"), list) or not batch["pair_ids"]
            or any(not isinstance(pair_id, str) for pair_id in batch["pair_ids"])
            or isinstance(batch_cost, bool) or not isinstance(batch_cost, (int, float))
            or not math.isfinite(batch_cost) or batch_cost <= 0 or batch.get("cost_rule") != COST_RULE
        ):
            raise ValueError("GPT-OSS judge batch identity, coverage, or measured cost is invalid")
        batches[batch_id] = batch
    generation_by_batch = {batch_id: 0.0 for batch_id in batches}
    members_by_batch = {batch_id: [] for batch_id in batches}
    costs = evaluation["judge_costs"]
    load_cost = _nonnegative_number(costs.get("model_load_gpu_hours"), "Judge load GPU hours")
    unload_cost = _nonnegative_number(costs.get("model_unload_gpu_hours"), "Judge unload GPU hours")
    reported_generation = _nonnegative_number(costs.get("generation_gpu_hours"), "Judge generation GPU hours")
    reported_fixed = _nonnegative_number(costs.get("fixed_gpu_hours"), "Judge fixed GPU hours")
    reported_total = _nonnegative_number(costs.get("total_gpu_hours"), "Judge total GPU hours")
    measured_total = _nonnegative_number(
        evaluation.get("measured_final_judging_gpu_hours"), "Measured final judging GPU hours",
    )
    _nonnegative_number(costs.get("tokenizer_load_seconds"), "Judge tokenizer load seconds")
    tokenizer_gpu_hours = _nonnegative_number(
        costs.get("tokenizer_gpu_hours"), "Judge tokenizer GPU hours",
    )
    if tokenizer_gpu_hours != 0.0:
        raise ValueError("Judge tokenizer GPU hours must remain the protocol-fixed 0.0")
    fixed_cost = load_cost + unload_cost
    fixed_share = fixed_cost / FORMAL_PAIR_COUNT
    reported_fixed_share = _nonnegative_number(
        costs.get("fixed_cost_per_outcome"), "Judge fixed cost per outcome",
    )
    if not math.isclose(reported_fixed_share, fixed_share, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("Judge fixed cost per outcome does not equal the recomputed fixed share")
    for outcome, entry, pair in zip(outcomes, manifest["pairs"], pairs):
        if (
            outcome.get("pair_id") != entry["pair_id"] or outcome.get("content_id") != entry["content_id"]
            or outcome.get("pair_sha256") != entry["pair_sha256"] or outcome.get("position") != positions[entry["pair_id"]]
        ):
            raise ValueError("GPT-OSS outcome pair/content/position coverage mismatch")
        pair_id = entry["pair_id"]
        trained_text = response_rows["Trained responses"][pair_id]
        base_text = response_rows["Base responses"][pair_id]
        prompt_tokens = _judge_prompt_token_count(
            pinned_tokenizer, pair, trained_text, base_text, manifest["task"], positions[pair_id],
        )
        trained_tokens = _token_count(pinned_tokenizer, trained_text)
        base_tokens = _token_count(pinned_tokenizer, base_text)
        expected_oversized = (
            prompt_tokens > manifest["prompt_token_budget"]
            or trained_tokens > MAX_TOKENS or base_tokens > MAX_TOKENS
        )
        if (
            outcome.get("prompt_tokens") != prompt_tokens
            or outcome.get("trained_response_tokens") != trained_tokens
            or outcome.get("base_response_tokens") != base_tokens
            or outcome.get("oversized") is not expected_oversized
        ):
            raise ValueError("GPT-OSS full-prompt/response token counts or Oversized flag do not recompute")
        status = outcome.get("status")
        if (status == "oversized") is not expected_oversized:
            raise ValueError("GPT-OSS status does not match the recomputed Oversized decision")
        raw = outcome.get("raw_output")
        if status in {"valid", "invalid"}:
            if not isinstance(raw, str) or outcome.get("raw_output_sha256") != _text_hash(raw):
                raise ValueError("GPT-OSS judged raw output or hash does not recompute")
        elif raw is not None or outcome.get("raw_output_sha256") is not None:
            raise ValueError("GPT-OSS Oversized outcome must not contain judge output")
        if outcome.get("invalid") is not (status == "invalid") or outcome.get("oversized") is not (status == "oversized"):
            raise ValueError("GPT-OSS outcome status flags are inconsistent")
        expected_won = False
        if status == "valid":
            displayed = parse_raw_choice(raw)
            canonical = choice_to_canonical(displayed, outcome["position"])
            expected_won = canonical == "A"
            if (
                outcome.get("displayed_choice") != displayed or outcome.get("canonical_choice") != canonical
                or outcome.get("judge_call_count") != 1 or not outcome.get("judge_called")
                or outcome.get("verdict") != ("trained_win" if expected_won else "trained_loss")
            ):
                raise ValueError("GPT-OSS valid verdict/position/call count mismatch")
        elif status == "invalid":
            try:
                parse_raw_choice(raw)
            except ValueError:
                pass
            else:
                raise ValueError("GPT-OSS Invalid output must actually fail the frozen parser")
            if outcome.get("verdict") != "Invalid" or outcome.get("judge_call_count") != 1 or not outcome.get("judge_called"):
                raise ValueError("GPT-OSS Invalid must be a single judged trained loss without retry")
        elif status == "oversized":
            if outcome.get("verdict") != "Oversized" or outcome.get("judge_call_count") != 0 or outcome.get("judge_called") or outcome.get("generation_judging_cost") != 0:
                raise ValueError("GPT-OSS Oversized must skip the judge and count as trained loss")
        else:
            raise ValueError("Unknown GPT-OSS outcome status")
        if outcome.get("trained_won") is not expected_won or outcome.get("outcome") != (1 if expected_won else 0):
            raise ValueError("GPT-OSS trained_won/outcome does not recompute")
        batch_id = outcome.get("batch_id")
        generation_cost = _nonnegative_number(
            outcome.get("generation_judging_cost"), "Per-outcome generation judging GPU hours",
        )
        if status == "oversized":
            if batch_id is not None:
                raise ValueError("Oversized outcome must not reference a judge batch")
        else:
            if batch_id not in batches or generation_cost <= 0:
                raise ValueError("Judged outcome lacks positive measured generation cost")
            batch = batches[batch_id]
            expected_generation_cost = batch["generation_gpu_hours"] / len(batch["pair_ids"])
            if not math.isclose(generation_cost, expected_generation_cost, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError("GPT-OSS judge batch cost is not equally shared across its outcomes")
            generation_by_batch[batch_id] += generation_cost
            members_by_batch[batch_id].append(outcome["pair_id"])
        expected_cost = generation_cost + fixed_share
        outcome_fixed = _nonnegative_number(
            outcome.get("fixed_judging_cost"), "Per-outcome fixed judging GPU hours",
        )
        outcome_cost = _nonnegative_number(outcome.get("judging_cost"), "Per-outcome judging GPU hours")
        if (
            not math.isclose(outcome_fixed, fixed_share, rel_tol=1e-9, abs_tol=1e-12)
            or not math.isclose(outcome_cost, expected_cost, rel_tol=1e-9, abs_tol=1e-12)
        ):
            raise ValueError("GPT-OSS per-outcome judging cost does not recompute")
    for batch_id, batch in batches.items():
        if batch["pair_ids"] != members_by_batch[batch_id]:
            raise ValueError("GPT-OSS judge batch pair membership does not match its outcomes")
        if not math.isclose(generation_by_batch[batch_id], batch["generation_gpu_hours"], rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("GPT-OSS judge batch cost allocation does not reconcile")
    generation_total = math.fsum(batch["generation_gpu_hours"] for batch in batches.values())
    total_cost = fixed_cost + generation_total
    outcome_total = math.fsum(outcome["judging_cost"] for outcome in outcomes)
    win_rate = math.fsum(outcome["outcome"] for outcome in outcomes) / FORMAL_PAIR_COUNT
    if (
        not math.isclose(reported_generation, generation_total, rel_tol=1e-9, abs_tol=1e-12)
        or not math.isclose(reported_fixed, fixed_cost, rel_tol=1e-9, abs_tol=1e-12)
        or not math.isclose(reported_total, total_cost, rel_tol=1e-9, abs_tol=1e-12)
        or not math.isclose(measured_total, total_cost, rel_tol=1e-9, abs_tol=1e-12)
        or not math.isclose(measured_total, outcome_total, rel_tol=1e-9, abs_tol=1e-9)
        or not math.isclose(outcome_total, total_cost, rel_tol=1e-9, abs_tol=1e-9)
        or not math.isclose(evaluation["win_rate"], win_rate, rel_tol=1e-9, abs_tol=1e-12)
        or evaluation.get("valid_count") != sum(outcome["status"] == "valid" for outcome in outcomes)
        or evaluation.get("invalid_count") != sum(outcome["status"] == "invalid" for outcome in outcomes)
        or evaluation.get("oversized_count") != sum(outcome["status"] == "oversized" for outcome in outcomes)
    ):
        raise ValueError("GPT-OSS final win rate, counts, or total judging cost does not recompute")


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--config", required=True)
    freeze.add_argument("--output")
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--config", required=True)
    generate = subparsers.add_parser("generate")
    generate.add_argument("--config", required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        result = freeze_evaluation_manifest(args.config, args.output)
    elif args.command == "generate":
        from .formal_response_generation import generate_formal_responses

        result = generate_formal_responses(args.config)
    else:
        result = run_gpt_oss_evaluation(args.config)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
