"""Real vLLM response generation for the independent formal evaluation.

The default engine materializes the shared base -> SFT initialization through
``model_loading.load_sft_with_dpo_lora`` with its DPO adapter disabled. Trained
requests then add the trained DPO LoRA; base requests use that same SFT engine
without a DPO LoRA. Synthetic tests inject engine/tokenizer factories instead.
"""

from __future__ import annotations

import copy
import gc
import math
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from .formal_gpt_oss_evaluation import (
    FORMAL_PAIR_COUNT,
    FULL_REVISION,
    PROTOCOL,
    RESPONSE_GENERATION_SEED,
    _canonical_hash,
    _cost,
    _directory_reference,
    _file_reference,
    _load_manifest,
    _load_responses,
    _nonnegative_number,
    _read_file_reference,
    _validate_directory_reference,
)
from .io_utils import read_json, read_jsonl, sha256_file, write_json, write_jsonl

RESPONSE_BATCH_SIZE = 32
RESPONSE_MAX_MODEL_LEN = 8192
RESPONSE_MAX_PROMPT_TOKENS = 6144
RESPONSE_SAMPLING = {
    "seed": RESPONSE_GENERATION_SEED,
    "min_tokens": 10,
    "max_tokens": 2048,
    "temperature": 1.0,
    "repetition_penalty": 1.1,
    "top_p": 0.9,
    "top_k": 50,
    "stop": ["<|im_end|>"],
    "stop_token_ids": "tokenizer_eos_token_id_when_available",
    "include_stop_str_in_output": False,
    "skip_special_tokens": True,
    "n": 1,
}
RESPONSE_PROMPT_RULE = {
    "apply_chat_template": {"tokenize": True, "add_generation_prompt": True},
    "max_model_len": RESPONSE_MAX_MODEL_LEN,
    "max_prompt_tokens": RESPONSE_MAX_PROMPT_TOKENS,
    "truncation_side": "left",
    "extraction": "completion.text.strip() after configured stop and special-token removal",
}
RESPONSE_PROTOCOL = {
    "sampling": RESPONSE_SAMPLING,
    "prompt": RESPONSE_PROMPT_RULE,
    "batch_size": RESPONSE_BATCH_SIZE,
}
TRAINED_ADAPTER_MODE = "shared_sft_plus_trained_dpo_lora"
BASE_ADAPTER_MODE = "same_shared_sft_with_dpo_adapter_disabled"


def response_protocol(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the complete response-generation rules frozen into the manifest."""
    config = config or {}
    protocol = copy.deepcopy(RESPONSE_PROTOCOL)
    protocol["batch_size"] = config.get("response_batch_size", RESPONSE_BATCH_SIZE)
    return protocol


def _validate_response_protocol(protocol: Any) -> None:
    expected = response_protocol({"response_batch_size": protocol.get("batch_size") if isinstance(protocol, dict) else None})
    if protocol != expected or type(protocol.get("batch_size")) is not int or protocol["batch_size"] <= 0:
        raise ValueError("Manifest response-generation sampling, prompt, stop, extraction, or batch rules differ")


def _default_sampling_factory(**kwargs):
    from vllm import SamplingParams

    return SamplingParams(**kwargs)


def _default_tokenizer_factory(model: str, revision: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model, revision=revision)


class _VLLMResponseEngine:
    def __init__(self, engine: Any, sft_initialization: dict[str, str]):
        self.engine = engine
        self.sft_initialization = sft_initialization

    def generate(self, prompts, *, sampling_params, lora_request=None, use_tqdm=False):
        return self.engine.generate(
            prompts, sampling_params=sampling_params,
            lora_request=lora_request, use_tqdm=use_tqdm,
        )


SFT_INITIALIZATION_BUILD_PROTOCOL = {
    "version": 1,
    "loader": "load_sft_with_dpo_lora",
    "adapter_state": "disabled_while_merging_shared_sft",
    "save_method": "merged_16bit",
    "max_seq_length": RESPONSE_MAX_MODEL_LEN,
    "tokenizer_saved": True,
}
SFT_INITIALIZATION_ATTESTATION_TYPE = "formal_shared_sft_initialization"


def _shared_sft_initialization_path(kwargs: dict[str, Any]) -> Path:
    return Path(kwargs["work_dir"]).resolve() / (
        "shared_sft_" + _canonical_hash({
            "base_model": kwargs["base_model"], "sft_adapter": kwargs["sft_adapter"],
        })[:16]
    )


def _initialization_attestation_path(destination: Path) -> Path:
    return destination.with_name(destination.name + ".attestation.json")


def _initialization_attestation(
    kwargs: dict[str, Any], destination: Path, initialization_hash: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "artifact_type": SFT_INITIALIZATION_ATTESTATION_TYPE,
        "build_protocol": copy.deepcopy(SFT_INITIALIZATION_BUILD_PROTOCOL),
        "base_model": copy.deepcopy(kwargs["base_model"]),
        "sft_adapter": copy.deepcopy(kwargs["sft_adapter"]),
        "shared_sft_metadata": copy.deepcopy(kwargs["shared_sft_metadata"]),
        "initialization": {"path": str(destination.resolve()), "sha256": initialization_hash},
    }


def _validate_shared_sft_initialization(
    destination: Path, kwargs: dict[str, Any],
) -> dict[str, str]:
    attestation_path = _initialization_attestation_path(destination)
    if not destination.is_dir() or not attestation_path.is_file():
        raise ValueError("SFT initialization or its attestation is missing or partial")
    _validate_base_model(kwargs["base_model"])
    _validate_directory_reference(kwargs["sft_adapter"], "Cached response SFT adapter")
    _read_file_reference(kwargs["shared_sft_metadata"], "Cached response SFT metadata")
    initialization = _directory_reference(destination)
    expected = _initialization_attestation(kwargs, destination, initialization["sha256"])
    if read_json(attestation_path) != expected:
        raise ValueError("SFT initialization attestation does not match its complete recomputed lineage")
    return initialization


def _materialize_shared_sft(kwargs: dict[str, Any]) -> dict[str, str]:
    """Atomically materialize and attest the shared SFT initialization."""
    destination = _shared_sft_initialization_path(kwargs)
    attestation_path = _initialization_attestation_path(destination)
    if destination.exists() or attestation_path.exists():
        return _validate_shared_sft_initialization(destination, kwargs)

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=destination.name + ".tmp-", dir=destination.parent))
    temporary_attestation = None
    try:
        # These are the same original model-load classes used by Soft DPO. The
        # fresh LoRA is only a vehicle for disable_adapter(); it is never trained
        # or included in the materialized shared SFT initialization.
        from tuning.training.config_training import LoraConfig, ModelLoadConfig
        from .model_loading import load_sft_with_dpo_lora

        config = {
            "shared_sft_adapter": kwargs["sft_adapter"]["path"],
            "shared_sft_metadata": kwargs["shared_sft_metadata"]["path"],
            "base_model_path": kwargs["base_model"]["path"],
            "base_model_revision": kwargs["base_model"]["revision"],
        }
        model, tokenizer, _ = load_sft_with_dpo_lora(
            config,
            ModelLoadConfig(max_seq_length=RESPONSE_MAX_MODEL_LEN),
            LoraConfig(random_state=RESPONSE_GENERATION_SEED),
        )
        with model.disable_adapter():
            model.save_pretrained_merged(str(temporary), tokenizer, save_method="merged_16bit")
        tokenizer.save_pretrained(str(temporary))
        del model, tokenizer
        gc.collect()
        initialization_hash = _directory_reference(temporary)["sha256"]
        attestation = _initialization_attestation(kwargs, destination, initialization_hash)
        with tempfile.NamedTemporaryFile(
            prefix=destination.name + ".attestation-", suffix=".tmp",
            dir=destination.parent, delete=False,
        ) as handle:
            temporary_attestation = Path(handle.name)
        write_json(temporary_attestation, attestation)
        temporary.rename(destination)
        temporary_attestation.rename(attestation_path)
        return _validate_shared_sft_initialization(destination, kwargs)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)
        if temporary_attestation is not None and temporary_attestation.exists():
            temporary_attestation.unlink()


def _default_response_engine_factory(**kwargs):
    from vllm import LLM

    initialization = _materialize_shared_sft(kwargs)
    engine = LLM(
        model=initialization["path"], tokenizer=initialization["path"],
        max_model_len=RESPONSE_MAX_MODEL_LEN,
        max_num_seqs=kwargs["batch_size"],
        tensor_parallel_size=kwargs["tensor_parallel_size"],
        gpu_memory_utilization=kwargs["gpu_memory_utilization"],
        enforce_eager=kwargs["enforce_eager"],
        enable_lora=kwargs["side"] == "trained",
    )
    return _VLLMResponseEngine(engine, initialization)


def _default_lora_request_factory(path: str):
    from vllm.lora.request import LoRARequest

    return LoRARequest("formal_trained_dpo", 1, path)


def _validate_identity(evidence: dict[str, Any]) -> None:
    for field in ("run_id", "task", "model", "budget_id", "method"):
        if not isinstance(evidence.get(field), str) or not evidence[field]:
            raise ValueError(f"Response generation lacks {field}")
    if type(evidence.get("matrix_seed")) is not int:
        raise ValueError("Response generation matrix_seed must be an integer")


def _validate_base_model(base_model: Any) -> None:
    if (
        not isinstance(base_model, dict) or set(base_model) != {"path", "revision"}
        or not isinstance(base_model.get("path"), str)
        or not isinstance(base_model.get("revision"), str)
        or not FULL_REVISION.fullmatch(base_model["revision"])
    ):
        raise ValueError("Response generation requires a base path and full revision")
    path = Path(base_model["path"])
    if not path.is_absolute() or path.resolve() != path:
        raise ValueError("Response generation base path must be absolute and resolved")


def _validate_provenance(evidence: dict[str, Any], *, trained: bool) -> None:
    base_model = evidence.get("base_model")
    _validate_base_model(base_model)
    base_path = Path(base_model["path"])
    revision = base_model["revision"]
    sft_adapter = evidence.get("sft_adapter")
    _validate_directory_reference(sft_adapter, "Response generation SFT adapter")
    _validate_directory_reference(evidence.get("sft_initialization"), "Response generation SFT initialization")
    metadata = _read_file_reference(evidence.get("shared_sft_metadata"), "Response generation SFT metadata")
    metrics = _read_file_reference(evidence.get("training_metrics"), "Response generation training metrics")
    if (
        metadata.get("base_model_revision") != revision
        or metrics.get("base_model_revision") != revision
        or Path(metadata.get("base_model_path", "")).resolve() != base_path
        or Path(metrics.get("base_model_path", "")).resolve() != base_path
    ):
        raise ValueError("Response base path/revision differs from training metrics or SFT metadata")
    if (
        Path(metadata.get("adapter_path", "")).resolve() != Path(sft_adapter["path"])
        or metadata.get("sft_adapter_sha256") != sft_adapter["sha256"]
        or Path(metrics.get("shared_sft_adapter", "")).resolve() != Path(sft_adapter["path"])
        or metrics.get("sft_adapter_sha256") != sft_adapter["sha256"]
    ):
        raise ValueError("Response SFT adapter differs from training metrics or SFT metadata")
    if trained:
        dpo_adapter = evidence.get("dpo_adapter")
        _validate_directory_reference(dpo_adapter, "Response generation DPO adapter")
        if metrics.get("dpo_adapter") != dpo_adapter:
            raise ValueError("Trained response DPO adapter differs from training metrics")
        if evidence.get("adapter_mode") != TRAINED_ADAPTER_MODE:
            raise ValueError("Trained response generation must enable the trained DPO adapter")
    else:
        if evidence.get("dpo_adapter") is not None or evidence.get("adapter_mode") != BASE_ADAPTER_MODE:
            raise ValueError("Base response generation must use shared SFT with the DPO adapter disabled")


def validate_response_generation(
    evidence: dict[str, Any], *, side: str, manifest: dict[str, Any] | None = None,
) -> None:
    """Reauthenticate one trained/base response file and its measured evidence."""
    if side not in {"trained", "base"}:
        raise ValueError("Response generation side must be trained or base")
    if (
        evidence.get("schema_version") != 1 or evidence.get("protocol") != PROTOCOL
        or evidence.get("artifact_type") != "formal_response_generation"
        or evidence.get("status") != "completed" or evidence.get("execution_mode") != "online"
        or evidence.get("side") != side or evidence.get("cost_unit") != "gpu_hour"
    ):
        raise ValueError("Invalid formal response-generation evidence schema")
    _validate_identity(evidence)
    referenced_manifest = _read_file_reference(
        evidence.get("evaluation_manifest"), "Response generation evaluation manifest",
    )
    if manifest is None:
        manifest, _ = _load_manifest(evidence.get("evaluation_manifest"))
    elif referenced_manifest != manifest:
        raise ValueError("Response generation manifest reference differs from the formal manifest")
    pair_ids = [entry["pair_id"] for entry in manifest["pairs"]]
    responses = evidence.get("responses")
    response_path = Path(responses["path"])
    if not response_path.is_absolute() or response_path.resolve() != response_path or sha256_file(response_path) != responses.get("sha256"):
        raise ValueError("Response generation response path/hash does not match")
    rows = list(read_jsonl(response_path))
    loaded = _load_responses(response_path, pair_ids, f"{side.title()} responses")
    if len(rows) != FORMAL_PAIR_COUNT or evidence.get("pair_count") != FORMAL_PAIR_COUNT:
        raise ValueError("Response generation must contain exactly 2048 rows")
    if evidence.get("pair_ids_sha256") != _canonical_hash(pair_ids):
        raise ValueError("Response generation pair-ID hash does not recompute")
    protocol = manifest["response_generation"]
    _validate_response_protocol(protocol)
    if (
        evidence.get("seed") != RESPONSE_GENERATION_SEED
        or evidence.get("sampling") != protocol["sampling"]
        or evidence.get("prompt_rule") != protocol["prompt"]
        or evidence.get("batch_size") != protocol["batch_size"]
    ):
        raise ValueError("Response generation differs from the frozen sampling/prompt/batch protocol")
    _validate_provenance(evidence, trained=side == "trained")

    batches = evidence.get("generation_batches")
    if not isinstance(batches, list) or not batches:
        raise ValueError("Response generation requires measured generation batches")
    by_pair = {}
    generation_total = 0.0
    for batch in batches:
        batch_id = batch.get("batch_id")
        ids = batch.get("pair_ids")
        cost = _nonnegative_number(batch.get("generation_gpu_hours"), "Response batch generation GPU hours")
        if (
            not isinstance(batch_id, str) or not batch_id or not isinstance(ids, list) or not ids
            or cost <= 0 or any(pair_id in by_pair for pair_id in ids)
        ):
            raise ValueError("Response generation batch coverage or cost is invalid")
        generation_total += cost
        for pair_id in ids:
            by_pair[pair_id] = batch_id
    if set(by_pair) != set(pair_ids):
        raise ValueError("Response generation batches must cover every pair exactly once")
    for row in rows:
        pair_id = row["pair_id"]
        if (
            row.get("batch_id") != by_pair.get(pair_id)
            or type(row.get("original_prompt_tokens")) is not int
            or type(row.get("prompt_tokens")) is not int
            or type(row.get("output_tokens")) is not int
            or row["original_prompt_tokens"] < 0 or row["prompt_tokens"] < 0
            or row["original_prompt_tokens"] < row["prompt_tokens"]
            or row["prompt_tokens"] > RESPONSE_MAX_PROMPT_TOKENS
            or row["output_tokens"] < 0
        ):
            raise ValueError("Response row prompt/output/batch evidence is invalid")
        if row["response"] != loaded[pair_id]:
            raise ValueError("Response row text does not match its loaded response")
    costs = evidence.get("generation_costs")
    load = _nonnegative_number(costs.get("model_load_gpu_hours"), "Response load GPU hours")
    unload = _nonnegative_number(costs.get("model_unload_gpu_hours"), "Response unload GPU hours")
    generation = _nonnegative_number(costs.get("generation_gpu_hours"), "Response generation GPU hours")
    total = _nonnegative_number(costs.get("total_gpu_hours"), "Response total GPU hours")
    if (
        not math.isclose(generation, generation_total, rel_tol=1e-9, abs_tol=1e-12)
        or not math.isclose(total, load + unload + generation, rel_tol=1e-9, abs_tol=1e-12)
        or not math.isclose(evidence.get("measured_response_generation_gpu_hours"), total, rel_tol=1e-9, abs_tol=1e-12)
    ):
        raise ValueError("Response generation load/generation/unload costs do not reconcile")


def validate_response_generation_pair(
    trained: dict[str, Any], base: dict[str, Any], *, manifest: dict[str, Any],
) -> None:
    validate_response_generation(trained, side="trained", manifest=manifest)
    validate_response_generation(base, side="base", manifest=manifest)
    for field in (
        "run_id", "task", "model", "budget_id", "method", "matrix_seed",
        "evaluation_manifest", "base_model", "sft_adapter", "sft_initialization",
        "shared_sft_metadata", "training_metrics", "sampling", "prompt_rule", "batch_size",
    ):
        if trained.get(field) != base.get(field):
            raise ValueError(f"Trained/base response generation must share {field}")


def load_response_generation_pair(
    trained_reference: Any, base_reference: Any, *, manifest: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    trained = _read_file_reference(trained_reference, "Trained response generation evidence")
    base = _read_file_reference(base_reference, "Base response generation evidence")
    validate_response_generation_pair(trained, base, manifest=manifest)
    return trained, base


def _generate_side(
    config: dict[str, Any], manifest: dict[str, Any], pairs: list[dict[str, Any]], side: str,
    *, engine_factory, tokenizer_factory, sampling_factory, lora_request_factory, clock,
) -> dict[str, Any]:
    protocol = manifest["response_generation"]
    output_dir = Path(config["output_dir"]).resolve()
    side_dir = output_dir / side
    side_dir.mkdir(parents=True, exist_ok=True)
    gpu_count = config.get("tensor_parallel_size", 1)
    if type(gpu_count) is not int or gpu_count <= 0:
        raise ValueError("Response tensor_parallel_size must be a positive integer")
    tokenizer = tokenizer_factory(config["base_model"]["path"], config["base_model"]["revision"])
    load_started = clock()
    engine = engine_factory(
        side=side, base_model=copy.deepcopy(config["base_model"]),
        sft_adapter=copy.deepcopy(config["sft_adapter"]),
        dpo_adapter=copy.deepcopy(config["dpo_adapter"]) if side == "trained" else None,
        shared_sft_metadata=copy.deepcopy(config["shared_sft_metadata"]),
        work_dir=str(output_dir), batch_size=protocol["batch_size"],
        tensor_parallel_size=gpu_count,
        gpu_memory_utilization=float(config.get("gpu_memory_utilization", 0.85)),
        enforce_eager=bool(config.get("enforce_eager", True)),
    )
    initialization = _directory_reference(getattr(engine, "sft_initialization")["path"])
    if initialization != getattr(engine, "sft_initialization"):
        raise ValueError("Engine SFT initialization hash is not authentic")
    load_cost = _cost(clock() - load_started, gpu_count, "Response engine load")

    sampling_kwargs = copy.deepcopy(protocol["sampling"])
    sampling_kwargs.pop("stop_token_ids")
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id is not None:
        sampling_kwargs["stop_token_ids"] = [eos_token_id]
    sampling = sampling_factory(**sampling_kwargs)
    lora_request = lora_request_factory(config["dpo_adapter"]["path"]) if side == "trained" else None
    response_rows = []
    batches = []
    pair_ids = [entry["pair_id"] for entry in manifest["pairs"]]
    for start in range(0, len(pairs), protocol["batch_size"]):
        batch = pairs[start:start + protocol["batch_size"]]
        prompts = []
        prompt_evidence = []
        for pair in batch:
            ids = list(tokenizer.apply_chat_template(
                pair["prompt"], tokenize=True, add_generation_prompt=True,
            ))
            original_count = len(ids)
            ids = ids[-protocol["prompt"]["max_prompt_tokens"]:]
            prompts.append({"prompt_token_ids": ids})
            prompt_evidence.append((original_count, len(ids)))
        batch_id = f"{side}-response-batch-{start // protocol['batch_size']:06d}"
        started = clock()
        outputs = engine.generate(
            prompts, sampling_params=sampling, lora_request=lora_request, use_tqdm=False,
        )
        batch_cost = _cost(clock() - started, gpu_count, "Response generation")
        if len(outputs) != len(batch) or batch_cost <= 0:
            raise RuntimeError("Response engine returned invalid count or nonpositive generation cost")
        batches.append({
            "batch_id": batch_id, "pair_ids": [pair["pair_id"] for pair in batch],
            "generation_gpu_hours": batch_cost,
        })
        for pair, output, (original_count, prompt_count) in zip(batch, outputs, prompt_evidence):
            if len(output.outputs) != 1:
                raise RuntimeError("Response generation must return exactly one completion per pair")
            completion = output.outputs[0]
            response_rows.append({
                "pair_id": pair["pair_id"], "response": completion.text.strip(),
                "original_prompt_tokens": original_count, "prompt_tokens": prompt_count,
                "output_tokens": len(completion.token_ids), "batch_id": batch_id,
            })
    unload_started = clock()
    del engine
    gc.collect()
    unload_cost = _cost(clock() - unload_started, gpu_count, "Response engine unload")
    generation_cost = math.fsum(batch["generation_gpu_hours"] for batch in batches)
    total_cost = load_cost + generation_cost + unload_cost
    response_path = side_dir / "responses.jsonl"
    write_jsonl(response_path, response_rows)
    identity = {
        field: config[field] for field in ("run_id", "task", "model", "budget_id", "method", "matrix_seed")
    }
    evidence = {
        **identity, "schema_version": 1, "protocol": PROTOCOL,
        "artifact_type": "formal_response_generation", "status": "completed",
        "execution_mode": "online", "side": side, "seed": RESPONSE_GENERATION_SEED,
        "evaluation_manifest": copy.deepcopy(config["evaluation_manifest"]),
        "pair_count": FORMAL_PAIR_COUNT, "pair_ids_sha256": _canonical_hash(pair_ids),
        "base_model": copy.deepcopy(config["base_model"]),
        "sft_adapter": copy.deepcopy(config["sft_adapter"]),
        "sft_initialization": initialization,
        "dpo_adapter": copy.deepcopy(config["dpo_adapter"]) if side == "trained" else None,
        "adapter_mode": TRAINED_ADAPTER_MODE if side == "trained" else BASE_ADAPTER_MODE,
        "shared_sft_metadata": copy.deepcopy(config["shared_sft_metadata"]),
        "training_metrics": copy.deepcopy(config["training_metrics"]),
        "sampling": copy.deepcopy(protocol["sampling"]),
        "prompt_rule": copy.deepcopy(protocol["prompt"]), "batch_size": protocol["batch_size"],
        "responses": _file_reference(response_path), "generation_batches": batches,
        "generation_costs": {
            "cost_unit": "gpu_hour", "model_load_gpu_hours": load_cost,
            "generation_gpu_hours": generation_cost, "model_unload_gpu_hours": unload_cost,
            "total_gpu_hours": total_cost,
        },
        "cost_unit": "gpu_hour", "measured_response_generation_gpu_hours": total_cost,
    }
    evidence_path = side_dir / "generation_evidence.json"
    write_json(evidence_path, evidence)
    return {"path": str(evidence_path.resolve()), "sha256": sha256_file(evidence_path)}


def generate_formal_responses(
    config_path: str | Path, *, engine_factory=None, tokenizer_factory=None,
    sampling_factory=None, lora_request_factory=None, clock=time.perf_counter,
) -> dict[str, Any]:
    """Generate both formal response files with real vLLM or injected fakes."""
    config = read_json(config_path)
    manifest, pairs = _load_manifest(config.get("evaluation_manifest"))
    _validate_identity(config)
    if config["task"] != manifest["task"]:
        raise ValueError("Response generation task differs from the manifest")
    _validate_base_model(config.get("base_model"))
    _validate_directory_reference(config.get("sft_adapter"), "Response SFT adapter")
    _validate_directory_reference(config.get("dpo_adapter"), "Response DPO adapter")
    engine_factory = engine_factory or _default_response_engine_factory
    tokenizer_factory = tokenizer_factory or _default_tokenizer_factory
    sampling_factory = sampling_factory or _default_sampling_factory
    lora_request_factory = lora_request_factory or _default_lora_request_factory
    references = {}
    for side in ("trained", "base"):
        reference = _generate_side(
            config, manifest, pairs, side,
            engine_factory=engine_factory, tokenizer_factory=tokenizer_factory,
            sampling_factory=sampling_factory, lora_request_factory=lora_request_factory, clock=clock,
        )
        references[side] = reference
    trained, base = load_response_generation_pair(
        references["trained"], references["base"], manifest=manifest,
    )
    costs = {
        "model_load_gpu_hours": math.fsum([
            trained["generation_costs"]["model_load_gpu_hours"], base["generation_costs"]["model_load_gpu_hours"],
        ]),
        "generation_gpu_hours": math.fsum([
            trained["generation_costs"]["generation_gpu_hours"], base["generation_costs"]["generation_gpu_hours"],
        ]),
        "model_unload_gpu_hours": math.fsum([
            trained["generation_costs"]["model_unload_gpu_hours"], base["generation_costs"]["model_unload_gpu_hours"],
        ]),
    }
    costs["total_gpu_hours"] = math.fsum(costs.values())
    result = {
        "schema_version": 1, "protocol": PROTOCOL, "status": "completed",
        "run_id": config["run_id"], "method": config["method"], "matrix_seed": config["matrix_seed"],
        "evaluation_manifest": copy.deepcopy(config["evaluation_manifest"]),
        "trained_response_generation": references["trained"],
        "base_response_generation": references["base"],
        "response_generation_costs": costs, "cost_unit": "gpu_hour",
    }
    output_path = Path(config["output_dir"]).resolve() / "response_generation_manifest.json"
    write_json(output_path, result)
    result["path"] = str(output_path)
    result["sha256"] = sha256_file(output_path)
    return result
