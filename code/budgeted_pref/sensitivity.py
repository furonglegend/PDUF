"""Per-pair DPO-logit gradients for trainable LoRA parameters."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .io_utils import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from .soft_dpo import TokenizedPairDataset, PreferenceDataset, collate_examples, policy_response_logprobs, set_seed
from .tensor_ops import dpo_logit, flat_gradient_norm, random_project_gradients


def _compact_parameter_names(names: list[str]) -> str:
    return f"first={names[:3]}, last={names[-3:]}"


def _policy_parameter_gradients(
    policy: torch.Tensor,
    named_trainable: list[tuple[str, torch.nn.Parameter]],
    checkpointing: bool,
) -> tuple[torch.Tensor, ...]:
    """Differentiate one response, including Unsloth's backward-only LoRA graph."""
    parameters = [parameter for _, parameter in named_trainable]
    if checkpointing:
        # Unsloth checkpoint recomputation accumulates LoRA gradients inside its
        # custom backward. The parameters are not inputs to the outer graph, so
        # autograd.grad(..., parameters) skips recomputation and returns None.
        for parameter in parameters:
            parameter.grad = None
        policy.sum().backward()
        values = tuple(parameter.grad for parameter in parameters)
    else:
        values = torch.autograd.grad(
            policy.sum(), parameters, retain_graph=False, allow_unused=True,
        )
    unused = [
        name for (name, _), gradient in zip(named_trainable, values) if gradient is None
    ]
    if unused:
        raise RuntimeError(
            f"LoRA parameters unused by sensitivity graph: {len(unused)}/{len(named_trainable)}; "
            f"{_compact_parameter_names(unused)}"
        )
    nonfinite = [
        name for (name, _), gradient in zip(named_trainable, values)
        if not bool(torch.isfinite(gradient).all())
    ]
    if nonfinite:
        raise RuntimeError(
            f"LoRA parameters with nonfinite sensitivity gradients: {len(nonfinite)}/{len(named_trainable)}; "
            f"{_compact_parameter_names(nonfinite)}"
        )
    return values


def extract_sensitivities(config_path: str | Path) -> dict:
    config = read_json(config_path)
    if float(config["beta"]) != 0.1:
        raise ValueError("Sensitivity extraction must explicitly use beta=0.1")
    mode = config.get("mode", "exact")
    if mode not in {"logit", "exact", "projected"}:
        raise ValueError("mode must be logit, exact, or projected")
    gpu_count = config.get("gpu_count", 1)
    if not isinstance(gpu_count, int) or isinstance(gpu_count, bool) or gpu_count <= 0:
        raise ValueError("gpu_count must be a positive integer")
    set_seed(int(config["seed"]))
    from tuning.training.config_training import LoraConfig, ModelLoadConfig
    from tuning.utils.utils import chat_template_func
    from .model_loading import load_sft_with_dpo_lora

    load_started = time.perf_counter()
    model, tokenizer, model_provenance = load_sft_with_dpo_lora(
        config, ModelLoadConfig(max_seq_length=config["max_length"]),
        LoraConfig(
            random_state=config["seed"],
            use_gradient_checkpointing=bool(config.get("use_gradient_checkpointing", False)),
        ),
    )
    load_seconds = time.perf_counter() - load_started
    model_path = model_provenance["model_path"]
    tokenizer = chat_template_func(tokenizer, config["model_name"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    named_trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not named_trainable or any("lora" not in name.lower() for name, _ in named_trainable):
        raise RuntimeError("Expected only trainable LoRA parameters")
    parameters = [p for _, p in named_trainable]
    parameter_ids = list(range(len(parameters)))
    # Sensitivity labels are not part of the gradient; a neutral q=0.5 is used
    # solely to satisfy the shared data reader without consuming real labels.
    neutral_path = Path(config["output_dir"]) / "neutral_labels.jsonl"
    pairs_path = Path(config["pairs_path"])
    write_jsonl(neutral_path, [{"pair_id": row["pair_id"], "training_label": 0.5} for row in read_jsonl(pairs_path)])
    dataset = TokenizedPairDataset(PreferenceDataset(str(pairs_path), str(neutral_path)), tokenizer, int(config["max_length"]))
    device = next(model.parameters()).device
    projection_dim = int(config.get("projection_dim", 128))
    records = []
    total_tokens = 0
    gradient_seconds = 0.0
    started = time.perf_counter()
    checkpointing = bool(config.get("use_gradient_checkpointing", False))
    if checkpointing:
        # Unsloth activates checkpointing only in training mode. The sensitivity
        # model has no optimizer updates; verify that this mode cannot introduce
        # dropout randomness before using it for exact per-pair derivatives.
        nonzero_dropout = [
            (name, float(module.p)) for name, module in model.named_modules()
            if isinstance(module, torch.nn.Dropout) and module.p != 0
        ]
        if nonzero_dropout:
            raise ValueError(f"Gradient-checkpointed sensitivity requires zero dropout; found {nonzero_dropout}")
        model.enable_input_require_grads()
        model.train()
    else:
        model.eval()
    for example in dataset:
        batch = collate_examples([example], tokenizer.pad_token_id)
        pair_started = time.perf_counter()
        for parameter in parameters:
            parameter.grad = None
        with torch.no_grad(), model.disable_adapter():
            ref_a, _ = policy_response_logprobs(model, batch, "a", device)
            ref_b, _ = policy_response_logprobs(model, batch, "b", device)
        exact_norm = None
        projection = None
        pair_gradient_seconds = 0.0
        beta = float(config["beta"])
        if mode == "logit":
            with torch.no_grad():
                policy_a, tokens_a = policy_response_logprobs(model, batch, "a", device)
                policy_b, tokens_b = policy_response_logprobs(model, batch, "b", device)
            logit = dpo_logit(policy_a, policy_b, ref_a, ref_b, beta)[0]
        else:
            # d logit = beta * (d policy_a - d policy_b). Backpropagating the
            # two response suffixes sequentially avoids retaining both graphs.
            policy_a, tokens_a = policy_response_logprobs(model, batch, "a", device)
            gradient_started = time.perf_counter()
            gradients_a = _policy_parameter_gradients(policy_a, named_trainable, checkpointing)
            gradients_a = tuple(gradient.detach().cpu() for gradient in gradients_a)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            pair_gradient_seconds += time.perf_counter() - gradient_started
            policy_a_value = policy_a.detach()
            del policy_a
            policy_b, tokens_b = policy_response_logprobs(model, batch, "b", device)
            gradient_started = time.perf_counter()
            gradients_b = _policy_parameter_gradients(policy_b, named_trainable, checkpointing)
            pair_gradient_seconds += time.perf_counter() - gradient_started
            policy_b_value = policy_b.detach()
            del policy_b
            logit = dpo_logit(policy_a_value, policy_b_value, ref_a, ref_b, beta)[0]
            gradient_started = time.perf_counter()
            gradients = [
                beta * (gradient_a.to(gradient_b.device) - gradient_b)
                for gradient_a, gradient_b in zip(gradients_a, gradients_b)
            ]
            del gradients_a, gradients_b
            exact_norm = float(flat_gradient_norm(gradients).cpu())
            if mode == "projected":
                projection = random_project_gradients(gradients, parameter_ids, projection_dim, int(config["projection_seed"]))
            pair_gradient_seconds += time.perf_counter() - gradient_started
        gradient_seconds += pair_gradient_seconds
        record = {
            "pair_id": example["pair_id"], "mode": mode, "exact_norm": exact_norm,
            "sensitivity": exact_norm, "dpo_logit": float(logit.detach().cpu()), "beta": float(config["beta"]),
            "response_tokens": int((tokens_a + tokens_b).sum().item()),
            "gradient_numel": sum(p.numel() for p in parameters) if mode != "logit" else 0,
            "gradient_elapsed_seconds": pair_gradient_seconds if mode != "logit" else 0.0,
            "elapsed_seconds": time.perf_counter() - pair_started,
        }
        if projection is not None:
            record["projection"] = [float(x) for x in projection.cpu()]
            record["projection_dim"] = projection_dim
            record["projection_seed"] = int(config["projection_seed"])
            record["sensitivity"] = float(projection.norm().cpu())
        total_tokens += record["response_tokens"]
        records.append(record)
    elapsed = time.perf_counter() - started
    output_dir = Path(config["output_dir"])
    records_path = output_dir / "sensitivities.jsonl"
    write_jsonl(records_path, records)
    summary = {
        "status": "completed", "mode": mode, "pair_count": len(records),
        "model_path": model_path, "reference_mode": model_provenance["reference_mode"],
        "model_initialization": model_provenance,
        "shared_sft_adapter": model_provenance["shared_sft_adapter"],
        "base_model_path": model_provenance["base_model_path"],
        "base_model_revision": model_provenance["base_model_revision"],
        "sft_adapter_sha256": model_provenance["sft_adapter_sha256"],
        "beta": float(config["beta"]), "seed": int(config["seed"]), "gpu_count": gpu_count,
        "max_length": int(config["max_length"]),
        "use_gradient_checkpointing": bool(config.get("use_gradient_checkpointing", False)),
        "projection_dim": projection_dim if mode == "projected" else None,
        "projection_seed": int(config["projection_seed"]) if mode == "projected" else None,
        "response_tokens": total_tokens, "elapsed_seconds": elapsed,
        "model_load_seconds": load_seconds, "gradient_seconds": gradient_seconds,
        "logit_seconds": elapsed - gradient_seconds,
        "measured_model_load_gpu_hours": load_seconds * gpu_count / 3600.0,
        "measured_logit_gpu_hours": (elapsed - gradient_seconds) * gpu_count / 3600.0,
        "measured_gradient_gpu_hours": gradient_seconds * gpu_count / 3600.0,
        "cost_unit": "gpu_hour", "pairs_sha256": sha256_file(pairs_path), "records_sha256": sha256_file(records_path),
        "cost_method": "Measured seconds * gpu_count / 3600; non-gradient extraction time is assigned to logit measurement; model loading is separate.",
        "note": "Logit mode never computes gradients. Random projection reduces stored gradient size, not gradient-computation cost.",
    }
    write_json(output_dir / "sensitivity_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(extract_sensitivities(args.config), indent=2))


if __name__ == "__main__":
    main()
