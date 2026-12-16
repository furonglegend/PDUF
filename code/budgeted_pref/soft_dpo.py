"""Soft-label DPO using the original Unsloth/TRL-compatible model stack.

Run on the server with both this package and the original repository on
PYTHONPATH. The reference is the shared SFT weights with the LoRA adapter
disabled; only LoRA parameters are trainable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .io_utils import read_json, read_jsonl, sha256_file, write_json
from .model_loading import directory_sha256
from .tensor_ops import dpo_logit, selected_response_logprobs, soft_preference_losses


class PreferenceDataset(Dataset):
    def __init__(self, pairs_path: str, labels_path: str):
        labels = {row["pair_id"]: float(row["training_label"]) for row in read_jsonl(labels_path)}
        self.rows = []
        for row in read_jsonl(pairs_path):
            pair_id = row["pair_id"]
            if pair_id not in labels:
                raise ValueError(f"Missing soft/hard label for {pair_id}")
            q = labels[pair_id]
            if not 0 <= q <= 1 or not math.isfinite(q):
                raise ValueError(f"Invalid preference probability for {pair_id}")
            self.rows.append((row, q))
        if set(labels) != {row["pair_id"] for row, _ in self.rows}:
            raise ValueError("Labels and candidate pairs must contain identical pair IDs")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class TokenizedPairDataset(Dataset):
    def __init__(self, pairs: PreferenceDataset, tokenizer, max_length: int):
        self.examples = []
        for pair, q in pairs:
            encoded = encode_pair(pair, tokenizer, max_length)
            encoded.update({"pair_id": pair["pair_id"], "q": q})
            self.examples.append(encoded)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def encode_pair(pair: dict[str, Any], tokenizer, max_length: int) -> dict[str, Any]:
    prompt_text = tokenizer.apply_chat_template(pair["prompt"], tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    if len(prompt_ids) >= max_length:
        raise ValueError(f"Prompt exceeds max_length={max_length} for {pair['pair_id']}")
    assistant_probe = tokenizer.apply_chat_template([{"role": "assistant", "content": "__CONTENT__"}], tokenize=False, add_generation_prompt=False)
    assistant_header = assistant_probe.split("__CONTENT__")[0]
    encoded = {}
    for key, field in (("a", "response_a"), ("b", "response_b")):
        response_text = tokenizer.apply_chat_template(
            [{"role": "assistant", "content": pair[field]}], tokenize=False, add_generation_prompt=False
        )
        if not response_text.startswith(assistant_header):
            raise ValueError("Could not identify assistant header in chat template")
        response_text = response_text[len(assistant_header):]
        ids = tokenizer(prompt_text + response_text, add_special_tokens=False)["input_ids"][:max_length]
        if ids[:len(prompt_ids)] != prompt_ids:
            raise ValueError("Prompt tokenization is not a prefix of full-sequence tokenization")
        labels = [-100] * len(prompt_ids) + ids[len(prompt_ids):]
        if len(labels) == len(prompt_ids):
            raise ValueError(f"No response tokens remain after truncation for {pair['pair_id']}")
        encoded[f"{key}_input_ids"] = ids
        encoded[f"{key}_labels"] = labels
    return encoded


def collate_examples(examples: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
    output: dict[str, Any] = {"pair_id": [e["pair_id"] for e in examples], "q": torch.tensor([e["q"] for e in examples], dtype=torch.float32)}
    for side in ("a", "b"):
        maximum = max(len(e[f"{side}_input_ids"]) for e in examples)
        input_ids, labels, attention = [], [], []
        for example in examples:
            ids = example[f"{side}_input_ids"]
            labs = example[f"{side}_labels"]
            padding = maximum - len(ids)
            input_ids.append(ids + [pad_token_id] * padding)
            labels.append(labs + [-100] * padding)
            attention.append([1] * len(ids) + [0] * padding)
        output[f"{side}_input_ids"] = torch.tensor(input_ids, dtype=torch.long)
        output[f"{side}_labels"] = torch.tensor(labels, dtype=torch.long)
        output[f"{side}_attention_mask"] = torch.tensor(attention, dtype=torch.long)
    return output


def policy_response_logprobs(model, batch, side: str, device) -> tuple[torch.Tensor, torch.Tensor]:
    input_ids = batch[f"{side}_input_ids"].to(device)
    labels = batch[f"{side}_labels"].to(device)
    response_mask = labels[:, 1:] != -100
    if not bool(response_mask.any(dim=1).all().item()):
        raise ValueError("Every sequence must contain at least one response token")
    length = input_ids.shape[1]
    position_range = torch.arange(length - 1, device=device)
    first_positions = torch.where(
        response_mask, position_range.unsqueeze(0), length - 1
    ).min(dim=1).values
    start = int(first_positions.min().item())
    keep = length - start
    positions = torch.arange(start, length, dtype=torch.long, device=device).unsqueeze(0).expand(input_ids.shape[0], -1)
    position_mask = torch.cat([
        response_mask[:, start:],
        torch.zeros((input_ids.shape[0], 1), dtype=torch.bool, device=device),
    ], dim=1)
    outputs = model(
        input_ids=input_ids,
        attention_mask=batch[f"{side}_attention_mask"].to(device),
        use_cache=False,
        logits_to_keep=keep,
    )
    return selected_response_logprobs(outputs.logits, input_ids, positions, position_mask)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _pair_ids_sha256(pair_ids: list[str]) -> str:
    """Hash the complete ordered pair-ID list, never the preference labels."""
    payload = json.dumps(pair_ids, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_training_evidence(
    candidate_pair_ids: list[str],
    epoch_pair_orders: list[list[str]],
    response_tokens_per_epoch: list[int],
) -> dict[str, Any]:
    """Create auditable evidence from the pair order actually observed by the loop."""
    if not candidate_pair_ids or not epoch_pair_orders:
        raise ValueError("Soft DPO training evidence requires candidates and at least one epoch")
    if len(epoch_pair_orders) != len(response_tokens_per_epoch):
        raise ValueError("Soft DPO epoch order and response-token evidence lengths differ")
    if any(sorted(order) != sorted(candidate_pair_ids) for order in epoch_pair_orders):
        raise ValueError("Soft DPO epoch pair order does not cover the complete candidate manifest")
    if any(isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0 for tokens in response_tokens_per_epoch):
        raise ValueError("Soft DPO per-epoch response tokens must be nonnegative integers")
    return {
        "candidate_pair_ids_sha256": _pair_ids_sha256(candidate_pair_ids),
        "epoch_pair_order_sha256": [_pair_ids_sha256(order) for order in epoch_pair_orders],
        "training_response_tokens_per_epoch": list(response_tokens_per_epoch),
        "pair_id_hash_rule": "sha256(utf8(json_array_of_ordered_pair_ids)); labels_sha256 is separate",
    }


def write_training_pair_manifests(
    output_dir: str | Path,
    candidate_pair_ids: list[str],
    epoch_pair_orders: list[list[str]],
    response_tokens_per_epoch: list[int],
    run_identity: dict[str, Any] | None = None,
) -> dict[str, dict[str, str]]:
    """Persist the minimum pair-level evidence needed to recompute DPO hashes."""
    evidence = build_training_evidence(
        candidate_pair_ids, epoch_pair_orders, response_tokens_per_epoch,
    )
    if len(set(candidate_pair_ids)) != len(candidate_pair_ids):
        raise ValueError("Soft DPO candidate pair IDs must be unique")
    output_dir = Path(output_dir)
    identity = dict(run_identity or {})
    candidate_path = output_dir / "candidate_pair_manifest.json"
    candidate = {
        **identity,
        "schema_version": 1,
        "status": "completed",
        "manifest_type": "soft_dpo_candidate_pair_ids",
        "candidate_pair_ids": list(candidate_pair_ids),
        "candidate_pair_ids_sha256": evidence["candidate_pair_ids_sha256"],
        "pair_id_hash_rule": evidence["pair_id_hash_rule"],
    }
    write_json(candidate_path, candidate)
    epoch_path = output_dir / "epoch_pair_order_manifest.json"
    epochs = {
        **identity,
        "schema_version": 1,
        "status": "completed",
        "manifest_type": "soft_dpo_epoch_pair_orders",
        "candidate_pair_ids_sha256": evidence["candidate_pair_ids_sha256"],
        "pair_id_hash_rule": evidence["pair_id_hash_rule"],
        "epochs": [
            {
                "epoch": index,
                "pair_ids": list(order),
                "epoch_pair_order_sha256": evidence["epoch_pair_order_sha256"][index - 1],
                "training_response_tokens": response_tokens_per_epoch[index - 1],
            }
            for index, order in enumerate(epoch_pair_orders, 1)
        ],
        "epoch_pair_order_sha256": evidence["epoch_pair_order_sha256"],
        "training_response_tokens_per_epoch": list(response_tokens_per_epoch),
    }
    write_json(epoch_path, epochs)
    return {
        "candidate_pair_manifest": {
            "path": str(candidate_path.resolve()), "sha256": sha256_file(candidate_path),
        },
        "epoch_pair_order_manifest": {
            "path": str(epoch_path.resolve()), "sha256": sha256_file(epoch_path),
        },
    }


def train_soft_dpo(config_path: str | Path) -> dict[str, Any]:
    config = read_json(config_path)
    if float(config["beta"]) != 0.1:
        raise ValueError("Reproduction config must explicitly set beta=0.1")
    if not config.get("shared_sft_checkpoint") and not config.get("shared_sft_adapter"):
        raise ValueError("shared_sft_checkpoint or shared_sft_adapter with immutable base fields is required")
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    gpu_count = config.get("gpu_count", 1)
    if not isinstance(gpu_count, int) or isinstance(gpu_count, bool) or gpu_count <= 0:
        raise ValueError("gpu_count must be a positive integer")
    set_seed(int(config["seed"]))

    # Imports are intentionally local: CPU tests never import Unsloth/TRL.
    from tuning.training.config_training import LoraConfig, ModelLoadConfig
    from tuning.utils.utils import chat_template_func
    from .model_loading import load_sft_with_dpo_lora

    load_started = time.perf_counter()
    model, tokenizer, model_provenance = load_sft_with_dpo_lora(
        config, ModelLoadConfig(max_seq_length=config["max_length"]),
        LoraConfig(random_state=config["seed"]),
    )
    load_seconds = time.perf_counter() - load_started
    model_path = model_provenance["model_path"]
    tokenizer = chat_template_func(tokenizer, config["model_name"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable or any("lora" not in name.lower() for name, p in model.named_parameters() if p.requires_grad):
        raise RuntimeError("Expected only LoRA parameters to require gradients")
    pairs = PreferenceDataset(config["pairs_path"], config["labels_path"])
    tokenized = TokenizedPairDataset(pairs, tokenizer, int(config["max_length"]))
    generator = torch.Generator().manual_seed(int(config["seed"]))
    loader = DataLoader(
        tokenized, batch_size=int(config["micro_batch_size"]), shuffle=True, generator=generator,
        collate_fn=lambda rows: collate_examples(rows, tokenizer.pad_token_id),
    )
    device = next(model.parameters()).device
    if config.get("optim", "adamw_8bit") != "adamw_8bit":
        raise ValueError("Soft DPO reproduction requires the original adamw_8bit optimizer")
    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(trainable, lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))
    from transformers import get_cosine_schedule_with_warmup
    steps_per_epoch = math.ceil(len(loader) / int(config["gradient_accumulation_steps"]))
    total_steps = steps_per_epoch * int(config["epochs"])
    warmup_steps = math.ceil(total_steps * float(config["warmup_ratio"]))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    accumulation = int(config["gradient_accumulation_steps"])
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    trained_tokens = 0
    seen_pairs = 0
    loss_sum = 0.0
    microbatch_count = 0
    update_count = 0
    candidate_pair_ids = [str(example["pair_id"]) for example in tokenized.examples]
    epoch_pair_orders: list[list[str]] = []
    response_tokens_per_epoch: list[int] = []
    model.train()
    for _epoch in range(int(config["epochs"])):
        epoch_pair_order: list[str] = []
        epoch_response_tokens = 0
        for step, batch in enumerate(loader):
            with torch.no_grad():
                if not hasattr(model, "disable_adapter"):
                    raise RuntimeError("PEFT disable_adapter is required for the frozen SFT reference")
                with model.disable_adapter():
                    ref_a, _ = policy_response_logprobs(model, batch, "a", device)
                    ref_b, _ = policy_response_logprobs(model, batch, "b", device)
            policy_a, tokens_a = policy_response_logprobs(model, batch, "a", device)
            policy_b, tokens_b = policy_response_logprobs(model, batch, "b", device)
            logits = dpo_logit(policy_a, policy_b, ref_a, ref_b, float(config["beta"]))
            losses = soft_preference_losses(logits, batch["q"].to(device))
            group_start = (step // accumulation) * accumulation
            group_size = min(accumulation, len(loader) - group_start)
            (losses.mean() / group_size).backward()
            batch_tokens = int((tokens_a + tokens_b).sum().item())
            trained_tokens += batch_tokens
            epoch_response_tokens += batch_tokens
            epoch_pair_order.extend(str(pair_id) for pair_id in batch["pair_id"])
            seen_pairs += len(batch["pair_id"])
            loss_sum += float(losses.detach().mean().cpu())
            microbatch_count += 1
            if (step + 1) % accumulation == 0 or step + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(trainable, float(config.get("max_grad_norm", 1.0)))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                update_count += 1
        epoch_pair_orders.append(epoch_pair_order)
        response_tokens_per_epoch.append(epoch_response_tokens)
    training_evidence = build_training_evidence(candidate_pair_ids, epoch_pair_orders, response_tokens_per_epoch)
    if sum(response_tokens_per_epoch) != trained_tokens:
        raise RuntimeError("Soft DPO per-epoch response tokens do not reconcile with the training total")
    elapsed = time.perf_counter() - started
    save_started = time.perf_counter()
    model.save_pretrained(output_dir / "adapter")
    tokenizer.save_pretrained(output_dir / "adapter")
    if config.get("save_merged", True):
        model.save_pretrained_merged(str(output_dir / "merged"), tokenizer, save_method="merged_16bit")
    save_seconds = time.perf_counter() - save_started
    matrix_method = config.get("matrix_method", config.get("method"))
    run_identity = {
        "run_id": config.get("run_id"), "task": config.get("task"),
        "model": config.get("model"), "budget_id": config.get("budget_id"),
        "seed": int(config["seed"]), "method": matrix_method,
    }
    manifest_references = write_training_pair_manifests(
        output_dir, candidate_pair_ids, epoch_pair_orders, response_tokens_per_epoch,
        run_identity=run_identity,
    )
    metrics = {
        "status": "completed", "method": "soft_label_dpo", "beta": float(config["beta"]),
        **run_identity, "method": "soft_label_dpo", "matrix_method": matrix_method,
        "active_dpo_lambda": config.get("active_dpo_lambda"),
        "candidate_pool_manifest": config.get("candidate_pool_manifest"),
        "shared_sft_manifest": config.get("shared_sft_manifest"),
        "shared_sft_metadata": config.get("shared_sft_metadata"),
        "shared_sft_checkpoint": config.get("shared_sft_checkpoint"),
        "model_path": model_path, "reference_mode": model_provenance["reference_mode"],
        "model_initialization": model_provenance,
        "shared_sft_adapter": model_provenance["shared_sft_adapter"],
        "base_model_path": model_provenance["base_model_path"],
        "base_model_revision": model_provenance["base_model_revision"],
        "sft_adapter_sha256": model_provenance["sft_adapter_sha256"],
        "dpo_adapter": {
            "path": str((output_dir / "adapter").resolve()),
            "sha256": directory_sha256(output_dir / "adapter"),
        },
        "seed": int(config["seed"]), "lora_random_state": int(config["seed"]), "gpu_count": gpu_count,
        "pair_forward_count": seen_pairs, "unique_pairs": len(tokenized), "updates": update_count,
        "training_tokens": trained_tokens, "training_response_tokens": trained_tokens,
        **training_evidence, **manifest_references,
        "mean_microbatch_loss": loss_sum / max(1, microbatch_count),
        "training_seconds": elapsed, "model_load_seconds": load_seconds, "checkpoint_save_seconds": save_seconds,
        "measured_training_gpu_hours": (elapsed + save_seconds) * gpu_count / 3600.0,
        "measured_model_load_gpu_hours": load_seconds * gpu_count / 3600.0,
        "cost_unit": "gpu_hour",
        "cost_method": "Measured training plus checkpoint-save seconds * gpu_count / 3600; model loading is separate.",
        "pairs_sha256": sha256_file(config["pairs_path"]), "labels_sha256": sha256_file(config["labels_path"]),
        "output_dir": str(output_dir),
    }
    write_json(output_dir / "training_config.json", config)
    write_json(output_dir / "training_metrics.json", metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(train_soft_dpo(args.config), indent=2))


if __name__ == "__main__":
    main()
