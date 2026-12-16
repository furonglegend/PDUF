"""Adapter-only SFT using the original repository's training semantics.

Heavy imports stay inside the server entrypoint so metadata tests run on CPU.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from .io_utils import read_json, sha256_file, write_json
from .model_loading import FULL_COMMIT, directory_sha256


def sft_training_tokens_per_epoch(trainer: Any) -> int:
    """Count actual post-tokenization nonpadding SFT tokens, excluding dynamic padding."""
    dataset = getattr(trainer, "train_dataset", None)
    if dataset is None or len(dataset) == 0:
        raise ValueError("SFT trainer has no tokenized training dataset for token accounting")
    total = 0
    for example in dataset:
        input_ids = example.get("input_ids")
        if input_ids is None or len(input_ids) == 0:
            raise ValueError("Tokenized SFT examples must contain nonempty input_ids")
        total += len(input_ids)
    return total


def _validate_base(config: dict[str, Any]) -> tuple[Path, str]:
    base_path = Path(config.get("base_model_path", "")).resolve()
    revision = config.get("base_model_revision")
    if (
        not base_path.is_dir() or not (base_path / "config.json").is_file()
        or not isinstance(revision, str) or not FULL_COMMIT.fullmatch(revision)
    ):
        raise ValueError("SFT requires a complete immutable base_model_path and full 40-character base_model_revision")
    return base_path, revision


def train_sft_adapter(config_path: str | Path) -> dict[str, Any]:
    """Run original SFT data/LoRA/Trainer flow, saving only adapter+tokenizer."""
    config = read_json(config_path)
    base_path, base_revision = _validate_base(config)
    gpu_count = config.get("gpu_count", 1)
    if not isinstance(gpu_count, int) or isinstance(gpu_count, bool) or gpu_count <= 0:
        raise ValueError("gpu_count must be a positive integer")

    # These are the original repository classes and functions, not replacement
    # dataset, optimizer, or trainer implementations.
    from tuning.training.config_training import (
        DatasetConfig, LoraConfig, ModelLoadConfig, SFTRunConfig, TrainingArgumentsConfig,
    )

    run_config = SFTRunConfig(
        model_name=config["model_name"],
        model_name_hf=str(base_path),
        dataset_config=DatasetConfig(
            dataset=config["dataset"], dataset_type="sft",
            train_size=int(config["train_size"]), data_dir=config["data_dir"],
        ),
        models_dir=config["models_dir"],
    )
    lora_config = LoraConfig(**config.get("lora", {}))
    model_load_config = ModelLoadConfig(**config.get("model_load", {}))
    training_args = TrainingArgumentsConfig(**config.get("training", {}))
    if not float(training_args.num_train_epochs).is_integer():
        raise ValueError("Adapter-only SFT token accounting requires integer num_train_epochs")

    import wandb
    with wandb.init(name=run_config.run_name, project=config.get("wandb_project", "tuning")):
        return _train_adapter_only(
            run_config, lora_config, model_load_config, training_args,
            base_path=base_path, base_revision=base_revision,
            gpu_count=gpu_count, results_csv=config.get("results_csv"),
        )


def _train_adapter_only(
    run_config: Any,
    lora_config: Any,
    model_load_config: Any,
    training_args: Any,
    *,
    base_path: Path,
    base_revision: str,
    gpu_count: int,
    results_csv: str | None,
) -> dict[str, Any]:
    from unsloth import is_bfloat16_supported
    from transformers import TrainingArguments
    from trl import SFTTrainer
    from tuning.data.train_dataset import get_train_dataset
    from tuning.training.common import load_lora_model, save_run_results
    from tuning.utils.utils import apply_chat_template, chat_template_func

    dataset = get_train_dataset(run_config.dataset_config)
    load_started = time.perf_counter()
    model, tokenizer = load_lora_model(str(base_path), model_load_config, lora_config)
    load_seconds = time.perf_counter() - load_started
    dataset = apply_chat_template(tokenizer, dataset, run_config.model_name)
    print(dataset)
    print(dataset["train"][0]["text"])

    trainer = SFTTrainer(
        model=model,
        tokenizer=chat_template_func(tokenizer, run_config.model_name),
        train_dataset=dataset["train"],
        dataset_text_field="text",
        max_seq_length=model_load_config.max_seq_length,
        dataset_num_proc=2,
        packing=False,
        args=TrainingArguments(
            output_dir=run_config.output_dir,
            save_strategy="steps",
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            average_tokens_across_devices=False,
            **training_args.trainer_kwargs(),
        ),
    )
    tokens_per_epoch = sft_training_tokens_per_epoch(trainer)
    epochs = int(training_args.num_train_epochs)
    train_started = time.perf_counter()
    trainer_stats = trainer.train()
    training_seconds = time.perf_counter() - train_started

    output_dir = Path(run_config.output_dir)
    adapter_dir = output_dir / "adapter"
    save_started = time.perf_counter()
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    save_seconds = time.perf_counter() - save_started
    adapter_hash = directory_sha256(adapter_dir)
    # Preserve the original training_config.json/results_summary.json outputs.
    save_run_results(trainer, trainer_stats, run_config, training_args, results_csv)

    training_tokens = tokens_per_epoch * epochs
    metadata = {
        "status": "completed",
        "checkpoint_type": "sft_adapter_only",
        "run_name": run_config.run_name,
        "output_dir": str(output_dir.resolve()),
        "adapter_path": str(adapter_dir.resolve()),
        "tokenizer_path": str(adapter_dir.resolve()),
        "sft_adapter_sha256": adapter_hash,
        "merged_checkpoint_written": False,
        "base_model_path": str(base_path),
        "base_model_revision": base_revision,
        "base_config_sha256": sha256_file(base_path / "config.json"),
        "dataset": run_config.dataset_config.dataset,
        "train_size": run_config.dataset_config.train_size,
        "training_examples_per_epoch": len(trainer.train_dataset),
        "training_tokens_per_epoch": tokens_per_epoch,
        "training_tokens": training_tokens,
        "training_token_method": "sum post-tokenization input_ids lengths per train_dataset example times completed epochs; dynamic padding excluded",
        "training_seconds": training_seconds,
        "model_load_seconds": load_seconds,
        "checkpoint_save_seconds": save_seconds,
        "gpu_count": gpu_count,
        "measured_training_gpu_hours": (training_seconds + save_seconds) * gpu_count / 3600.0,
        "measured_model_load_gpu_hours": load_seconds * gpu_count / 3600.0,
        "measured_total_gpu_hours": (training_seconds + save_seconds + load_seconds) * gpu_count / 3600.0,
        "cost_unit": "gpu_hour",
        "cost_method": "Measured SFT training plus adapter-save seconds * gpu_count / 3600; model loading is separate and included in total.",
        "trainer_metrics": dict(trainer_stats.metrics),
        "lora_config": lora_config.model_dump(),
        "model_load_config": model_load_config.model_dump(),
        "training_arguments_config": training_args.model_dump(),
        "semantic_contract": "Original get_train_dataset, load_lora_model, chat templates, SFTTrainer, TrainingArguments and save_run_results; only final merged-model saving is replaced by adapter+tokenizer saving.",
    }
    for field in ("training_seconds", "model_load_seconds", "checkpoint_save_seconds"):
        if not math.isfinite(metadata[field]) or metadata[field] < 0:
            raise RuntimeError(f"Invalid measured {field}")
    write_json(output_dir / "sft_adapter_metadata.json", metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(train_sft_adapter(args.config), indent=2))


if __name__ == "__main__":
    main()
