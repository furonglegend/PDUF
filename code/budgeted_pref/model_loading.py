"""Shared SFT initialization for sensitivity extraction and soft DPO."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .io_utils import read_json

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def directory_sha256(path: str | Path) -> str:
    """Hash a directory by sorted relative file names and file contents."""
    root = Path(path).resolve()
    if not root.is_dir():
        raise ValueError(f"Adapter directory does not exist: {root}")
    digest = hashlib.sha256()
    files = sorted((item for item in root.rglob("*") if item.is_file()), key=lambda item: item.relative_to(root).as_posix())
    if not files:
        raise ValueError(f"Adapter directory is empty: {root}")
    for item in files:
        if item.is_symlink():
            raise ValueError(f"Adapter directory must not contain symlinked files: {item}")
        relative = item.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        with item.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def resolve_sft_adapter_bundle(config: dict[str, Any]) -> dict[str, Any]:
    """Resolve and authenticate an adapter-only SFT artifact before model import."""
    adapter_value = config.get("shared_sft_adapter")
    base_value = config.get("base_model_path")
    revision = config.get("base_model_revision")
    if not adapter_value or not base_value or not isinstance(revision, str) or not FULL_COMMIT.fullmatch(revision):
        raise ValueError(
            "Adapter-only SFT loading requires shared_sft_adapter, base_model_path, "
            "and a full 40-character base_model_revision"
        )
    adapter_path = Path(adapter_value).resolve()
    base_path = Path(base_value).resolve()
    if not adapter_path.is_dir() or not base_path.is_dir() or not (base_path / "config.json").is_file():
        raise ValueError("shared_sft_adapter and immutable base_model_path must be complete local directories")
    metadata_path = Path(config.get("shared_sft_adapter_metadata") or adapter_path.parent / "sft_adapter_metadata.json")
    metadata = read_json(metadata_path)
    if (
        metadata.get("status") != "completed"
        or metadata.get("checkpoint_type") != "sft_adapter_only"
        or metadata.get("merged_checkpoint_written") is not False
    ):
        raise ValueError("SFT adapter metadata must certify a completed adapter-only checkpoint")
    if metadata.get("base_model_revision") != revision:
        raise ValueError("SFT adapter base_model_revision does not match the downstream config")
    if Path(metadata.get("base_model_path", "")).resolve() != base_path:
        raise ValueError("SFT adapter immutable base path does not match the downstream config")
    if Path(metadata.get("adapter_path", "")).resolve() != adapter_path:
        raise ValueError("SFT adapter metadata path does not match shared_sft_adapter")
    expected_hash = metadata.get("sft_adapter_sha256")
    if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
        raise ValueError("SFT adapter metadata lacks a valid sft_adapter_sha256")
    actual_hash = directory_sha256(adapter_path)
    if actual_hash != expected_hash:
        raise ValueError("SFT adapter hash does not match its training metadata")
    return {
        "checkpoint_type": "sft_adapter_only",
        "model_path": str(base_path),
        "base_model_path": str(base_path),
        "base_model_revision": revision,
        "shared_sft_adapter": str(adapter_path),
        "sft_adapter_sha256": actual_hash,
        "adapter_metadata_path": str(metadata_path.resolve()),
        "reference_mode": "frozen_in_memory_merged_sft_with_dpo_lora_adapter_disabled",
    }


def load_sft_with_dpo_lora(
    config: dict[str, Any],
    model_load_config: Any,
    lora_config: Any,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load old merged SFT or base+SFT adapter, then add a fresh DPO LoRA.

    Adapter-only order is base snapshot -> SFT adapter -> merge_and_unload ->
    original LoraConfig. Thus disable_adapter on the returned model exposes the
    merged frozen SFT weights, never the bare base model.
    """
    if config.get("shared_sft_adapter"):
        if config.get("shared_sft_checkpoint") or config.get("model_path"):
            raise ValueError("Use either adapter-only SFT fields or a legacy merged model path, not both")
        provenance = resolve_sft_adapter_bundle(config)
        from unsloth import FastLanguageModel
        from peft import PeftModel

        base_model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=provenance["base_model_path"],
            max_seq_length=model_load_config.max_seq_length,
            dtype=model_load_config.dtype,
            load_in_4bit=model_load_config.load_in_4bit,
            attn_implementation="sdpa",
        )
        sft_model = PeftModel.from_pretrained(base_model, provenance["shared_sft_adapter"])
        merged_sft = sft_model.merge_and_unload()
        model = FastLanguageModel.get_peft_model(merged_sft, **lora_config.model_dump())
        return model, tokenizer, provenance

    model_path = config.get("shared_sft_checkpoint") or config.get("model_path")
    if not model_path:
        raise ValueError("Provide shared_sft_adapter plus base fields, or a legacy merged SFT model path")
    from tuning.training.common import load_lora_model

    model, tokenizer = load_lora_model(model_path, model_load_config, lora_config)
    provenance = {
        "checkpoint_type": "merged_sft",
        "model_path": str(model_path),
        "base_model_path": None,
        "base_model_revision": None,
        "shared_sft_adapter": None,
        "sft_adapter_sha256": None,
        "reference_mode": "frozen_shared_sft_with_lora_adapter_disabled",
    }
    return model, tokenizer, provenance
