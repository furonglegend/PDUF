"""Generate auditable judge input-token metadata without reading a vote bank."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from .data import canonicalize_pair
from .io_utils import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from .vote_collection import build_judge_messages


def _default_tokenizer_factory(model: str, revision: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model, revision=revision)


def generate_input_token_metadata(
    config_path: str | Path,
    output_path: str | Path,
    manifest_path: str | Path | None = None,
    *,
    tokenizer_factory=None,
    votes_path: str | Path | None = None,
) -> dict[str, Any]:
    """Tokenize every pair/judge/AB/BA prompt with pinned judge revisions."""
    config_path = Path(config_path)
    output_path = Path(output_path)
    config = read_json(config_path)
    pairs_path = Path(config["pairs_path"])
    pairs = [canonicalize_pair(row, index) for index, row in enumerate(read_jsonl(pairs_path))]
    pair_ids = [pair["pair_id"] for pair in pairs]
    if not pairs or len(set(pair_ids)) != len(pair_ids):
        raise ValueError("Input-token generation requires unique, nonempty pairs")
    if config.get("task") not in {"helpfulness", "summarization"}:
        raise ValueError("Input-token generation requires a supported task")
    chat_template_kwargs = config.get("chat_template_kwargs", {})
    if not isinstance(chat_template_kwargs, dict):
        raise ValueError("chat_template_kwargs must be an object")
    factory = tokenizer_factory or _default_tokenizer_factory
    tokenizers = {}
    tokenizer_models = {}
    for judge_id, judge in config.get("judges", {}).items():
        model = judge.get("model")
        revision = judge.get("revision")
        if not isinstance(model, str) or not model:
            raise ValueError(f"{judge_id}.model is required")
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
            raise ValueError(f"{judge_id}.revision must be a full 40-character commit hash")
        tokenizers[judge_id] = factory(model=model, revision=revision)
        tokenizer_models[judge_id] = {"model": model, "revision": revision}

    rows = []
    for pair in pairs:
        for judge_id in sorted(tokenizers):
            tokenizer = tokenizers[judge_id]
            for order in ("AB", "BA"):
                messages = build_judge_messages(pair, config["task"], order)
                token_ids = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    **chat_template_kwargs,
                )
                input_tokens = len(token_ids)
                rows.append({
                    "pair_id": pair["pair_id"], "judge_id": judge_id, "order": order,
                    "input_tokens": input_tokens,
                    "model": tokenizer_models[judge_id]["model"],
                    "model_revision": tokenizer_models[judge_id]["revision"],
                })
    write_jsonl(output_path, rows)

    # Consistency checking is opt-in and never required to produce metadata.
    checked_vote_count = 0
    if votes_path is not None:
        expected = {(row["pair_id"], row["judge_id"], row["order"]): row["input_tokens"] for row in rows}
        for vote in read_jsonl(votes_path):
            key = (vote.get("pair_id"), vote.get("judge_id"), vote.get("order"))
            if key not in expected or vote.get("input_tokens") != expected[key]:
                raise ValueError(f"Collected vote input tokens do not match generated metadata for {key}")
            checked_vote_count += 1

    manifest = {
        "schema_version": 1,
        "status": "completed",
        "pairs_path": str(pairs_path.resolve()),
        "pairs_sha256": sha256_file(pairs_path),
        "vote_collection_config_path": str(config_path.resolve()),
        "vote_collection_config_sha256": sha256_file(config_path),
        "task": config["task"],
        "chat_template_kwargs": chat_template_kwargs,
        "apply_chat_template": {
            "tokenize": True,
            "add_generation_prompt": True,
        },
        "tokenizer_source": "transformers.AutoTokenizer.from_pretrained",
        "tokenizers": tokenizer_models,
        "row_count": len(rows),
        "output_path": str(output_path.resolve()),
        "output_sha256": sha256_file(output_path),
        "vote_bank_required": False,
        "consistency_check": {
            "votes_path": None if votes_path is None else str(Path(votes_path).resolve()),
            "checked_vote_count": checked_vote_count,
            "performed": votes_path is not None,
        },
    }
    if manifest_path is not None:
        write_json(manifest_path, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate pinned judge input-token JSONL metadata")
    parser.add_argument("--config", required=True, help="Development vote-collection config")
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", default="")
    parser.add_argument("--votes", default="", help="Optional already-collected votes for consistency checking only")
    args = parser.parse_args()
    result = generate_input_token_metadata(
        args.config,
        args.output,
        args.manifest or None,
        votes_path=args.votes or None,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
