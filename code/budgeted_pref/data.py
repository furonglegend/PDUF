"""Candidate-pair validation, structural audit, and reproducible manifests."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .io_utils import read_jsonl, sha256_file, write_json, write_jsonl

_ROLE_RE = re.compile(r"(?=(?:Human|Assistant|AI Assistant):)", re.IGNORECASE)


def split_legacy_conversation(text: str) -> list[dict[str, str]]:
    """Parse the original Human:/Assistant: format without dropping content."""
    if not isinstance(text, str):
        raise ValueError("Conversation must be a string")
    messages: list[dict[str, str]] = []
    for part in _ROLE_RE.split(text.strip()):
        part = part.strip()
        if not part:
            continue
        match = re.match(r"^(Human|Assistant|AI Assistant):\s*(.*)$", part, re.DOTALL | re.IGNORECASE)
        if not match:
            raise ValueError(f"Unmarked conversation content: {part[:80]!r}")
        role = "user" if match.group(1).lower() == "human" else "assistant"
        content = match.group(2).strip()
        if not content:
            raise ValueError("Empty message content")
        messages.append({"role": role, "content": content})
    if not messages:
        raise ValueError("Empty conversation")
    return messages


def split_prompt_response(messages: list[dict[str, str]]) -> tuple[list[dict[str, str]], str]:
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("Preference conversation must end with an assistant response")
    prompt = messages[:-1]
    if not prompt or prompt[-1].get("role") != "user":
        raise ValueError("Preference prompt must end with a user message")
    if any(m.get("role") not in {"user", "assistant", "system"} for m in messages):
        raise ValueError("Unsupported message role")
    return prompt, messages[-1]["content"]


def canonicalize_pair(row: dict[str, Any], row_index: int = 0) -> dict[str, Any]:
    """Return canonical A/B candidates; never assume only chosen has a prompt."""
    if "response_a" in row or "response_b" in row:
        prompt = row.get("prompt")
        if not isinstance(prompt, list):
            raise ValueError("Structured response_a/response_b rows require list-valued prompt")
        # Validate prompt messages and require a final user turn.
        split_prompt_response(prompt + [{"role": "assistant", "content": "validation"}])
        response_a, response_b = row.get("response_a"), row.get("response_b")
    else:
        chosen, rejected = row.get("chosen"), row.get("rejected")
        if isinstance(chosen, list) and isinstance(rejected, list):
            prompt_a, response_a = split_prompt_response(chosen)
            prompt_b, response_b = split_prompt_response(rejected)
        elif isinstance(chosen, str) and isinstance(rejected, str):
            prompt_a, response_a = split_prompt_response(split_legacy_conversation(chosen))
            prompt_b, response_b = split_prompt_response(split_legacy_conversation(rejected))
        else:
            raise ValueError("Expected chosen/rejected strings or message lists")
        if prompt_a != prompt_b:
            raise ValueError("chosen and rejected prompts differ")
        prompt = prompt_a
    if not isinstance(response_a, str) or not isinstance(response_b, str):
        raise ValueError("Responses must be strings")
    if not response_a.strip() or not response_b.strip():
        raise ValueError("Responses must not be empty")
    canonical = {
        "pair_id": str(row.get("pair_id") or row.get("id") or f"row-{row_index:08d}"),
        "prompt": prompt,
        "response_a": response_a,
        "response_b": response_b,
    }
    for key in ("group_id", "split", "source", "revision"):
        if key in row:
            canonical[key] = row[key]
    if "human_label" in row:
        label = row["human_label"]
        if label not in (0, 1):
            raise ValueError("human_label must be 0 (B) or 1 (A)")
        canonical["human_label"] = label
    return canonical


def prompt_key(pair: dict[str, Any]) -> str:
    payload = json.dumps(pair["prompt"], sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def audit_pairs(input_path: str | Path, output_dir: str | Path, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Audit all rows and emit canonical data only when every row is valid."""
    input_path, output_dir = Path(input_path), Path(output_dir)
    pairs, errors, warnings = [], [], []
    for index, row in enumerate(read_jsonl(input_path)):
        try:
            pairs.append(canonicalize_pair(row, index))
        except (ValueError, TypeError) as exc:
            errors.append({"row": index, "error": str(exc)})
    ids = Counter(p["pair_id"] for p in pairs)
    for pair_id, count in ids.items():
        if count > 1:
            errors.append({"pair_id": pair_id, "error": f"duplicate pair_id ({count} rows)"})
    prompts = defaultdict(list)
    groups = defaultdict(set)
    identical = 0
    for pair in pairs:
        prompts[prompt_key(pair)].append(pair["pair_id"])
        if pair["response_a"] == pair["response_b"]:
            identical += 1
            warnings.append({"pair_id": pair["pair_id"], "warning": "identical candidates"})
        if "group_id" in pair:
            groups[str(pair["group_id"])].add(str(pair.get("split", "unspecified")))
    split_leaks = {group: sorted(splits) for group, splits in groups.items() if len(splits) > 1 and "unspecified" not in splits}
    for group, splits in split_leaks.items():
        errors.append({"group_id": group, "error": f"group appears in multiple splits: {splits}"})
    report = {
        "status": "failed" if errors else "passed",
        "input": str(input_path.resolve()),
        "sha256": sha256_file(input_path),
        "bytes": input_path.stat().st_size,
        "rows_read": len(pairs) + sum(1 for e in errors if "row" in e),
        "valid_rows": len(pairs),
        "unique_pair_ids": len(ids),
        "unique_prompts": len(prompts),
        "duplicate_prompt_groups": sum(1 for values in prompts.values() if len(values) > 1),
        "identical_candidate_pairs": identical,
        "split_group_leaks": len(split_leaks),
        "length_unit": "whitespace_words_not_model_tokens",
        "mean_prompt_words": (sum(sum(len(m["content"].split()) for m in p["prompt"]) for p in pairs) / len(pairs)) if pairs else None,
        "mean_response_words": (sum((len(p["response_a"].split()) + len(p["response_b"].split())) / 2 for p in pairs) / len(pairs)) if pairs else None,
        "errors": errors,
        "warnings": warnings,
        "metadata": metadata or {},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "data_audit.json", report)
    manifest = {
        "schema_version": 1,
        "source": report["input"],
        "sha256": report["sha256"],
        "status": report["status"],
        "pair_count": len(pairs) if not errors else 0,
        "canonical_pairs": "pairs.jsonl" if not errors else None,
        "metadata": metadata or {},
    }
    write_json(output_dir / "manifest.json", manifest)
    if not errors:
        write_jsonl(output_dir / "pairs.jsonl", pairs)
    return report
