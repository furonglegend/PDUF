"""Prepare pinned local downloads without changing the original repository."""

from __future__ import annotations

import glob
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .data import canonicalize_pair, prompt_key, split_prompt_response
from .io_utils import read_json, read_jsonl, sha256_file, stable_id, write_json, write_jsonl


def _python_value(value: Any) -> Any:
    """Convert pandas/numpy containers and NaN to JSON-safe values."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, dict):
        return {str(k): _python_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_python_value(v) for v in value]
    if isinstance(value, float) and value != value:
        return None
    return value


def read_fixed_rows(path: str | Path) -> Iterable[dict[str, Any]]:
    """Read parquet, jsonl, or jsonl.gz; no network fallback is permitted."""
    path = Path(path)
    if path.suffix == ".parquet":
        import pandas as pd
        frame = pd.read_parquet(path)
        for row in frame.to_dict(orient="records"):
            yield _python_value(row)
        return
    if path.name.endswith(".jsonl.gz"):
        handle = gzip.open(path, "rt", encoding="utf-8")
    elif path.suffix == ".jsonl":
        handle = path.open("r", encoding="utf-8")
    else:
        raise ValueError(f"Unsupported fixed input format: {path}")
    with handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected object at {path}:{line_number}")
            yield row


def messages_to_transcript(messages: list[dict[str, str]]) -> str:
    parts = []
    for message in messages:
        role, content = message.get("role"), message.get("content")
        if role == "user":
            parts.append("Human: " + content)
        elif role == "assistant":
            parts.append("Assistant: " + content)
        else:
            raise ValueError("Original transcript format only supports user/assistant roles")
    return "\n\n".join(parts)


def _group_for(pair: dict[str, Any], raw: dict[str, Any]) -> str:
    for field in ("group_id", "post_id", "prompt_id", "context_id"):
        if raw.get(field) not in (None, ""):
            return str(raw[field])
    return prompt_key(pair)


def _assign_identity(pair: dict[str, Any], source: str, group_id: str) -> dict[str, Any]:
    pair = dict(pair)
    pair.pop("pair_id", None)
    identity = {"prompt": pair["prompt"], "a": pair["response_a"], "b": pair["response_b"]}
    pair.update({"pair_id": stable_id(source, identity), "group_id": group_id, "source": source})
    return pair


def helpsteer3_pair(row: dict[str, Any]) -> dict[str, Any] | None:
    """Keep general, non-tie rows and preserve response1=A/response2=B."""
    if row.get("domain") != "general" or row.get("overall_preference") == 0:
        return None
    preference = row.get("overall_preference")
    if preference not in (-3, -2, -1, 1, 2, 3):
        raise ValueError(f"Unexpected HelpSteer3 overall_preference: {preference!r}")
    context = row["context"]
    if not isinstance(context, list):
        raise ValueError("HelpSteer3 context must be a message list")
    # Validate the common context and retain the original candidate direction.
    split_prompt_response(context + [{"role": "assistant", "content": "validation"}])
    if not str(row.get("response1") or "").strip() or not str(row.get("response2") or "").strip():
        return None
    pair = {
        "pair_id": "temporary", "prompt": context,
        "response_a": row["response1"], "response_b": row["response2"],
        "human_label": 1 if preference < 0 else 0,
    }
    pair = canonicalize_pair(pair)
    group_id = _group_for(pair, row)
    return _assign_identity(pair, "helpsteer3", group_id)


def generic_pair(row: dict[str, Any], source: str, index: int) -> dict[str, Any] | None:
    chosen, rejected = row.get("chosen"), row.get("rejected")
    if isinstance(row.get("prompt"), list) and isinstance(chosen, list) and isinstance(rejected, list):
        # The released synthetic dataset stores a shared prompt and separate
        # one-turn assistant messages rather than two complete conversations.
        if not row["prompt"] or row["prompt"][-1].get("role") != "user":
            return None
        if len(chosen) != 1 or len(rejected) != 1:
            raise ValueError("Released synthetic candidates must contain one assistant message")
        if chosen[0].get("role") != "assistant" or rejected[0].get("role") != "assistant":
            raise ValueError("Released synthetic candidates must be assistant messages")
        if not str(chosen[0].get("content") or "").strip() or not str(rejected[0].get("content") or "").strip():
            return None
        pair = canonicalize_pair({
            "pair_id": row.get("pair_id") or row.get("id") or f"row-{index:08d}",
            "prompt": row["prompt"],
            "response_a": chosen[0].get("content"),
            "response_b": rejected[0].get("content"),
        }, index)
    else:
        try:
            pair = canonicalize_pair(row, index)
        except ValueError as exc:
            known_invalid = {
                "Empty message content",
                "Preference prompt must end with a user message",
                "Preference conversation must end with an assistant response",
                "chosen and rejected prompts differ",
            }
            if str(exc) in known_invalid:
                return None
            raise
    group_id = _group_for(pair, row)
    return _assign_identity(pair, source, group_id)


def _rank_key(pair_id: str, seed: int, namespace: str) -> str:
    return hashlib.sha256(f"{namespace}\0{seed}\0{pair_id}".encode("utf-8")).hexdigest()


def group_split(pairs: list[dict[str, Any]], seed: int, fractions: dict[str, float]) -> dict[str, list[dict[str, Any]]]:
    names = ("calibration", "development", "test")
    if set(fractions) != set(names) or abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError("Group split fractions must define calibration/development/test and sum to one")
    groups = sorted({p["group_id"] for p in pairs}, key=lambda g: _rank_key(g, seed, "group-split"))
    result = {name: [] for name in names}
    cumulative = 0.0
    boundaries = []
    for name in names:
        cumulative += fractions[name]
        boundaries.append((name, cumulative))
    for group in groups:
        # Use the integer hash directly for a stable uniform [0,1) value.
        value = int(_rank_key(group, seed, "group-split"), 16) / 16 ** 64
        target = next(name for name, boundary in boundaries if value < boundary or name == "test")
        result[target].extend(p for p in pairs if p["group_id"] == group)
    for values in result.values():
        values.sort(key=lambda p: p["pair_id"])
    return result


def deterministic_slices(pairs: list[dict[str, Any]], seed: int, sizes: dict[str, int]) -> dict[str, list[dict[str, Any]]]:
    """Return disjoint, deterministic slices, grouped to avoid context leakage."""
    ordered = sorted(pairs, key=lambda p: _rank_key(p["group_id"], seed, "grouped-slice") + p["pair_id"])
    result, used_groups = {}, set()
    for name, size in sizes.items():
        selected, selected_groups = [], set()
        for pair in ordered:
            if pair["group_id"] in used_groups or pair["group_id"] in selected_groups:
                continue
            selected.append(pair)
            selected_groups.add(pair["group_id"])
            if len(selected) == size:
                break
        if len(selected) != size:
            raise ValueError(f"Slice {name} needs {size} grouped rows but only {len(selected)} are available")
        result[name] = selected
        used_groups.update(selected_groups)
    return result


def original_rows(pair: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    chosen_is_a = pair.get("human_label", 1) == 1
    chosen = pair["response_a"] if chosen_is_a else pair["response_b"]
    rejected = pair["response_b"] if chosen_is_a else pair["response_a"]
    prompt_text = messages_to_transcript(pair["prompt"])
    pt = {"chosen": prompt_text + "\n\nAssistant: " + chosen, "rejected": prompt_text + "\n\nAssistant: " + rejected}
    sft = {"messages": pair["prompt"] + [{"role": "assistant", "content": chosen}]}
    return pt, sft


def write_pair_set(directory: Path, source_name: str, pairs: list[dict[str, Any]], labels: bool = False) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    pt_rows, sft_rows = [], []
    for pair in pairs:
        pt, sft = original_rows(pair)
        pt_rows.append(pt)
        sft_rows.append(sft)
    paths = {
        "pt": directory / f"pt-{source_name}.jsonl",
        "sft": directory / f"sft-{source_name}.jsonl",
        "canonical": directory / "canonical_pairs.jsonl",
    }
    write_jsonl(paths["pt"], pt_rows)
    write_jsonl(paths["sft"], sft_rows)
    write_jsonl(paths["canonical"], pairs)
    if labels:
        paths["labels"] = directory / "historical_human_labels.jsonl"
        write_jsonl(paths["labels"], [{"pair_id": p["pair_id"], "human_label": p["human_label"]} for p in pairs])
    return {key: str(path) for key, path in paths.items()}


def _source_files(source: dict[str, Any], root: Path) -> list[Path]:
    patterns = source["path_globs"] if "path_globs" in source else [source["path_glob"]]
    files = set()
    for pattern in patterns:
        resolved = str(root / pattern) if not Path(pattern).is_absolute() else pattern
        files.update(Path(p) for p in glob.glob(resolved, recursive=True) if Path(p).is_file())
    include = source.get("filename_include")
    if include:
        files = {p for p in files if include.lower() in str(p).lower()}
    files = sorted(files)
    if not files:
        raise ValueError(f"No fixed inputs matched for {source['name']}")
    return files


def prepare_data(config_path: str | Path) -> dict[str, Any]:
    config = read_json(config_path)
    root = Path(config.get("root_dir", ".")).resolve()
    output_root = Path(config["output_dir"])
    if not output_root.is_absolute():
        output_root = root / output_root
    manifest: dict[str, Any] = {"schema_version": 1, "status": "prepared", "sources": {}, "slices": {}}
    all_pairs: dict[str, list[dict[str, Any]]] = {}
    for source in config["sources"]:
        name, kind = source["name"], source.get("kind", "preference")
        files = _source_files(source, root)
        pairs, seen, duplicate_count = [], set(), 0
        input_rows = 0
        for path in files:
            for index, row in enumerate(read_fixed_rows(path)):
                input_rows += 1
                pair = helpsteer3_pair(row) if kind == "helpsteer3" else generic_pair(row, name, index)
                if pair is None:
                    continue
                if pair["pair_id"] in seen:
                    duplicate_count += 1
                    continue
                seen.add(pair["pair_id"])
                pairs.append(pair)
        pairs.sort(key=lambda p: p["pair_id"])
        if not pairs:
            raise ValueError(f"No usable rows for {name}")
        all_pairs[name] = pairs
        source_dir = output_root / name
        outputs = write_pair_set(source_dir, name, pairs, labels=kind == "helpsteer3")
        source_manifest = {
            "name": name, "kind": kind, "revision": source["revision"],
            "input_rows": input_rows, "prepared_pairs": len(pairs), "exact_duplicates_removed": duplicate_count,
            "filtered_or_empty_rows": input_rows - len(pairs) - duplicate_count,
            "unique_groups": len({p["group_id"] for p in pairs}),
            "input_files": [{"path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size} for p in files],
            "outputs": {key: {"path": value, "sha256": sha256_file(value)} for key, value in outputs.items()},
        }
        if kind == "helpsteer3":
            fractions = source.get("group_split", {"calibration": 0.7, "development": 0.15, "test": 0.15})
            split = group_split(pairs, int(source.get("seed", config["seed"])), fractions)
            source_manifest["group_splits"] = {}
            for split_name, split_pairs in split.items():
                split_outputs = write_pair_set(source_dir / split_name, name, split_pairs, labels=True)
                source_manifest["group_splits"][split_name] = {
                    "pairs": len(split_pairs), "groups": len({p["group_id"] for p in split_pairs}),
                    "outputs": {key: {"path": value, "sha256": sha256_file(value)} for key, value in split_outputs.items()},
                }
        write_json(source_dir / "manifest.json", source_manifest)
        manifest["sources"][name] = source_manifest
    slice_config = config.get("slices")
    if slice_config:
        source_name = slice_config["source"]
        slices = deterministic_slices(all_pairs[source_name], int(slice_config.get("seed", config["seed"])), slice_config["sizes"])
        for slice_name, pairs in slices.items():
            outputs = write_pair_set(output_root / "slices" / slice_name, source_name, pairs)
            manifest["slices"][slice_name] = {
                "source": source_name, "pairs": len(pairs), "groups": len({p["group_id"] for p in pairs}),
                "outputs": {key: {"path": value, "sha256": sha256_file(value)} for key, value in outputs.items()},
            }
    write_json(output_root / "preparation_manifest.json", manifest)
    return manifest


def write_engineering_smoke_labels(config_path: str | Path) -> dict[str, Any]:
    """Reuse original synthetic chosen=A labels solely for pipeline smoke tests."""
    config = read_json(config_path)
    if config.get("engineering_only") is not True:
        raise ValueError("Smoke labels require explicit engineering_only=true")
    pairs_path = Path(config["pairs_path"])
    pairs = list(read_jsonl(pairs_path))
    expected = int(config.get("expected_pair_count", 32))
    if len(pairs) != expected:
        raise ValueError(f"Engineering smoke expected {expected} pairs, found {len(pairs)}")
    pair_ids = [row["pair_id"] for row in pairs]
    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError("Smoke pairs contain duplicate pair_id values")
    if any(not str(row.get("source", "")).startswith("synthetic_") for row in pairs):
        raise ValueError("Hard smoke labels are limited to prepared original synthetic pairs")
    rows = [{
        "pair_id": row["pair_id"], "training_label": 1, "hard_label": 1,
        "target_type": "hard", "engineering_only": True,
        "label_source": "original_synthetic_chosen_is_canonical_A",
    } for row in pairs]
    soft_rows = [{
        "pair_id": row["pair_id"], "training_label": (0.5, 0.75, 0.25, 1.0)[index % 4],
        "target_type": "soft", "engineering_only": True,
        "label_source": "deterministic_nonscientific_soft_label_for_code_path_testing",
    } for index, row in enumerate(pairs)]
    output_dir = Path(config["output_dir"])
    labels_path = output_dir / "labels.jsonl"
    soft_labels_path = output_dir / "soft_labels.jsonl"
    write_jsonl(labels_path, rows)
    write_jsonl(soft_labels_path, soft_rows)
    manifest = {
        "status": "completed_engineering_smoke_labels", "engineering_only": True,
        "pair_count": len(rows), "pairs_path": str(pairs_path),
        "pairs_sha256": sha256_file(pairs_path), "labels_path": str(labels_path),
        "labels_sha256": sha256_file(labels_path),
        "soft_labels_path": str(soft_labels_path), "soft_labels_sha256": sha256_file(soft_labels_path),
        "warning": "These labels exercise hard and soft code paths only; they are not new votes or research labels.",
    }
    write_json(output_dir / "labels_manifest.json", manifest)
    return manifest
