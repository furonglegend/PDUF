"""Deterministic experiment-matrix generation with explicit pending states.

Legacy configs retain their original placeholder-based pending identity. The
explicit ``formal_freeze`` object instead requires materialized candidate,
evaluation, per-task/model/seed adapter-only SFT manifests and exactly seeds
13/37/101. Formal rows bind resolved file paths/hashes and the complete resolved
config into deterministic run/shared-SFT identities; no real formal plan is
provided or generated without those artifacts.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any

from . import METHODS
from .cost_ledger import ACTIVE_DPO_METHOD
from .io_utils import read_json, sha256_file, stable_id, write_csv, write_json, write_jsonl
from .model_loading import directory_sha256


FORMAL_FREEZE_MODE = "formal_freeze"
FORMAL_SEEDS = (13, 37, 101)
FORMAL_COMMON_LINEAGE_FIELDS = (
    "candidate_pool_manifest_path", "candidate_pool_manifest_sha256",
    "evaluation_manifest_path", "evaluation_manifest_sha256",
    "resolved_matrix_config_path", "resolved_matrix_config_sha256",
)
FORMAL_SFT_LINEAGE_FIELDS = (
    "shared_sft_manifest_path", "shared_sft_manifest_sha256",
    "shared_sft_adapter_path", "shared_sft_adapter_sha256",
    "shared_sft_metadata_path", "shared_sft_metadata_sha256",
)
FORMAL_LINEAGE_FIELDS = (*FORMAL_COMMON_LINEAGE_FIELDS, *FORMAL_SFT_LINEAGE_FIELDS)
FORMAL_RESULT_IDENTITY_FIELDS = (
    "matrix_mode", "shared_sft_id", "active_dpo_lambda", *FORMAL_LINEAGE_FIELDS,
)
FORMAL_EVIDENCE_REFERENCE_FIELDS = (
    "training_metrics", "candidate_pair_manifest", "epoch_pair_order_manifest",
    "final_evaluation",
)
FORMAL_PLANNED_FORBIDDEN_FIELDS = (
    "win_rate", "allocation_cost", "judging_cost", "total_cost", "training_tokens",
    "candidate_pair_ids_sha256", "epoch_pair_order_sha256",
    "training_response_tokens_per_epoch", *FORMAL_EVIDENCE_REFERENCE_FIELDS,
    "cost_ledger", "cost_ledger_path", "cost_ledger_sha256",
)


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _resolve_reference_path(reference: dict[str, Any], base_dir: Path, label: str) -> Path:
    if not isinstance(reference, dict) or not isinstance(reference.get("path"), str):
        raise ValueError(f"Formal freeze {label} requires an actual path and SHA256")
    path = Path(reference["path"])
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _validate_file_reference(
    reference: dict[str, Any], base_dir: Path, label: str,
) -> tuple[Path, str]:
    path = _resolve_reference_path(reference, base_dir, label)
    expected = reference.get("sha256")
    if not _is_sha256(expected):
        raise ValueError(f"Formal freeze {label} requires a lowercase SHA256")
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"Formal freeze {label} SHA256 does not match the actual file")
    return path, actual


def _validate_adapter_reference(
    reference: dict[str, Any], base_dir: Path,
) -> tuple[Path, str]:
    path = _resolve_reference_path(reference, base_dir, "shared SFT adapter")
    expected = reference.get("sha256")
    if not _is_sha256(expected):
        raise ValueError("Formal freeze shared SFT adapter requires a lowercase directory SHA256")
    actual = directory_sha256(path)
    if actual != expected:
        raise ValueError("Formal freeze shared SFT adapter directory hash does not match")
    return path, actual


def _shared_sft_lineage(
    task: str, model: str, seed: int, manifest_reference: dict[str, Any], base_dir: Path,
) -> dict[str, Any]:
    manifest_path, manifest_hash = _validate_file_reference(
        manifest_reference, base_dir, f"shared SFT manifest {task}/{model}/{seed}",
    )
    manifest = read_json(manifest_path)
    if (
        manifest.get("task") != task or manifest.get("model") != model
        or manifest.get("seed") != seed
    ):
        raise ValueError("Formal freeze shared SFT manifest task/model/seed identity mismatch")
    adapter_path, adapter_hash = _validate_adapter_reference(
        manifest.get("adapter"), manifest_path.parent,
    )
    metadata_path, metadata_hash = _validate_file_reference(
        manifest.get("metadata"), manifest_path.parent, "shared SFT metadata",
    )
    metadata = read_json(metadata_path)
    if (
        metadata.get("status") != "completed"
        or metadata.get("checkpoint_type") != "sft_adapter_only"
        or metadata.get("merged_checkpoint_written") is not False
    ):
        raise ValueError("Formal freeze requires completed adapter-only SFT metadata")
    if Path(metadata.get("adapter_path", "")).resolve() != adapter_path:
        raise ValueError("Formal freeze SFT metadata adapter path does not match its manifest")
    if metadata.get("sft_adapter_sha256") != adapter_hash:
        raise ValueError("Formal freeze SFT metadata adapter hash does not match the adapter directory")
    return {
        "shared_sft_manifest_path": str(manifest_path),
        "shared_sft_manifest_sha256": manifest_hash,
        "shared_sft_adapter_path": str(adapter_path),
        "shared_sft_adapter_sha256": adapter_hash,
        "shared_sft_metadata_path": str(metadata_path),
        "shared_sft_metadata_sha256": metadata_hash,
    }


def formal_shared_sft_id(row: dict[str, Any]) -> str:
    """Bind shared initialization without method/budget, which share the same SFT."""
    identity = {
        field: row[field]
        for field in ("task", "model", "seed", "active_dpo_lambda", *FORMAL_LINEAGE_FIELDS)
    }
    return stable_id("sft", identity)


def formal_run_id(row: dict[str, Any]) -> str:
    identity = {
        field: row[field]
        for field in (
            "task", "model", "budget_id", "seed", "method", "active_dpo_lambda",
            *FORMAL_LINEAGE_FIELDS,
        )
    }
    identity["shared_sft_id"] = formal_shared_sft_id(row)
    return stable_id("dpo", identity)


def validate_formal_freeze_artifacts(row: dict[str, Any]) -> None:
    """Recompute every formal file/hash and adapter-only SFT binding for one row."""
    for prefix, label in (
        ("candidate_pool_manifest", "candidate pool manifest"),
        ("evaluation_manifest", "evaluation manifest"),
        ("resolved_matrix_config", "resolved matrix config"),
    ):
        stored_path = Path(row[f"{prefix}_path"])
        if not stored_path.is_absolute() or stored_path.resolve() != stored_path:
            raise ValueError(f"Formal freeze {label} path must be an absolute resolved path")
        actual_path, _ = _validate_file_reference(
            {"path": row[f"{prefix}_path"], "sha256": row[f"{prefix}_sha256"]},
            stored_path.parent, label,
        )
        if actual_path != stored_path:
            raise ValueError(f"Formal freeze {label} resolved path mismatch")
    lineage = _shared_sft_lineage(
        row["task"], row["model"], int(row["seed"]),
        {"path": row["shared_sft_manifest_path"], "sha256": row["shared_sft_manifest_sha256"]},
        Path(row["shared_sft_manifest_path"]).parent,
    )
    for field, value in lineage.items():
        if row[field] != value:
            raise ValueError(f"Formal freeze completed run changed {field}")


def validate_formal_matrix(rows: list[dict[str, Any]]) -> None:
    """Validate formal deterministic IDs and the full resolved Cartesian product."""
    if not rows or any(row.get("matrix_mode") != FORMAL_FREEZE_MODE for row in rows):
        raise ValueError("Formal freeze matrix rows must all declare formal_freeze mode")
    required = {
        "shared_sft_id", "active_dpo_lambda", "nonpositive_score_action", "dpo_beta",
        *FORMAL_LINEAGE_FIELDS,
    }
    for row in rows:
        missing = required - set(row)
        if missing:
            raise ValueError(f"Formal freeze run {row['run_id']} lacks fields {sorted(missing)}")
        forbidden = set(row) & set(FORMAL_PLANNED_FORBIDDEN_FIELDS)
        if forbidden:
            raise ValueError(
                f"Formal freeze planned run {row['run_id']} contains measured/training evidence "
                f"fields {sorted(forbidden)}"
            )
        if row["shared_sft_id"] != formal_shared_sft_id(row):
            raise ValueError(f"Formal freeze run {row['run_id']} has an invalid shared_sft_id")
        if row["run_id"] != formal_run_id(row):
            raise ValueError("Formal freeze matrix contains a run_id that does not match its lineage")
        for field in FORMAL_LINEAGE_FIELDS:
            if field.endswith("_sha256") and not _is_sha256(row[field]):
                raise ValueError(f"Formal freeze run {row['run_id']} has invalid {field}")
        for field in FORMAL_LINEAGE_FIELDS:
            if field.endswith("_path"):
                path = Path(row[field])
                if not path.is_absolute() or path.resolve() != path:
                    raise ValueError(f"Formal freeze run {row['run_id']} has unresolved {field}")
    first = rows[0]
    for row in rows[1:]:
        for field in (*FORMAL_COMMON_LINEAGE_FIELDS, "active_dpo_lambda"):
            if row[field] != first[field]:
                raise ValueError(f"Formal freeze matrix has inconsistent {field}")
    config_path, _ = _validate_file_reference(
        {
            "path": first["resolved_matrix_config_path"],
            "sha256": first["resolved_matrix_config_sha256"],
        },
        Path(first["resolved_matrix_config_path"]).parent,
        "resolved matrix config",
    )
    config = read_json(config_path)
    if config.get("seeds") != list(FORMAL_SEEDS):
        raise ValueError("Formal freeze resolved config seeds must be exactly [13, 37, 101]")
    formal = config.get("formal_freeze")
    if not isinstance(formal, dict):
        raise ValueError("Formal freeze resolved config lacks formal_freeze lineage")
    for prefix, config_field in (
        ("candidate_pool_manifest", "candidate_pool_manifest"),
        ("evaluation_manifest", "evaluation_manifest"),
    ):
        expected_reference = formal.get(config_field)
        for row in rows:
            actual_reference = {
                "path": row[f"{prefix}_path"], "sha256": row[f"{prefix}_sha256"],
            }
            if actual_reference != expected_reference:
                raise ValueError(
                    f"Formal freeze run {row['run_id']} {prefix} does not match its resolved config"
                )
    resolved_sft = {}
    for entry in formal.get("shared_sft_manifests", []):
        if not isinstance(entry, dict):
            raise ValueError("Formal freeze resolved shared SFT entries must be objects")
        key = (entry.get("task"), entry.get("model"), entry.get("seed"))
        if key in resolved_sft:
            raise ValueError(f"Formal freeze resolved config has duplicate shared SFT entry {key}")
        resolved_sft[key] = entry
    expected_sft = {
        (task, model, seed)
        for task, model, seed in itertools.product(config["tasks"], config["models"], FORMAL_SEEDS)
    }
    if set(resolved_sft) != expected_sft:
        raise ValueError("Formal freeze resolved config shared SFT coverage is incomplete")
    for row in rows:
        key = (row["task"], row["model"], int(row["seed"]))
        entry = resolved_sft[key]
        if any(row[field] != entry.get(field) for field in FORMAL_SFT_LINEAGE_FIELDS):
            raise ValueError(
                f"Formal freeze run {row['run_id']} shared SFT lineage does not match its resolved config"
            )
    methods = config["methods"]
    expected = {
        (task, model, str(budget["id"]), int(seed), method)
        for task, model, budget, seed, method in itertools.product(
            config["tasks"], config["models"], config["budgets"], FORMAL_SEEDS, methods,
        )
    }
    actual = {
        (row["task"], row["model"], row["budget_id"], int(row["seed"]), row["method"])
        for row in rows
    }
    if len(rows) != len(actual) or actual != expected:
        raise ValueError("Formal freeze matrix does not equal its full resolved Cartesian product")
    budgets = {str(budget["id"]): budget for budget in config["budgets"]}
    for row in rows:
        budget = budgets[row["budget_id"]]
        if (
            row["budget"] != float(budget["value"]) or row["cost_unit"] != budget["unit"]
            or row["training_token_budget"] != int(config["training_token_budget"])
            or row["active_dpo_lambda"] != float(config["active_dpo_lambda"])
            or row["nonpositive_score_action"] != config["nonpositive_score_action"]
            or row["dpo_beta"] != float(config.get("dpo_beta", 0.1))
        ):
            raise ValueError(f"Formal freeze run {row['run_id']} differs from its resolved config")
    shared = {
        (row["task"], row["model"], int(row["seed"]), row["shared_sft_id"])
        for row in rows
    }
    if len(shared) != len(config["tasks"]) * len(config["models"]) * len(FORMAL_SEEDS):
        raise ValueError("Formal freeze methods/budgets do not share one SFT identity per task/model/seed")


def _resolved_config_sha256(config: dict[str, Any]) -> str:
    serialized = json.dumps(config, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _build_formal_matrix(
    config_path: Path, config: dict[str, Any], output_dir: Path,
) -> list[dict[str, Any]]:
    """Build only an explicitly synthetic-or-real fully materialized formal freeze plan."""
    if "candidate_pool_id" in config:
        raise ValueError("Formal freeze forbids candidate_pool_id; use candidate_pool_manifest")
    if config.get("seeds") != list(FORMAL_SEEDS):
        raise ValueError("Formal freeze seeds must be exactly [13, 37, 101]")
    formal = config.get("formal_freeze")
    if not isinstance(formal, dict):
        raise ValueError("formal_freeze must be a manifest configuration object")
    methods = config.get("methods", list(METHODS))
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"Unknown methods: {sorted(unknown)}")
    nonpositive_action = config.get("nonpositive_score_action", "continue")
    if nonpositive_action not in {"continue", "stop"}:
        raise ValueError("nonpositive_score_action must be continue or stop")
    active_lambda = config.get("active_dpo_lambda")
    if isinstance(active_lambda, bool):
        raise ValueError("Formal freeze active_dpo_lambda must be finite and positive")
    try:
        active_lambda = float(active_lambda)
    except (TypeError, ValueError) as exc:
        raise ValueError("Formal freeze active_dpo_lambda must be finite and positive") from exc
    if not math.isfinite(active_lambda) or active_lambda <= 0:
        raise ValueError("Formal freeze active_dpo_lambda must be finite and positive")
    base_dir = config_path.parent
    candidate_path, candidate_hash = _validate_file_reference(
        formal.get("candidate_pool_manifest"), base_dir, "candidate pool manifest",
    )
    evaluation_path, evaluation_hash = _validate_file_reference(
        formal.get("evaluation_manifest"), base_dir, "evaluation manifest",
    )
    expected_sft = {
        (task, model, int(seed))
        for task, model, seed in itertools.product(config["tasks"], config["models"], FORMAL_SEEDS)
    }
    sft_lineages = {}
    for entry in formal.get("shared_sft_manifests", []):
        key = (entry.get("task"), entry.get("model"), entry.get("seed"))
        if key not in expected_sft or key in sft_lineages:
            raise ValueError(f"Formal freeze has an unknown or duplicate shared SFT manifest: {key}")
        task, model, seed = key
        sft_lineages[key] = _shared_sft_lineage(
            task, model, seed,
            {"path": entry.get("path"), "sha256": entry.get("sha256")}, base_dir,
        )
    if set(sft_lineages) != expected_sft:
        raise ValueError("Formal freeze requires exactly one shared SFT manifest per task/model/seed")
    resolved_formal = {
        "candidate_pool_manifest": {
            "path": str(candidate_path), "sha256": candidate_hash,
        },
        "evaluation_manifest": {
            "path": str(evaluation_path), "sha256": evaluation_hash,
        },
        "shared_sft_manifests": [
            {"task": task, "model": model, "seed": seed, **sft_lineages[(task, model, seed)]}
            for task, model, seed in sorted(sft_lineages)
        ],
    }
    resolved_config = {
        **config,
        "methods": methods,
        "seeds": list(FORMAL_SEEDS),
        "active_dpo_lambda": active_lambda,
        "training_token_budget": int(config["training_token_budget"]),
        "nonpositive_score_action": nonpositive_action,
        "dpo_beta": float(config.get("dpo_beta", 0.1)),
        "output_dir": str(output_dir.resolve()),
        "formal_freeze": resolved_formal,
    }
    resolved_config.pop("candidate_pool_id", None)
    resolved_path = (output_dir / "resolved_matrix_config.json").resolve()
    resolved_hash = _resolved_config_sha256(resolved_config)
    common = {
        "candidate_pool_manifest_path": str(candidate_path),
        "candidate_pool_manifest_sha256": candidate_hash,
        "evaluation_manifest_path": str(evaluation_path),
        "evaluation_manifest_sha256": evaluation_hash,
        "resolved_matrix_config_path": str(resolved_path),
        "resolved_matrix_config_sha256": resolved_hash,
    }
    rows = []
    for task, model, budget, seed, method in itertools.product(
        config["tasks"], config["models"], config["budgets"], FORMAL_SEEDS, methods,
    ):
        row = {
            "matrix_mode": FORMAL_FREEZE_MODE,
            "task": task,
            "model": model,
            "budget_id": str(budget["id"]),
            "seed": int(seed),
            "method": method,
            "active_dpo_lambda": active_lambda,
            **common,
            **sft_lineages[(task, model, int(seed))],
        }
        row["shared_sft_id"] = formal_shared_sft_id(row)
        row["run_id"] = formal_run_id(row)
        row.update({
            "budget": float(budget["value"]),
            "cost_unit": budget["unit"],
            "training_token_budget": int(config["training_token_budget"]),
            "nonpositive_score_action": nonpositive_action,
            "dpo_beta": float(config.get("dpo_beta", 0.1)),
            "status": "pending",
        })
        rows.append(row)
    run_ids = [row["run_id"] for row in rows]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("Run ID collision or duplicate matrix cell")
    write_json(resolved_path, resolved_config)
    write_jsonl(output_dir / "experiment_matrix.jsonl", rows)
    write_csv(output_dir / "experiment_matrix.csv", rows)
    write_json(output_dir / "matrix_summary.json", {
        "status": "planned_not_run",
        "matrix_mode": FORMAL_FREEZE_MODE,
        "run_count": len(rows),
        "shared_sft_count": len({row["shared_sft_id"] for row in rows}),
        "methods": methods,
        "tasks": config["tasks"],
        "models": config["models"],
        "budgets": config["budgets"],
        "seeds": list(FORMAL_SEEDS),
        "active_dpo_lambda": active_lambda,
        "training_token_budget": int(config["training_token_budget"]),
        "nonpositive_score_action": nonpositive_action,
        "dpo_beta": float(config.get("dpo_beta", 0.1)),
        **common,
        "shared_sft_manifests": resolved_formal["shared_sft_manifests"],
    })
    return rows


def build_matrix(config_path: str | Path, output_dir: str | Path) -> list[dict[str, Any]]:
    config = read_json(config_path)
    formal = config.get("formal_freeze")
    if formal is not None and formal is not False:
        return _build_formal_matrix(Path(config_path).resolve(), config, Path(output_dir))
    methods = config.get("methods", list(METHODS))
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"Unknown methods: {sorted(unknown)}")
    nonpositive_action = config.get("nonpositive_score_action", "continue")
    if nonpositive_action not in {"continue", "stop"}:
        raise ValueError("nonpositive_score_action must be continue or stop")
    active_lambda = config.get("active_dpo_lambda")
    if ACTIVE_DPO_METHOD in methods:
        if isinstance(active_lambda, bool):
            raise ValueError("active_dpo_lambda must be finite and positive")
        try:
            active_lambda = float(active_lambda)
        except (TypeError, ValueError) as exc:
            raise ValueError("active_dpo_lambda must be finite and positive") from exc
        if not math.isfinite(active_lambda) or active_lambda <= 0:
            raise ValueError("active_dpo_lambda must be finite and positive")
    budgets = config["budgets"]
    rows = []
    for task, model, budget, seed, method in itertools.product(
        config["tasks"], config["models"], budgets, config["seeds"], methods
    ):
        budget_id = str(budget["id"])
        identity = {"task": task, "model": model, "budget_id": budget_id, "seed": int(seed), "method": method}
        if method == ACTIVE_DPO_METHOD:
            identity["active_dpo_lambda"] = active_lambda
        sft_identity = {"task": task, "model": model, "seed": int(seed), "candidate_pool": config["candidate_pool_id"]}
        rows.append({
            "run_id": stable_id("dpo", identity),
            **identity,
            "budget": float(budget["value"]), "cost_unit": budget["unit"],
            "candidate_pool_id": config["candidate_pool_id"],
            "shared_sft_id": stable_id("sft", sft_identity),
            "training_token_budget": int(config["training_token_budget"]),
            "nonpositive_score_action": nonpositive_action,
            "dpo_beta": float(config.get("dpo_beta", 0.1)),
            "status": "pending",
        })
    run_ids = [row["run_id"] for row in rows]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("Run ID collision or duplicate matrix cell")
    output_dir = Path(output_dir)
    write_jsonl(output_dir / "experiment_matrix.jsonl", rows)
    write_csv(output_dir / "experiment_matrix.csv", rows)
    write_json(output_dir / "matrix_summary.json", {
        "status": "planned_not_run", "run_count": len(rows),
        "shared_sft_count": len({row["shared_sft_id"] for row in rows}),
        "methods": methods, "tasks": config["tasks"], "models": config["models"],
        "budgets": budgets, "seeds": config["seeds"],
        "candidate_pool_id": config["candidate_pool_id"],
        "training_token_budget": config["training_token_budget"],
        "nonpositive_score_action": nonpositive_action,
        "dpo_beta": config.get("dpo_beta", 0.1),
    })
    return rows
