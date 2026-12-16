"""Fail-closed GPU preflight and test512 infrastructure-replacement launcher.

Importing this module performs no GPU or experiment operation. GPU probes are
spawned only by ``run_gpu_preflight``. The existing online script is spawned
only by ``run_infrastructure_replacement(..., execute=True)`` after every
incident, archive, frozen-lineage, health, identity, and device check passes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .io_utils import read_json, sha256_file, write_json
from .model_loading import directory_sha256
from .test512_online import (
    TEST512_ONLINE_EXPERIMENT_ID,
    _config_path,
    _execution_for_run,
    _online_paths,
    validate_test512_online_execution_gate,
)
from .vote_collection import _exclusive_run_lock

PREFLIGHT_MANIFEST_TYPE = "independent_physical_gpu_preflight"
REPLACEMENT_MANIFEST_TYPE = "test512_infrastructure_replacement"
DEFAULT_EXCLUDED_DEVICES = (0,)
CHEAP_DEVICE_COUNT = 1
STRONG_DEVICE_COUNT = 4
_SHA256 = re.compile(r"[0-9a-f]{64}")
_INCIDENT_STATUSES = {
    "isolated", "isolated_infrastructure_failure", "infrastructure_failure_isolated",
    "isolated_infrastructure_incident",
}
_ISOLATION_STATUSES = {"isolated", "completed", "completed_isolation", "isolation_completed"}
_MAX_LOG_CHARS = 4000


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _devices(value: str | Iterable[int], label: str, *, allow_empty: bool = False) -> list[int]:
    parts = str(value).split(",") if isinstance(value, str) else list(value)
    if not parts and not allow_empty:
        raise ValueError(f"{label} must contain physical GPU indices")
    output = []
    for part in parts:
        if isinstance(part, bool):
            raise ValueError(f"{label} contains an invalid GPU index")
        text = str(part).strip()
        if not text.isdigit():
            raise ValueError(f"{label} contains an invalid GPU index: {text!r}")
        device = int(text)
        if device in output:
            raise ValueError(f"{label} contains duplicate GPU {device}")
        output.append(device)
    if not output and not allow_empty:
        raise ValueError(f"{label} must contain physical GPU indices")
    return output


def _log_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return str(value)[-_MAX_LOG_CHARS:]


def _stop_probe(process: subprocess.Popen) -> tuple[bool, str, str]:
    try:
        if os.name == "nt":
            process.kill()
        else:
            os.killpg(process.pid, signal.SIGKILL)
    except OSError:
        # Even a failed process-group kill must not abort the remaining cards.
        pass
    try:
        stdout, stderr = process.communicate(timeout=1.0)
        return True, _log_text(stdout), _log_text(stderr)
    except subprocess.TimeoutExpired as exc:
        # An uninterruptible driver wait cannot be reaped safely. Return a
        # timeout record instead of blocking all remaining independent cards.
        return False, _log_text(exc.stdout), _log_text(exc.stderr)
    except Exception as exc:
        return False, "", f"{type(exc).__name__}: {exc}"[:_MAX_LOG_CHARS]


def _probe_card(device: int, timeout_seconds: float, popen_factory) -> dict[str, Any]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(device)
    env["PYJL_GPU_PROBE_PHYSICAL_DEVICE"] = str(device)
    env.pop("PYJL_ONLINE_CHEAP_DEVICES", None)
    env.pop("PYJL_ONLINE_STRONG_DEVICES", None)
    command = [sys.executable, "-m", "budgeted_pref.gpu_card_probe"]
    record = {
        "physical_device": device, "status": "failed", "returncode": None,
        "stdout": "", "stderr": "", "process_reaped": None,
    }
    started = time.perf_counter()
    try:
        process = popen_factory(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env=env, start_new_session=os.name != "nt",
        )
    except Exception as exc:
        record.update({
            "elapsed_seconds": time.perf_counter() - started,
            "error": f"{type(exc).__name__}: {exc}",
        })
        return record
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
        record.update({
            "returncode": process.returncode, "stdout": _log_text(stdout),
            "stderr": _log_text(stderr), "process_reaped": True,
        })
    except subprocess.TimeoutExpired:
        reaped, stdout, stderr = _stop_probe(process)
        record.update({
            "status": "timeout", "returncode": process.returncode,
            "stdout": stdout, "stderr": stderr, "process_reaped": reaped,
            "error": f"GPU probe exceeded {timeout_seconds} seconds",
        })
        return record
    except Exception as exc:
        _stop_probe(process)
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record
    finally:
        record["elapsed_seconds"] = time.perf_counter() - started

    if process.returncode == 0:
        try:
            lines = [line for line in record["stdout"].splitlines() if line.strip()]
            evidence = json.loads(lines[-1])
            if (
                evidence.get("status") != "healthy"
                or evidence.get("physical_device") != device
            ):
                raise ValueError("Probe evidence does not match the requested physical GPU")
            record["status"] = "healthy"
            record["probe_evidence"] = evidence
        except Exception as exc:
            record["error"] = f"Invalid healthy-probe evidence: {type(exc).__name__}: {exc}"
    else:
        record["error"] = f"GPU probe exited with status {process.returncode}"
    return record


def run_gpu_preflight(
    devices: str | Iterable[int], output_path: str | Path, *,
    timeout_seconds: float = 60.0,
    excluded_devices: str | Iterable[int] = DEFAULT_EXCLUDED_DEVICES,
    popen_factory=subprocess.Popen,
) -> dict[str, Any]:
    """Check every eligible card independently, sequentially, and with a timeout."""
    if isinstance(timeout_seconds, bool) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and positive")
    requested = _devices(devices, "devices")
    excluded = _devices(excluded_devices, "excluded_devices", allow_empty=True)
    eligible = [device for device in requested if device not in excluded]
    if not eligible:
        raise ValueError("No eligible GPU remains after applying excluded_devices")
    checks = [_probe_card(device, float(timeout_seconds), popen_factory) for device in eligible]
    healthy = all(check["status"] == "healthy" for check in checks)
    manifest = {
        "schema_version": 1, "manifest_type": PREFLIGHT_MANIFEST_TYPE,
        "status": "completed_all_healthy" if healthy else "completed_with_failures",
        "healthy": healthy, "created_at": _utc_now(),
        "requested_devices": requested, "excluded_devices": excluded,
        "checked_devices": eligible, "timeout_seconds_per_device": float(timeout_seconds),
        "execution": "one_independent_subprocess_per_device_sequential_no_parallelism",
        "checks": checks,
    }
    write_json(output_path, manifest)
    manifest["path"] = str(Path(output_path).resolve())
    manifest["sha256"] = sha256_file(output_path)
    return manifest


def _reference(container: dict[str, Any], key: str, base_dir: Path) -> dict[str, str]:
    aliases = (key, "original_output_archive") if key == "original_output" else (key,)
    for alias in aliases:
        value = container.get(alias)
        if value is None:
            continue
        if isinstance(value, dict):
            raw_path, expected = value.get("path"), value.get("sha256")
        else:
            raw_path, expected = value, container.get(f"{alias}_sha256")
        if not isinstance(raw_path, str) or not raw_path or not isinstance(expected, str) or not _SHA256.fullmatch(expected):
            raise ValueError(f"Incident reference {alias} requires path and lowercase SHA256")
        path = Path(raw_path)
        if not path.is_absolute():
            path = base_dir / path
        return {"path": str(path.resolve()), "sha256": expected}
    raise ValueError(f"Incident/isolation record lacks {key} reference")


def _matching_reference(
    incident: dict[str, Any], isolation: dict[str, Any], key: str, incident_dir: Path,
) -> dict[str, str]:
    left = _reference(incident, key, incident_dir)
    right = _reference(isolation, key, incident_dir)
    if left != right:
        raise ValueError(f"Incident and isolation records differ for {key}")
    return left


def _directory_archive(reference: dict[str, str], label: str, incident_dir: Path) -> Path:
    path = Path(reference["path"])
    try:
        path.relative_to(incident_dir)
    except ValueError as exc:
        raise ValueError(f"{label} must be inside the incident directory") from exc
    if not path.is_dir() or directory_sha256(path) != reference["sha256"]:
        raise ValueError(f"{label} directory hash does not match its incident reference")
    return path


def _current_file_reference(reference: dict[str, str], expected_path: Path, label: str) -> None:
    path = Path(reference["path"])
    if path != expected_path.resolve() or not path.is_file() or sha256_file(path) != reference["sha256"]:
        raise ValueError(f"{label} path/hash differs from the frozen current file")


def _incident_run(incident: dict[str, Any]) -> dict[str, Any]:
    run = incident.get("scientific_run", incident.get("run", incident))
    if not isinstance(run, dict):
        raise ValueError("Incident scientific run identity must be an object")
    for field in ("run_id", "seed", "method", "budget_id"):
        if field not in run:
            raise ValueError(f"Incident scientific run lacks {field}")
    if isinstance(run["seed"], bool) or not isinstance(run["seed"], int):
        raise ValueError("Incident scientific run seed must be an integer")
    return run


def _incident_output_dir(incident: dict[str, Any], isolation: dict[str, Any]) -> Path:
    left = incident.get("original_output_dir", incident.get("output_dir"))
    right = isolation.get("original_output_dir", isolation.get("output_dir"))
    if not isinstance(left, str) or left != right:
        raise ValueError("Incident and isolation records must agree on original_output_dir")
    return Path(left).resolve()


def _validate_incident_binding(
    incident_path: Path, isolation_path: Path,
    incident: dict[str, Any], isolation: dict[str, Any],
) -> None:
    if incident.get("status") not in _INCIDENT_STATUSES:
        raise ValueError("Incident manifest does not declare an isolated infrastructure failure")
    if isolation.get("status") not in _ISOLATION_STATUSES:
        raise ValueError("Isolation record does not declare completed isolation")
    incident_id = incident.get("incident_id")
    if not isinstance(incident_id, str) or not incident_id or isolation.get("incident_id") != incident_id:
        raise ValueError("Incident and isolation incident_id values differ")
    incident_hash, isolation_hash = sha256_file(incident_path), sha256_file(isolation_path)
    bindings = []
    if "incident_manifest_sha256" in isolation:
        if isolation["incident_manifest_sha256"] != incident_hash:
            raise ValueError("Isolation record incident manifest hash mismatch")
        bindings.append(True)
    if "isolation_record_sha256" in incident:
        if incident["isolation_record_sha256"] != isolation_hash:
            raise ValueError("Incident manifest isolation record hash mismatch")
        bindings.append(True)
    if not bindings:
        raise ValueError("Incident and isolation records lack a cryptographic cross-binding")


def _legacy_absolute_path(value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value or not Path(value).is_absolute():
        raise ValueError(f"Legacy v1 {label} requires an absolute path")
    return Path(value).resolve()


def _legacy_positive_pid(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Legacy v1 {label} must be a positive integer PID")
    return value


def _legacy_hash(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"Legacy v1 {label} requires a lowercase SHA256")
    return value


def _validate_legacy_v1_incident(
    incident: dict[str, Any], isolation: dict[str, Any], incident_dir: Path,
    paths: dict[str, Path],
) -> dict[str, Any]:
    """Authenticate the original, pathless-hash v1 evidence without modifying it."""
    if (
        incident.get("schema_version") != 1 or isolation.get("schema_version") != 1
        or incident.get("incident_status") != "observed_process_not_yet_terminated"
        or incident.get("incident_type") != "gpu_driver_or_engine_uninterruptible_hang"
        or isolation.get("replacement_status") != "blocked_until_cuda_driver_recovers"
        or isolation.get("archive_and_isolated_files_match") is not True
        or isolation.get("frozen_config_change_allowed") is not False
        or incident.get("known_cost_is_lower_bound_only") is not True
        or incident.get("unaccounted_external_cost_possible") is not True
    ):
        raise ValueError("Legacy v1 incident/isolation status or cost/config safeguards differ")
    if incident.get("incident_id") != incident_dir.name:
        raise ValueError("Legacy v1 incident_id is not bound to incident_dir")

    parent_pid = _legacy_positive_pid(incident.get("original_pid"), "original_pid")
    engine_pid = _legacy_positive_pid(incident.get("engine_pid"), "engine_pid")
    if (
        _legacy_positive_pid(isolation.get("original_parent_pid"), "original_parent_pid") != parent_pid
        or _legacy_positive_pid(isolation.get("orphaned_engine_pid"), "orphaned_engine_pid") != engine_pid
        or parent_pid == engine_pid or isolation.get("original_parent_running") is not False
    ):
        raise ValueError("Legacy v1 PID binding or original-parent termination evidence is invalid")

    original_output_dir = _legacy_absolute_path(incident.get("original_output_dir"), "original_output_dir")
    original_archive = _legacy_absolute_path(incident.get("archived_output_dir"), "archived_output_dir")
    isolated = _legacy_absolute_path(isolation.get("original_output_moved_to"), "original_output_moved_to")
    if original_archive != incident_dir / "original_output" or isolated != incident_dir / "isolated_live_output":
        raise ValueError("Legacy v1 archive/isolated paths are not bound to incident_dir")
    if not original_archive.is_dir() or not isolated.is_dir():
        raise ValueError("Legacy v1 original and isolated output directories must exist")

    identity = {
        "run_id": incident.get("scientific_run_id"), "seed": incident.get("seed"),
        "method": incident.get("method"), "budget_id": incident.get("budget_id"),
    }
    if not isinstance(identity["run_id"], str) or not identity["run_id"]:
        raise ValueError("Legacy v1 scientific_run_id is required")
    if isinstance(identity["seed"], bool) or not isinstance(identity["seed"], int):
        raise ValueError("Legacy v1 seed must be an integer")
    for field in ("method", "budget_id"):
        if not isinstance(identity[field], str) or not identity[field]:
            raise ValueError(f"Legacy v1 {field} is required")

    config_path = _legacy_absolute_path(incident.get("config_path"), "config_path")
    expected_config = _config_path(paths, identity["seed"], identity["budget_id"], identity["method"]).resolve()
    config_hash = _legacy_hash(incident.get("config_sha256"), "config_sha256")
    if config_path != expected_config or not config_path.is_file() or sha256_file(config_path) != config_hash:
        raise ValueError("Legacy v1 frozen config path/hash mismatch")
    generated_ref = {
        "path": str(paths["generated_configs"].resolve()),
        "sha256": _legacy_hash(incident.get("generated_configs_sha256"), "generated_configs_sha256"),
    }
    confirmation_ref = {
        "path": str(paths["confirmation_evaluation"].resolve()),
        "sha256": _legacy_hash(incident.get("confirmation_evaluation_sha256"), "confirmation_evaluation_sha256"),
    }

    entries = incident.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Legacy v1 incident files must be a nonempty list")
    archived_entries = {}
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("archive_matches") is not True:
            raise ValueError("Legacy v1 file entry does not attest archive_matches")
        archived_path = _legacy_absolute_path(entry.get("archived_path"), "files.archived_path")
        source_path = _legacy_absolute_path(entry.get("source_path"), "files.source_path")
        try:
            archived_path.relative_to(incident_dir)
        except ValueError as exc:
            raise ValueError("Legacy v1 archived file escapes incident_dir") from exc
        file_hash = _legacy_hash(entry.get("sha256"), "files.sha256")
        if _legacy_hash(entry.get("archive_sha256"), "files.archive_sha256") != file_hash:
            raise ValueError("Legacy v1 source/archive file hashes differ")
        size = entry.get("size_bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError("Legacy v1 file size must be a nonnegative integer")
        if not archived_path.is_file() or archived_path.stat().st_size != size or sha256_file(archived_path) != file_hash:
            raise ValueError(f"Legacy v1 archived file is missing or does not match: {archived_path.name}")
        if archived_path in archived_entries:
            raise ValueError("Legacy v1 duplicate archived file entry")
        try:
            relative = archived_path.relative_to(original_archive)
        except ValueError:
            # The real v1 also archives original.log directly in incident_dir.
            if archived_path.parent != incident_dir:
                raise ValueError("Legacy v1 non-output archive must be directly inside incident_dir")
            continue
        if source_path != original_output_dir / relative:
            raise ValueError("Legacy v1 source_path is not bound to original_output_dir")
        archived_entries[relative.as_posix()] = (entry, file_hash)

    required = {"online_execution_config.json", "online_checkpoint.json", "allocation_trace.jsonl"}
    if not required.issubset(archived_entries):
        raise ValueError("Legacy v1 evidence lacks execution, checkpoint, or trace files")
    actual_original = {
        path.relative_to(original_archive).as_posix()
        for path in original_archive.rglob("*") if path.is_file()
    }
    actual_isolated = {
        path.relative_to(isolated).as_posix() for path in isolated.rglob("*") if path.is_file()
    }
    if actual_original != set(archived_entries) or actual_isolated != set(archived_entries):
        raise ValueError("Legacy v1 archived/isolated file coverage differs from the evidence list")

    checks = isolation.get("checks")
    if not isinstance(checks, list):
        raise ValueError("Legacy v1 isolation checks must be a list")
    checked = {}
    for check in checks:
        if (
            not isinstance(check, dict) or check.get("isolated_exists") is not True
            or check.get("sha256_matches") is not True
        ):
            raise ValueError("Legacy v1 isolation check does not attest existence and hash equality")
        relative = check.get("relative_path")
        if (
            not isinstance(relative, str) or not relative or Path(relative).is_absolute()
            or ".." in Path(relative).parts or Path(relative).as_posix() != relative
            or relative in checked
        ):
            raise ValueError("Legacy v1 isolation check has an unsafe or duplicate relative_path")
        checked[relative] = check
    if set(checked) != set(archived_entries):
        raise ValueError("Legacy v1 isolation checks do not cover exactly the archived output files")
    for relative, (_, expected_hash) in archived_entries.items():
        original_file = original_archive / relative
        isolated_file = isolated / relative
        if (
            sha256_file(original_file) != expected_hash
            or not isolated_file.is_file() or sha256_file(isolated_file) != expected_hash
        ):
            raise ValueError(f"Legacy v1 original/isolated file hash mismatch: {relative}")
    original_hash, isolated_hash = directory_sha256(original_archive), directory_sha256(isolated)
    if original_hash != isolated_hash:
        raise ValueError("Legacy v1 current original/isolated directory hashes differ")
    return {
        "identity": identity, "original_output_dir": original_output_dir,
        "original_archive": original_archive,
        "original_ref": {"path": str(original_archive), "sha256": original_hash},
        "isolated_ref": {"path": str(isolated), "sha256": isolated_hash},
        "generated_ref": generated_ref, "confirmation_ref": confirmation_ref,
        "config_path": config_path, "config_sha256": config_hash,
        "pid_binding": {
            "original_parent_pid": parent_pid, "orphaned_engine_pid": engine_pid,
            "original_parent_running": False,
        },
        "verified_output_file_count": len(archived_entries),
    }


def _healthy_devices(preflight_path: Path, targets: list[int]) -> dict[str, str]:
    preflight = read_json(preflight_path)
    if (
        preflight.get("schema_version") != 1
        or preflight.get("manifest_type") != PREFLIGHT_MANIFEST_TYPE
        or preflight.get("status") != "completed_all_healthy"
        or preflight.get("healthy") is not True
        or 0 not in preflight.get("excluded_devices", [])
    ):
        raise ValueError("Replacement requires an all-healthy preflight manifest that excludes GPU0")
    checks = preflight.get("checks", [])
    if not isinstance(checks, list) or any(
        not isinstance(check, dict) or check.get("status") != "healthy"
        or not isinstance(check.get("physical_device"), int) or check["physical_device"] == 0
        for check in checks
    ):
        raise ValueError("Preflight contains a missing, failed, or GPU0 health record")
    healthy = {check["physical_device"] for check in checks}
    if len(healthy) != len(checks) or not set(targets).issubset(healthy):
        raise ValueError("Preflight does not cover every replacement device exactly once")
    return {"path": str(preflight_path.resolve()), "sha256": sha256_file(preflight_path)}


def _replacement_devices(
    execution: dict[str, Any], cheap: str | Iterable[int], strong: str | Iterable[int],
) -> tuple[list[int], list[int]]:
    cheap_devices = _devices(cheap, "cheap_devices")
    strong_devices = _devices(strong, "strong_devices")
    if len(cheap_devices) != CHEAP_DEVICE_COUNT or len(strong_devices) != STRONG_DEVICE_COUNT:
        raise ValueError("Replacement requires exactly one cheap GPU and four strong GPUs")
    if 0 in cheap_devices + strong_devices or set(cheap_devices) & set(strong_devices):
        raise ValueError("Replacement devices must be disjoint and must not include GPU0")
    judges = execution.get("judges", {})
    for judge_id, expected in (("cheap", CHEAP_DEVICE_COUNT), ("strong", STRONG_DEVICE_COUNT)):
        actual = judges.get(judge_id, {}).get("tensor_parallel_size", 1)
        if actual != expected:
            raise ValueError(f"Frozen {judge_id} tensor parallelism does not match replacement devices")
    return cheap_devices, strong_devices


def _incident_cost(incident: dict[str, Any], archive: Path) -> tuple[float, list[str]]:
    values, sources = [], []
    for key in (
        "original_cost_lower_bound_gpu_hours", "cost_lower_bound_gpu_hours",
        "known_spent_gpu_hours", "spent_gpu_hours", "spent",
    ):
        if key in incident:
            value = incident[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("Incident original cost lower bound must be finite and nonnegative")
            values.append(float(value))
            sources.append(f"incident_manifest.{key}")
            break
    checkpoint_path = archive / "online_checkpoint.json"
    if checkpoint_path.is_file():
        checkpoint = read_json(checkpoint_path)
        value = checkpoint.get("spent")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("Archived online checkpoint has an invalid spent lower bound")
        values.append(float(value))
        sources.append("original_output/online_checkpoint.json:spent")
    if not values:
        raise ValueError("Incident lacks an original cost lower bound")
    return max(values), sources


def _replacement_command(root: Path, run: dict[str, Any]) -> list[str]:
    script = root / "code/scripts/run_test512_online.py"
    if not script.is_file():
        raise ValueError(f"Existing online entry point is missing: {script}")
    return [
        sys.executable, str(script.resolve()), "--root", str(root.resolve()),
        "--seed", str(run["seed"]), "--only", run["method"],
        "--budget-id", run["budget_id"], "--allow-online-test512",
    ]


def validate_infrastructure_replacement(
    root: str | Path, incident_dir: str | Path, preflight_manifest: str | Path,
    cheap_devices: str | Iterable[int], strong_devices: str | Iterable[int], *,
    allow_infrastructure_replacement: bool = False,
    replacement_id: str | None = None,
    gate_validator=validate_test512_online_execution_gate,
) -> dict[str, Any]:
    """Validate every launch precondition without creating output or starting work."""
    if allow_infrastructure_replacement is not True:
        raise ValueError("Infrastructure replacement requires explicit --allow-infrastructure-replacement")
    root = Path(root).resolve()
    incident_dir = Path(incident_dir).resolve()
    if not incident_dir.is_dir():
        raise ValueError("Incident directory does not exist")
    incident_path, isolation_path = incident_dir / "incident_manifest.json", incident_dir / "isolation_record.json"
    incident, isolation = read_json(incident_path), read_json(isolation_path)
    paths = _online_paths(root)
    legacy_schema = "incident_status" in incident or "original_parent_running" in isolation
    legacy_details = None
    if legacy_schema:
        if "status" in incident or "original_output" in incident or "generated_configs" in incident:
            raise ValueError("Mixed legacy/current incident schemas are not accepted")
        legacy_details = _validate_legacy_v1_incident(incident, isolation, incident_dir, paths)
        identity = legacy_details["identity"]
        original_output_dir = legacy_details["original_output_dir"]
        original_archive = legacy_details["original_archive"]
        original_ref = legacy_details["original_ref"]
        isolated_ref = legacy_details["isolated_ref"]
        generated_ref = legacy_details["generated_ref"]
        confirmation_ref = legacy_details["confirmation_ref"]
    else:
        _validate_incident_binding(incident_path, isolation_path, incident, isolation)
        original_ref = _matching_reference(incident, isolation, "original_output", incident_dir)
        isolated_ref = _matching_reference(incident, isolation, "isolated_live_output", incident_dir)
        if original_ref["sha256"] != isolated_ref["sha256"]:
            raise ValueError("Original archive and isolated live output hashes differ")
        original_archive = _directory_archive(original_ref, "original_output", incident_dir)
        _directory_archive(isolated_ref, "isolated_live_output", incident_dir)
        original_output_dir = _incident_output_dir(incident, isolation)
        generated_ref = _reference(incident, "generated_configs", incident_dir)
        confirmation_ref = _reference(incident, "confirmation_evaluation", incident_dir)
        identity = _incident_run(incident)
    if original_output_dir.exists():
        raise ValueError("Original output_dir still exists; replacement would look like a resume")

    _current_file_reference(generated_ref, paths["generated_configs"], "generated configs")
    _current_file_reference(confirmation_ref, paths["confirmation_evaluation"], "confirmation evaluation")
    generated = read_json(paths["generated_configs"])
    matches = [
        run for run in generated.get("runs", [])
        if all(run.get(field) == identity[field] for field in ("run_id", "seed", "method", "budget_id"))
    ]
    if len(matches) != 1:
        raise ValueError("Incident scientific run is not uniquely present in generated configs")
    run = matches[0]
    if run.get("experiment_id") != TEST512_ONLINE_EXPERIMENT_ID:
        raise ValueError("Incident run is not test512_online")
    if Path(run.get("output_dir", "")).resolve() != original_output_dir:
        raise ValueError("Incident original output_dir differs from the scientific frozen run")
    if legacy_details and (
        Path(run.get("config_path", "")).resolve() != legacy_details["config_path"]
        or run.get("config_sha256") != legacy_details["config_sha256"]
    ):
        raise ValueError("Legacy v1 config identity differs from the generated scientific run")

    archived_execution = read_json(original_archive / "online_execution_config.json")
    if any(archived_execution.get(field) != identity[field] for field in ("run_id", "seed", "method", "budget_id")):
        raise ValueError("Archived execution config scientific identity differs from the incident")
    if (
        archived_execution.get("test512_generated_configs_sha256") != generated_ref["sha256"]
        or archived_execution.get("test512_confirmation_evaluation_sha256") != confirmation_ref["sha256"]
        or Path(archived_execution.get("test512_generated_configs_path", "")).resolve() != paths["generated_configs"].resolve()
        or Path(archived_execution.get("test512_confirmation_evaluation_path", "")).resolve() != paths["confirmation_evaluation"].resolve()
    ):
        raise ValueError("Archived execution config frozen generated/confirmation lineage mismatch")
    expected_execution = _execution_for_run(paths, run)
    if archived_execution != expected_execution:
        raise ValueError("Archived execution config differs from the current frozen configuration")
    cheap, strong = _replacement_devices(archived_execution, cheap_devices, strong_devices)
    targets = cheap + strong
    preflight_ref = _healthy_devices(Path(preflight_manifest).resolve(), targets)
    gate = gate_validator(archived_execution)
    if gate.get("status") != "passed" or gate.get("run_id") != run["run_id"]:
        raise ValueError("Existing test512 online execution gate did not pass for replacement")
    cost_lower_bound, cost_sources = _incident_cost(incident, original_archive)
    replacement_id = replacement_id or "replacement_" + uuid.uuid4().hex[:16]
    if not re.fullmatch(r"replacement_[A-Za-z0-9_-]+", replacement_id):
        raise ValueError("replacement_id has an invalid format")
    command = _replacement_command(root, run)
    prepared_ref = {
        "path": str(Path(run["config_path"]).resolve()), "sha256": sha256_file(run["config_path"]),
    }
    if legacy_details and (
        prepared_ref["path"] != str(legacy_details["config_path"])
        or prepared_ref["sha256"] != legacy_details["config_sha256"]
    ):
        raise ValueError("Legacy v1 prepared config hash changed during validation")
    incident_sha256, isolation_sha256 = sha256_file(incident_path), sha256_file(isolation_path)
    return {
        "schema_version": 1, "manifest_type": REPLACEMENT_MANIFEST_TYPE,
        "status": "validated_not_started", "created_at": _utc_now(),
        "replacement_id": replacement_id, "execution_mode": "infrastructure_replacement",
        "is_resume": False, "automatic_parallelism": False,
        "incident": {
            "incident_id": incident["incident_id"], "path": str(incident_path),
            "evidence_schema": "legacy_pathless_hash_v1" if legacy_details else "path_hash_reference_v1",
            "incident_manifest_sha256": incident_sha256,
            "isolation_record_path": str(isolation_path),
            "isolation_record_sha256": isolation_sha256,
            "current_file_cross_proof": {
                "incident_manifest_sha256": incident_sha256,
                "isolation_record_sha256": isolation_sha256,
                "rule": "current_file_sha256_at_validation_no_original_json_modified",
            },
            "original_output_archive": original_ref, "isolated_live_output": isolated_ref,
            **({
                "legacy_v1": {
                    "pid_binding": legacy_details["pid_binding"],
                    "verified_output_file_count": legacy_details["verified_output_file_count"],
                },
            } if legacy_details else {}),
        },
        "scientific_run": {
            key: run[key] for key in (
                "experiment_id", "run_id", "seed", "method", "budget_id", "variant_id",
                "online_budget", "online_budget_fingerprint", "output_dir",
            ) if key in run
        },
        "original_output_dir_nonexistent_before_launch": True,
        "fresh_execution": {
            "inherits_original_trace": False, "inherited_trace_count": 0,
            "inherits_original_checkpoint": False, "inherits_original_ledger": False,
            "output_dir": str(original_output_dir),
        },
        "original_incident_cost": {
            "lower_bound_gpu_hours": cost_lower_bound, "exact_total_known": False,
            "sources": cost_sources, "included_in_replacement_ledger": False,
            "treatment": "lower_bound_only_never_merge_into_replacement_ledger",
        },
        "replacement_ledger": {
            "initial_cost_gpu_hours": 0.0, "inherits_original_cost": False,
            "created_by": "code/scripts/run_test512_online.py",
        },
        "frozen_lineage": {
            "prepared_config": prepared_ref, "generated_configs": generated_ref,
            "confirmation_evaluation": confirmation_ref,
            "gate_status": gate["status"], "test_labels_read": False,
        },
        "preflight_manifest": preflight_ref,
        "device_mapping": {
            "CUDA_VISIBLE_DEVICES": ",".join(str(device) for device in targets),
            "PYJL_ONLINE_CHEAP_DEVICES": ",".join(str(device) for device in cheap),
            "PYJL_ONLINE_STRONG_DEVICES": ",".join(str(device) for device in strong),
            "physical_gpu0_used": False,
        },
        "launch": {"cwd": str(root), "command": command, "shell": False},
    }


def _write_launch_failure(path: Path, manifest: dict[str, Any], error: Exception) -> None:
    manifest.update({
        "status": "launch_failed", "launch_error": f"{type(error).__name__}: {error}",
        "failed_at": _utc_now(),
    })
    write_json(path, manifest)


def run_infrastructure_replacement(
    root: str | Path, incident_dir: str | Path, preflight_manifest: str | Path,
    cheap_devices: str | Iterable[int], strong_devices: str | Iterable[int], *,
    allow_infrastructure_replacement: bool = False, execute: bool = False,
    manifest_path: str | Path | None = None, replacement_id: str | None = None,
    gate_validator=validate_test512_online_execution_gate,
    popen_factory=subprocess.Popen,
) -> dict[str, Any]:
    """Validate, attest, and optionally foreground-launch exactly one fresh run."""
    incident_dir = Path(incident_dir).resolve()
    with _exclusive_run_lock(incident_dir / "infrastructure_replacement.lock"):
        manifest = validate_infrastructure_replacement(
            root, incident_dir, preflight_manifest, cheap_devices, strong_devices,
            allow_infrastructure_replacement=allow_infrastructure_replacement,
            replacement_id=replacement_id, gate_validator=gate_validator,
        )
        destination = Path(manifest_path).resolve() if manifest_path else (
            incident_dir / "replacements" / f"{manifest['replacement_id']}.json"
        )
        if destination.exists():
            raise ValueError(f"Replacement manifest already exists: {destination}")
        manifest["manifest_path"] = str(destination)
        write_json(destination, manifest)
        if not execute:
            return manifest
        output_dir = Path(manifest["fresh_execution"]["output_dir"])
        if output_dir.exists():
            error = ValueError("output_dir appeared after validation; refusing to launch a resume")
            _write_launch_failure(destination, manifest, error)
            raise error
        env = os.environ.copy()
        for key in (
            "CUDA_VISIBLE_DEVICES", "PYJL_ONLINE_CHEAP_DEVICES", "PYJL_ONLINE_STRONG_DEVICES",
        ):
            env[key] = manifest["device_mapping"][key]
        env["PYJL_INFRASTRUCTURE_REPLACEMENT_ID"] = manifest["replacement_id"]
        env["PYJL_INFRASTRUCTURE_REPLACEMENT_MANIFEST"] = str(destination)
        try:
            process = popen_factory(
                manifest["launch"]["command"], cwd=manifest["launch"]["cwd"], env=env,
                shell=False, start_new_session=os.name != "nt",
            )
        except Exception as exc:
            _write_launch_failure(destination, manifest, exc)
            raise
        manifest.update({
            "status": "replacement_process_running", "pid": process.pid,
            "started_at": _utc_now(),
        })
        write_json(destination, manifest)
        returncode = process.wait()
        manifest["returncode"] = returncode
        manifest["finished_at"] = _utc_now()
        try:
            for key in ("prepared_config", "generated_configs", "confirmation_evaluation"):
                reference = manifest["frozen_lineage"][key]
                if sha256_file(reference["path"]) != reference["sha256"]:
                    raise ValueError(f"Frozen {key} changed during replacement execution")
        except Exception as exc:
            manifest["status"] = "replacement_lineage_validation_failed"
            manifest["lineage_error"] = f"{type(exc).__name__}: {exc}"
            write_json(destination, manifest)
            raise
        manifest["status"] = "replacement_process_completed" if returncode == 0 else "replacement_process_failed"
        write_json(destination, manifest)
        return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Independent GPU preflight and fail-closed test512 replacement")
    subparsers = parser.add_subparsers(dest="command", required=True)
    preflight = subparsers.add_parser("preflight")
    preflight.add_argument("--devices", required=True, help="Comma-separated physical GPUs; GPU0 is excluded by default")
    preflight.add_argument("--exclude-devices", default="0")
    preflight.add_argument("--timeout-seconds", type=float, default=60.0)
    preflight.add_argument("--output", required=True)
    replacement = subparsers.add_parser("replacement")
    replacement.add_argument("--root", default="/97/fr/human-synthetic-ext")
    replacement.add_argument("--incident-dir", required=True)
    replacement.add_argument("--preflight-manifest", required=True)
    replacement.add_argument("--cheap-devices", required=True)
    replacement.add_argument("--strong-devices", required=True)
    replacement.add_argument("--allow-infrastructure-replacement", action="store_true")
    replacement.add_argument("--execute", action="store_true", help="Actually invoke run_test512_online.py after validation")
    replacement.add_argument("--manifest-path")
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "preflight":
            result = run_gpu_preflight(
                args.devices, args.output, timeout_seconds=args.timeout_seconds,
                excluded_devices=args.exclude_devices,
            )
        else:
            result = run_infrastructure_replacement(
                args.root, args.incident_dir, args.preflight_manifest,
                args.cheap_devices, args.strong_devices,
                allow_infrastructure_replacement=args.allow_infrastructure_replacement,
                execute=args.execute, manifest_path=args.manifest_path,
            )
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.command == "preflight" and not result["healthy"]:
        return 1
    if args.command == "replacement" and result["status"] == "replacement_process_failed":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
