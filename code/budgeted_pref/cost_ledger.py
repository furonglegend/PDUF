"""Auditable run-level costs with explicit offline/online accounting boundaries."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .io_utils import read_json, sha256_file

ALLOCATION_COMPONENTS = (
    "revealed_judging_votes",
    "invalid_generation",
    "model_loading",
    "logit_sensitivity",
    "gradient_sensitivity",
    "controller",
    "selection",
)
COMPONENTS = ALLOCATION_COMPONENTS + (
    "training_model_loading",
    "dpo_training",
    "final_judging",
    "common_one_time",
)
RESPONSE_GENERATION_COMPONENTS = (
    "response_model_loading",
    "response_generation",
    "response_model_unloading",
)
ACTIVE_DPO_METHOD = "active_dpo_strong_vote_adapted"
GRADIENT_METHODS = {
    "sensitivity_only", "update_risk", "strong_posterior_update_risk",
    "strong_static_update_risk", "posterior_first_random_second_cap2", ACTIVE_DPO_METHOD,
}
LOGIT_METHODS = {"sharp_adapted", "w_sharp_adapted"}
TOLERANCE = 1e-9


def _nonnegative(value: Any, field: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{field} must be a finite nonnegative number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite nonnegative number") from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{field} must be a finite nonnegative number")
    return result


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-9, abs_tol=TOLERANCE)


def _common_cost(value: dict[str, Any] | None) -> tuple[dict[str, Any], float]:
    empty = {
        "total_cost": 0.0,
        "amortization_rule": "none",
        "run_count": 1,
        "allocated_cost": 0.0,
    }
    if value is None:
        return empty, 0.0
    rule = value.get("amortization_rule")
    if rule == "none":
        total = _nonnegative(value.get("total_cost"), "common_one_time.total_cost")
        allocated = _nonnegative(value.get("allocated_cost"), "common_one_time.allocated_cost")
        if total != 0 or allocated != 0 or value.get("run_count") != 1:
            raise ValueError("common_one_time rule none requires zero total/allocated cost and run_count=1")
        return empty, 0.0
    total = _nonnegative(value.get("total_cost"), "common_one_time.total_cost")
    if rule != "equal_share_across_runs":
        raise ValueError("common_one_time.amortization_rule must be equal_share_across_runs")
    run_count = value.get("run_count")
    if not isinstance(run_count, int) or isinstance(run_count, bool) or run_count <= 0:
        raise ValueError("common_one_time.run_count must be a positive integer")
    allocated = total / run_count
    if "allocated_cost" in value and not _close(_nonnegative(value["allocated_cost"], "common_one_time.allocated_cost"), allocated):
        raise ValueError("common_one_time.allocated_cost does not match total_cost / run_count")
    return {
        "total_cost": total,
        "amortization_rule": rule,
        "run_count": run_count,
        "allocated_cost": allocated,
    }, allocated


def build_run_ledger(
    run_id: str,
    method: str,
    cost_unit: str,
    *,
    execution_mode: str,
    controller_seconds: float,
    controller_cost_per_second: float,
    components: dict[str, Any] | None = None,
    sensitivity_mode: str = "none",
    common_one_time: dict[str, Any] | None = None,
    offline_replay: dict[str, Any] | None = None,
    sources: dict[str, Any] | None = None,
    v_update_seconds: float | None = None,
    run_metadata: dict[str, Any] | None = None,
    comparison_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a complete ledger; controller time always has an explicit price."""
    if run_metadata is not None and not isinstance(run_metadata, dict):
        raise ValueError("run_metadata must be an object")
    if comparison_manifest is not None and not isinstance(comparison_manifest, dict):
        raise ValueError("comparison_manifest must be an object")
    seconds = _nonnegative(controller_seconds, "controller_seconds")
    rate = _nonnegative(controller_cost_per_second, "controller_cost_per_second")
    if rate <= 0:
        raise ValueError("controller_cost_per_second must be positive; controller time is not free by default")
    if method == ACTIVE_DPO_METHOD and v_update_seconds is None:
        raise ValueError("Active adapted runs must measure controller V-update seconds")
    if method != ACTIVE_DPO_METHOD and v_update_seconds is not None:
        raise ValueError("v_update_seconds applies only to active_dpo_strong_vote_adapted")
    v_updates = None if v_update_seconds is None else _nonnegative(v_update_seconds, "v_update_seconds")
    if v_updates is not None and v_updates > seconds + TOLERANCE:
        raise ValueError("V-update seconds cannot exceed total controller seconds")
    response_requested = any(name in (components or {}) for name in RESPONSE_GENERATION_COMPONENTS)
    values = {name: 0.0 for name in COMPONENTS}
    if response_requested:
        values.update({name: 0.0 for name in RESPONSE_GENERATION_COMPONENTS})
    for name, value in (components or {}).items():
        if name not in values:
            raise ValueError(f"Unknown cost component {name}")
        values[name] = _nonnegative(value, f"components.{name}")
    measured_controller = seconds * rate
    if (components or {}).get("controller") is not None and not _close(values["controller"], measured_controller):
        raise ValueError("controller component does not match seconds * controller_cost_per_second")
    values["controller"] = measured_controller
    common, allocated = _common_cost(common_one_time)
    values["common_one_time"] = allocated
    allocation = sum(values[name] for name in ALLOCATION_COMPONENTS)
    training = values["training_model_loading"] + values["dpo_training"]
    total = sum(values.values())
    if execution_mode not in {"offline_replay", "online"}:
        raise ValueError("execution_mode must be offline_replay or online")
    if execution_mode == "offline_replay":
        replay = {
            "full_vote_bank_collection_cost": None,
            "full_vote_bank_invalid_generation_cost": None,
            "counterfactual_revealed_vote_cost": values["revealed_judging_votes"],
            "online_execution_cost": None,
            "wall_clock_savings_claim": False,
            **(offline_replay or {}),
        }
        if replay["online_execution_cost"] is not None or replay["wall_clock_savings_claim"] is not False:
            raise ValueError("Offline replay cannot report online execution cost or wall-clock savings")
        if not _close(_nonnegative(replay["counterfactual_revealed_vote_cost"], "counterfactual_revealed_vote_cost"), values["revealed_judging_votes"]):
            raise ValueError("counterfactual revealed-vote cost does not match its component")
        for field in ("full_vote_bank_collection_cost", "full_vote_bank_invalid_generation_cost"):
            if replay[field] is not None:
                replay[field] = _nonnegative(replay[field], field)
    else:
        if offline_replay is not None:
            raise ValueError("An online ledger cannot reuse offline_replay totals as measured execution")
        replay = None
    ledger = {
        "schema_version": 1,
        "status": "complete",
        "run_id": str(run_id),
        "method": method,
        "cost_unit": cost_unit,
        "execution_mode": execution_mode,
        "components": values,
        "controller_measurement": {
            "seconds": seconds,
            "cost_per_second": rate,
            "cost": measured_controller,
            "rule": "measured_controller_seconds_times_explicit_cost_per_second",
            "v_update_seconds": v_updates,
            "v_update_cost": None if v_updates is None else v_updates * rate,
            "v_update_included_in_controller": method == ACTIVE_DPO_METHOD,
        },
        "sensitivity_mode": sensitivity_mode,
        "common_one_time": common,
        "totals": {
            "allocation_cost": allocation,
            "judging_cost": values["final_judging"],
            "training_cost": training,
            "total_cost": total,
            **({
                "response_generation_cost": sum(values[name] for name in RESPONSE_GENERATION_COMPONENTS),
            } if response_requested else {}),
        },
        "offline_replay": replay,
        "sources": sources or {},
        "run_metadata": run_metadata or {},
        "comparison_manifest": comparison_manifest or {},
    }
    validate_run_ledger(ledger, expected_run_id=str(run_id), expected_method=method, expected_cost_unit=cost_unit, check_sources=False)
    return ledger


def collection_costs(manifest: dict[str, Any]) -> dict[str, float]:
    """Read complete vote-bank costs, including invalid outputs and model loads."""
    if manifest.get("status") != "completed":
        raise ValueError("Collection manifest is not complete")
    valid = _nonnegative(manifest.get("measured_valid_generation_gpu_hours"), "measured_valid_generation_gpu_hours")
    invalid = _nonnegative(manifest.get("measured_invalid_generation_gpu_hours"), "measured_invalid_generation_gpu_hours")
    loading = _nonnegative(manifest.get("measured_model_load_gpu_hours"), "measured_model_load_gpu_hours")
    generation = _nonnegative(manifest.get("measured_generation_gpu_hours"), "measured_generation_gpu_hours")
    total = _nonnegative(manifest.get("measured_total_gpu_hours"), "measured_total_gpu_hours")
    if not _close(valid + invalid, generation) or not _close(generation + loading, total):
        raise ValueError("Collection manifest generation/loading costs do not reconcile")
    return {"valid_generation": valid, "invalid_generation": invalid, "model_loading": loading, "total": total}


def _source(payload: dict[str, Any], name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    reference = payload["sources"].get(name)
    if reference is None:
        raise ValueError(f"Missing {name} source reference")
    path = Path(reference["path"])
    if reference.get("sha256") != sha256_file(path):
        raise ValueError(f"{name} source hash does not match the ledger")
    return read_json(path), reference


def reconcile_sources(ledger: dict[str, Any]) -> None:
    """Cross-check embedded costs against hashed stage summaries/manifests."""
    sources = ledger.get("sources", {})
    if not isinstance(sources, dict):
        raise ValueError("Cost ledger sources must be an object")
    components = ledger["components"]
    if "sensitivity_summary" in sources:
        summary, _ = _source(ledger, "sensitivity_summary")
        if summary.get("status") != "completed" or summary.get("mode") != ledger["sensitivity_mode"]:
            raise ValueError("Sensitivity summary status/mode does not match the ledger")
        if summary.get("cost_unit") != ledger["cost_unit"]:
            raise ValueError("Sensitivity summary cost unit does not match the ledger")
        if not _close(_nonnegative(summary.get("measured_logit_gpu_hours"), "sensitivity logit cost"), components["logit_sensitivity"]):
            raise ValueError("Sensitivity logit cost does not reconcile")
        if not _close(_nonnegative(summary.get("measured_gradient_gpu_hours"), "sensitivity gradient cost"), components["gradient_sensitivity"]):
            raise ValueError("Sensitivity gradient cost does not reconcile")
        model_load = _nonnegative(summary.get("measured_model_load_gpu_hours"), "sensitivity model load cost")
        if components["model_loading"] + TOLERANCE < model_load:
            raise ValueError("Sensitivity model-loading cost is omitted from the ledger")
    if "training_metrics" in sources:
        metrics, _ = _source(ledger, "training_metrics")
        if metrics.get("status") != "completed" or metrics.get("cost_unit") != ledger["cost_unit"]:
            raise ValueError("Training metrics status/cost unit does not match the ledger")
        if not _close(_nonnegative(metrics.get("measured_training_gpu_hours"), "training cost"), components["dpo_training"]):
            raise ValueError("DPO training cost does not reconcile")
        if not _close(_nonnegative(metrics.get("measured_model_load_gpu_hours"), "training model load cost"), components["training_model_loading"]):
            raise ValueError("DPO model-loading cost does not reconcile")
    if "collection_manifest" in sources:
        manifest, _ = _source(ledger, "collection_manifest")
        if manifest.get("cost_unit") != ledger["cost_unit"]:
            raise ValueError("Collection manifest cost unit does not match the ledger")
        costs = collection_costs(manifest)
        replay = ledger.get("offline_replay")
        if replay is None or not _close(_nonnegative(replay.get("full_vote_bank_collection_cost"), "full vote-bank cost"), costs["total"]):
            raise ValueError("Full vote-bank collection cost does not reconcile")
        if not _close(_nonnegative(replay.get("full_vote_bank_invalid_generation_cost"), "full vote-bank invalid cost"), costs["invalid_generation"]):
            raise ValueError("Full vote-bank invalid-generation cost does not reconcile")
    response_sources = {"trained_response_generation", "base_response_generation"} & set(sources)
    response_required = any(name in components for name in RESPONSE_GENERATION_COMPONENTS)
    if response_required or response_sources:
        if response_sources != {"trained_response_generation", "base_response_generation"}:
            raise ValueError("Both trained/base response-generation sources are required")
        if sources["trained_response_generation"] == sources["base_response_generation"]:
            raise ValueError("Trained/base response-generation sources must be distinct references")
        response_totals = {name: 0.0 for name in RESPONSE_GENERATION_COMPONENTS}
        for source_name in sorted(response_sources):
            evidence, _ = _source(ledger, source_name)
            costs = evidence.get("generation_costs", {})
            response_totals["response_model_loading"] += _nonnegative(
                costs.get("model_load_gpu_hours"), f"{source_name} load cost",
            )
            response_totals["response_generation"] += _nonnegative(
                costs.get("generation_gpu_hours"), f"{source_name} generation cost",
            )
            response_totals["response_model_unloading"] += _nonnegative(
                costs.get("model_unload_gpu_hours"), f"{source_name} unload cost",
            )
        for name, expected in response_totals.items():
            if not _close(_nonnegative(components.get(name), name), expected):
                raise ValueError(f"Response-generation component {name} does not reconcile")
    if "allocation_summary" in sources:
        summary, _ = _source(ledger, "allocation_summary")
        allocation = summary.get("cost_ledger", {})
        source_cost = _nonnegative(allocation.get("totals", {}).get("allocation_cost"), "allocation summary cost")
        if not _close(source_cost, ledger["totals"]["allocation_cost"]):
            raise ValueError("Allocation summary cost does not reconcile")


def validate_run_ledger(
    ledger: dict[str, Any],
    *,
    expected_run_id: str | None = None,
    expected_method: str | None = None,
    expected_cost_unit: str | None = None,
    check_sources: bool = True,
) -> dict[str, Any]:
    """Fail closed on missing, inconsistent, or method-inappropriate measurements."""
    if not isinstance(ledger, dict) or ledger.get("schema_version") != 1 or ledger.get("status") != "complete":
        raise ValueError("Cost ledger must be a complete schema_version=1 object")
    for field, expected in (("run_id", expected_run_id), ("method", expected_method), ("cost_unit", expected_cost_unit)):
        if expected is not None and ledger.get(field) != expected:
            raise ValueError(f"Cost ledger {field} does not match the planned run")
    components = ledger.get("components")
    has_response_costs = isinstance(components, dict) and any(
        name in components for name in RESPONSE_GENERATION_COMPONENTS
    )
    expected_components = set(COMPONENTS)
    if has_response_costs:
        expected_components.update(RESPONSE_GENERATION_COMPONENTS)
    if not isinstance(components, dict) or set(components) != expected_components:
        raise ValueError("Cost ledger components must be the legacy set or include all response-generation costs")
    values = {name: _nonnegative(components[name], f"components.{name}") for name in expected_components}
    measurement = ledger.get("controller_measurement", {})
    seconds = _nonnegative(measurement.get("seconds"), "controller seconds")
    rate = _nonnegative(measurement.get("cost_per_second"), "controller cost_per_second")
    if rate <= 0 or not _close(values["controller"], seconds * rate):
        raise ValueError("Controller cost must equal measured seconds times a positive explicit rate")
    common, allocated = _common_cost(ledger.get("common_one_time"))
    if ledger.get("common_one_time") != common or not _close(values["common_one_time"], allocated):
        raise ValueError("Common one-time cost amortization is missing or inconsistent")
    totals = ledger.get("totals", {})
    expected_totals = {
        "allocation_cost": sum(values[name] for name in ALLOCATION_COMPONENTS),
        "judging_cost": values["final_judging"],
        "training_cost": values["training_model_loading"] + values["dpo_training"],
        "total_cost": sum(values.values()),
    }
    if has_response_costs:
        expected_totals["response_generation_cost"] = sum(
            values[name] for name in RESPONSE_GENERATION_COMPONENTS
        )
    for field, expected in expected_totals.items():
        if field not in totals or not _close(_nonnegative(totals[field], f"totals.{field}"), expected):
            raise ValueError(f"Cost ledger {field} does not equal its itemized components")
    method = ledger.get("method")
    mode = ledger.get("sensitivity_mode")
    if method in LOGIT_METHODS:
        if mode != "logit" or values["logit_sensitivity"] <= 0 or values["gradient_sensitivity"] != 0:
            raise ValueError("SHARP requires logit-only measurement and must not charge full gradients")
    elif method == ACTIVE_DPO_METHOD:
        v_seconds = _nonnegative(measurement.get("v_update_seconds"), "V-update seconds")
        if v_seconds > seconds + TOLERANCE or not _close(_nonnegative(measurement.get("v_update_cost"), "V-update cost"), v_seconds * rate):
            raise ValueError("V-update cost must be included in, and consistent with, controller cost")
        if measurement.get("v_update_included_in_controller") is not True:
            raise ValueError("Active adapted V updates must be included in controller cost")
        if mode != "projected" or values["gradient_sensitivity"] <= 0:
            raise ValueError("Active adapted runs require projected gradients and measured projection cost")
    elif method in GRADIENT_METHODS:
        if mode not in {"exact", "projected"} or values["gradient_sensitivity"] <= 0:
            raise ValueError("sensitivity/update-risk methods require measured gradient cost")
    elif mode != "none" or values["logit_sensitivity"] != 0 or values["gradient_sensitivity"] != 0:
        raise ValueError("Methods without logit/gradient acquisition must not charge those components")
    mode_execution = ledger.get("execution_mode")
    replay = ledger.get("offline_replay")
    if mode_execution == "offline_replay":
        if not isinstance(replay, dict) or replay.get("online_execution_cost") is not None or replay.get("wall_clock_savings_claim") is not False:
            raise ValueError("Offline replay must not claim online execution or wall-clock savings")
        if not _close(_nonnegative(replay.get("counterfactual_revealed_vote_cost"), "counterfactual revealed cost"), values["revealed_judging_votes"]):
            raise ValueError("Offline revealed-vote cost does not reconcile")
    elif mode_execution == "online":
        if replay is not None:
            raise ValueError("Online execution cannot carry offline replay costs as actual costs")
    else:
        raise ValueError("Cost ledger execution_mode must be offline_replay or online")
    if check_sources:
        reconcile_sources(ledger)
    return dict(expected_totals)
