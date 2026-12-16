"""Strict development-only label evaluation for audited offline allocations."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from . import (
    IMPROVEMENT2_EXPERIMENT_ID, IMPROVEMENT2_METHODS, IMPROVEMENT2_RANDOM_SEED,
)
from .io_utils import read_json, read_jsonl, sha256_file, write_json

BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 13
BOOTSTRAP_CONFIDENCE = 0.95
INITIAL_BUDGET_IDS = ("0.5B0", "1B0")
LOG_LOSS_EPSILON = 1e-15

SELECTION_RULE = {
    "rule_id": "development_allocation_label_selection_v1",
    "status": "pre_frozen",
    "split": "development",
    "primary_endpoint": "brier_score",
    "initial_budget_ids": list(INITIAL_BUDGET_IDS),
    "initial_step": "First average Brier over 0.5B0 and 1B0 (B0) within each cost/weight group.",
    "confirmation_step": "Then inspect pair-level paired 95% percentile intervals at each budget.",
    "difference_definition": "method-reference",
    "negative_difference_favors": "method",
    "update_risk_baseline": "Minimum development mean-Brier non-update_risk baseline at the same budget and weight mode; lexicographic method tie-break.",
    "baseline_selection_split": "development",
    "log_loss_role": "secondary_diagnostic_only_never_used_for_selection",
    "oracle_role": "separate_diagnostic_only_never_used_for_main_ranking_or_baseline_selection",
    "proxy_role": "not_used_for_selection",
    "complete_evaluation_requires": "shortlist_validation_status=validated",
}

IMPROVEMENT_SELECTION_RULE = {
    "rule_id": "development512_improvement1_point_estimate_selection_v1",
    "status": "pre_frozen",
    "split": "development",
    "primary_endpoint": "brier_score",
    "initial_budget_ids": list(INITIAL_BUDGET_IDS),
    "candidate_methods": ["strong_posterior_update_risk", "random_strong_cap2"],
    "reference_method": "random_strong_vote",
    "diagnostic_methods": ["strong_static_update_risk"],
    "completeness_requirement": "Both candidates and the reference must be completed with passed action audits at both budgets; diagnostics are excluded.",
    "average_definition": "Arithmetic mean of each method's per-budget mean Brier over 0.5B0 and 1B0.",
    "candidate_eligibility": "Two-budget average Brier strictly below random_strong_vote and neither per-budget point estimate above random_strong_vote.",
    "selection": "Select the eligible candidate with the lower two-budget average; if neither is eligible, select random_strong_vote.",
    "tie_break": "Lexicographic method name if eligible candidates have exactly equal two-budget averages.",
    "confidence_interval_role": "Pair-level paired bootstrap intervals are diagnostics only; an interval crossing zero cannot support a statistical-superiority claim.",
    "diagnostic_role": "strong_static_update_risk is offline diagnostic only and cannot affect completeness, ranking, or selection.",
}

IMPROVEMENT2_SELECTION_RULE = {
    "rule_id": "development512_improvement2_point_estimate_selection_v1",
    "status": "pre_frozen",
    "split": "development",
    "primary_endpoint": "brier_score",
    "initial_budget_ids": list(INITIAL_BUDGET_IDS),
    "primary_methods": [
        "posterior_first_random_second_cap2", "random_strong_cap2", "random_strong_vote",
    ],
    "candidate_method": "posterior_first_random_second_cap2",
    "reference_method": "random_strong_cap2",
    "comparison_reference_methods": ["random_strong_cap2", "random_strong_vote"],
    "diagnostic_methods": [],
    "completeness_requirement": "The hybrid and both references must be completed with passed action audits at both budgets; there are no diagnostic runs.",
    "average_definition": "Arithmetic mean of each method's per-budget mean Brier over 0.5B0 and 1B0.",
    "candidate_eligibility": "Hybrid Brier is no higher than random_strong_cap2 at each budget and its two-budget average is strictly below random_strong_cap2.",
    "selection": "Select posterior_first_random_second_cap2 only when eligible; otherwise select random_strong_cap2.",
    "confidence_interval_role": "Pair-level paired 95% bootstrap intervals for hybrid minus cap2 and hybrid minus random_strong_vote at each budget are diagnostics only and never affect selection.",
    "posterior_method_role": "strong_posterior_update_risk is not a candidate, reference, or selection input in improvement2.",
    "diagnostic_role": "No static or other diagnostic methods are part of improvement2.",
}


def _load_human_labels(path: str | Path) -> dict[str, int]:
    labels = {}
    for row in read_jsonl(path):
        pair_id = row.get("pair_id")
        label = row.get("human_label")
        if not isinstance(pair_id, str) or not pair_id or pair_id in labels:
            raise ValueError("Historical human labels require unique nonempty pair_id values")
        if not isinstance(label, int) or isinstance(label, bool) or label not in (0, 1):
            raise ValueError(f"Historical human label for {pair_id} must be integer 0 or 1")
        labels[pair_id] = label
    if not labels:
        raise ValueError("Historical human labels must be nonempty")
    return labels


def _lower_hex_64(value: Any, field: str) -> str:
    if (
        not isinstance(value, str) or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"Generated allocation {field} must be 64 lowercase hex characters")
    return value


def generated_allocation_run_id(
    run: dict[str, Any], execution_mode: str = "offline_replay",
) -> str:
    """Bind new runs to model scope and B0 lineage without rewriting legacy IDs."""
    if execution_mode not in {"offline_replay", "online"}:
        raise ValueError("Allocation execution_mode must be offline_replay or online")
    run_id = run.get("run_id") or (
        f"{execution_mode}-{run['budget_id']}-{run['variant_id']}-{run['method']}"
    )
    experiment_id = run.get("experiment_id", "development512")
    if not run.get("run_id") and experiment_id != "development512":
        if not isinstance(experiment_id, str) or not experiment_id:
            raise ValueError("Generated allocation experiment_id must be a nonempty string")
        run_id = f"{run_id}-experiment-{experiment_id}"
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("Every generated allocation run requires a nonempty run_id")
    if execution_mode == "online":
        required = (
            "online_cost_model_path", "online_cost_model_sha256", "online_cost_model_scope",
            "online_budget", "online_b0_gpu_hours", "online_b0_name",
            "online_budget_fingerprint", "online_input_tokens_path",
            "online_input_tokens_sha256", "online_input_tokens_manifest_path",
            "online_input_tokens_manifest_sha256",
        )
        missing = [field for field in required if run.get(field) in {None, ""}]
        if missing:
            raise ValueError(
                "Online allocation lineage is incomplete; refusing offline fallback: "
                + ", ".join(missing)
            )
        for field in ("online_budget", "online_b0_gpu_hours"):
            value = float(run[field])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Online allocation {field} must be finite and positive")
        cost_model_sha256 = _lower_hex_64(
            run["online_cost_model_sha256"], "online_cost_model_sha256",
        )
        scope = run["online_cost_model_scope"]
        fingerprint = _lower_hex_64(
            run["online_budget_fingerprint"], "online_budget_fingerprint",
        )
    else:
        scope = run.get("cost_model_scope")
        fingerprint = run.get("budget_fingerprint")
        cost_model_sha256 = run.get("cost_model_sha256")
        if scope is None and fingerprint is None:
            if cost_model_sha256 is None:
                return run_id
            cost_model_sha256 = _lower_hex_64(cost_model_sha256, "cost_model_sha256")
            suffix = f"-costmodel-{cost_model_sha256[:16]}"
            return run_id if run_id.endswith(suffix) else f"{run_id}{suffix}"
        if scope is None or fingerprint is None:
            raise ValueError("Offline allocation scope and budget_fingerprint must be provided together")
        cost_model_sha256 = _lower_hex_64(cost_model_sha256, "cost_model_sha256")
        fingerprint = _lower_hex_64(fingerprint, "budget_fingerprint")
    if not isinstance(scope, str) or not scope or any(
        character not in "abcdefghijklmnopqrstuvwxyz0123456789_" for character in scope
    ):
        raise ValueError("Allocation cost-model scope must be a nonempty lowercase identifier")
    suffix = (
        f"-costmodel-{cost_model_sha256[:16]}-scope-{scope}"
        f"-b0fp-{fingerprint[:16]}"
    )
    return run_id if run_id.endswith(suffix) else f"{run_id}{suffix}"


def _manifest_run_id(run: dict[str, Any]) -> str:
    return generated_allocation_run_id(run)


def _paired_bootstrap(method: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    method_pairs = method["_pair_brier"]
    reference_pairs = reference["_pair_brier"]
    pair_ids = sorted(set(method_pairs) & set(reference_pairs))
    if not pair_ids or set(method_pairs) != set(reference_pairs):
        raise ValueError("Paired allocation comparison requires identical nonempty common pairs")
    differences = np.asarray([
        method_pairs[pair_id] - reference_pairs[pair_id] for pair_id in pair_ids
    ], dtype=float)
    if not np.isfinite(differences).all():
        raise ValueError("Paired allocation comparison requires finite Brier differences")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, len(differences), size=(BOOTSTRAP_SAMPLES, len(differences)))
    bootstrap_means = differences[indices].mean(axis=1)
    alpha = 1.0 - BOOTSTRAP_CONFIDENCE
    lower, upper = np.quantile(bootstrap_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "status": "completed",
        "method": method["method"],
        "method_run_id": method["run_id"],
        "reference": reference["method"],
        "reference_run_id": reference["run_id"],
        "metric": "brier_score",
        "difference_definition": "method-reference",
        "negative_difference_favors": "method",
        "independence_unit": "pair_id",
        "pair_count": len(pair_ids),
        "observed_mean_difference": float(differences.mean()),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "resample_count": BOOTSTRAP_SAMPLES,
        "seed": BOOTSTRAP_SEED,
        "confidence_level": BOOTSTRAP_CONFIDENCE,
        "interval_method": "pair_level_paired_percentile_bootstrap",
    }


def _evaluate_run(
    report_run: dict[str, Any],
    manifest_run: dict[str, Any],
    human_labels: dict[str, int],
) -> dict[str, Any]:
    run_id = _manifest_run_id(manifest_run)
    if report_run.get("run_id") != run_id:
        raise ValueError(f"Allocation report run_id does not match generated config identity: {run_id}")
    config_path = Path(manifest_run["config_path"])
    output_dir = Path(manifest_run["output_dir"])
    if Path(report_run.get("config_path", "")).resolve() != config_path.resolve():
        raise ValueError(f"Allocation report config path mismatch for {run_id}")
    if Path(report_run.get("output_dir", "")).resolve() != output_dir.resolve():
        raise ValueError(f"Allocation report output path mismatch for {run_id}")
    config = read_json(config_path)
    config_sha256 = sha256_file(config_path)
    expected_identity = {
        "method": manifest_run["method"],
        "budget_id": manifest_run["budget_id"],
        "cost_mode": manifest_run["cost_mode"],
        "information_weight_mode": manifest_run["information_weight_mode"],
        "screening_role": manifest_run["screening_role"],
    }
    for field, expected in expected_identity.items():
        if config.get(field) != expected or report_run.get(field, expected) != expected:
            raise ValueError(f"Allocation config/report identity mismatch for {run_id}: {field}")
    if config.get("run_id") is not None and config["run_id"] != run_id:
        raise ValueError(f"Allocation config run_id mismatch for {run_id}")
    experiment_id = manifest_run.get("experiment_id", "development512")
    if config.get("experiment_id", "development512") != experiment_id:
        raise ValueError(f"Allocation config experiment_id mismatch for {run_id}")
    if experiment_id == IMPROVEMENT2_EXPERIMENT_ID and expected_identity["method"] in IMPROVEMENT2_METHODS:
        configured_seed = config.get("random_seed")
        seeds = (
            configured_seed,
            manifest_run.get("random_seed", configured_seed),
            report_run.get("random_seed", configured_seed),
        )
        if any(
            type(seed) is not int or seed != IMPROVEMENT2_RANDOM_SEED
            for seed in seeds
        ):
            raise ValueError(
                f"{IMPROVEMENT2_EXPERIMENT_ID} evaluation requires "
                f"random_seed={IMPROVEMENT2_RANDOM_SEED} for {expected_identity['method']}"
            )
    cost_model_sha256 = manifest_run.get("cost_model_sha256")
    if cost_model_sha256 is not None and (
        config.get("cost_model_sha256") != cost_model_sha256
        or report_run.get("cost_model_sha256") != cost_model_sha256
    ):
        raise ValueError(f"Allocation config/report cost_model_sha256 mismatch for {run_id}")
    for field in ("cost_model_scope", "budget_fingerprint"):
        expected = manifest_run.get(field)
        if expected is not None and (
            config.get(field) != expected or report_run.get(field) != expected
        ):
            raise ValueError(f"Allocation config/report {field} mismatch for {run_id}")

    summary_path = output_dir / "allocation_summary.json"
    summary_sha256 = sha256_file(summary_path)
    if report_run.get("summary_sha256") != summary_sha256:
        raise ValueError(f"Allocation summary hash mismatch for {run_id}")
    summary = read_json(summary_path)
    if (
        summary.get("status") != "completed_offline_replay"
        or summary.get("method") != expected_identity["method"]
        or summary.get("cost_mode") != expected_identity["cost_mode"]
        or summary.get("information_weight_mode") != expected_identity["information_weight_mode"]
        or Path(summary.get("config_path", "")).resolve() != config_path.resolve()
    ):
        raise ValueError(f"Allocation summary identity mismatch for {run_id}")
    if float(summary.get("budget", "nan")) != float(config["budget"]):
        raise ValueError(f"Allocation summary budget mismatch for {run_id}")
    ledger_run_id = summary.get("cost_ledger", {}).get("run_id")
    expected_ledger_run_id = config.get("run_id") or (
        f"offline-{expected_identity['method']}-{summary.get('votes_sha256', '')[:16]}"
    )
    if not ledger_run_id or ledger_run_id != expected_ledger_run_id:
        raise ValueError(f"Allocation summary ledger run_id mismatch for {run_id}")

    audit_path = output_dir / "action_audit.json"
    if report_run.get("action_audit_sha256") != sha256_file(audit_path):
        raise ValueError(f"Allocation action-audit hash mismatch for {run_id}")
    audit = read_json(audit_path)
    if (
        audit.get("status") != "passed"
        or audit.get("execution_mode") != "offline_replay"
        or audit.get("method") != expected_identity["method"]
        or audit.get("input_hashes", {}).get("config") != config_sha256
        or audit.get("input_hashes", {}).get("summary") != summary_sha256
    ):
        raise ValueError(f"Allocation action-audit identity mismatch for {run_id}")

    labels_path = output_dir / "labels.jsonl"
    labels_sha256 = sha256_file(labels_path)
    if report_run.get("labels_sha256") != labels_sha256:
        raise ValueError(f"Allocation labels hash mismatch for {run_id}")
    pair_brier = {}
    pair_log_loss = {}
    for row in read_jsonl(labels_path):
        pair_id = row.get("pair_id")
        if not isinstance(pair_id, str) or not pair_id or pair_id in pair_brier:
            raise ValueError(f"Allocation labels require unique pair_id values for {run_id}")
        if row.get("method") != expected_identity["method"]:
            raise ValueError(f"Allocation label method mismatch for {run_id}: {pair_id}")
        probability = row.get("training_label")
        if (
            not isinstance(probability, (int, float)) or isinstance(probability, bool)
            or not math.isfinite(float(probability)) or not 0.0 <= float(probability) <= 1.0
        ):
            raise ValueError(f"Invalid allocation training_label probability for {run_id}: {pair_id}")
        probability = float(probability)
        target = human_labels.get(pair_id)
        if target is None:
            raise ValueError(f"Allocation label pairs do not match historical human references for {run_id}")
        pair_brier[pair_id] = (probability - target) ** 2
        clipped = min(1.0 - LOG_LOSS_EPSILON, max(LOG_LOSS_EPSILON, probability))
        pair_log_loss[pair_id] = -(
            target * math.log(clipped) + (1 - target) * math.log(1.0 - clipped)
        )
    if set(pair_brier) != set(human_labels) or summary.get("pair_count") != len(human_labels):
        raise ValueError(f"Allocation label pairs do not exactly match historical human references for {run_id}")

    spent = float(report_run.get("spent", "nan"))
    revealed = report_run.get("revealed_vote_count")
    strong_actions = summary.get("allocation_actions_by_judge", {}).get("strong")
    if (
        not math.isfinite(spent) or spent < 0
        or float(summary.get("spent", "nan")) != spent
        or not isinstance(revealed, int) or isinstance(revealed, bool) or revealed < 0
        or summary.get("revealed_vote_count") != revealed
        or not isinstance(strong_actions, int) or isinstance(strong_actions, bool) or strong_actions < 0
    ):
        raise ValueError(f"Allocation cost/count metadata mismatch for {run_id}")
    brier = np.asarray([pair_brier[pair_id] for pair_id in sorted(pair_brier)], dtype=float)
    log_loss = np.asarray([pair_log_loss[pair_id] for pair_id in sorted(pair_log_loss)], dtype=float)
    return {
        "run_id": run_id,
        **expected_identity,
        "pair_count": len(pair_brier),
        "mean_brier": float(brier.mean()),
        "std_brier": float(brier.std(ddof=0)),
        "mean_log_loss": float(log_loss.mean()),
        "std_log_loss": float(log_loss.std(ddof=0)),
        "spent": spent,
        "revealed_vote_count": revealed,
        "strong_action_count": strong_actions,
        "labels_sha256": labels_sha256,
        "summary_sha256": summary_sha256,
        "config_sha256": config_sha256,
        "_pair_brier": pair_brier,
    }


def _public_run(run: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in run.items() if not key.startswith("_")}


def _evaluate_groups(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped = defaultdict(list)
    for run in runs:
        key = (run["budget_id"], run["cost_mode"], run["information_weight_mode"])
        grouped[key].append(run)
    results = []
    for (budget_id, cost_mode, weight_mode), group_runs in sorted(grouped.items()):
        group_runs = sorted(group_runs, key=lambda run: run["method"])
        methods = [run["method"] for run in group_runs]
        if len(set(methods)) != len(methods):
            raise ValueError(f"Duplicate allocation method in group {budget_id}/{cost_mode}/{weight_mode}")
        by_method = {run["method"]: run for run in group_runs}
        reference = by_method.get("uniform_soft")
        comparisons = (
            [_paired_bootstrap(run, reference) for run in group_runs]
            if reference is not None else []
        )
        update_risk = by_method.get("update_risk")
        baselines = [run for run in group_runs if run["method"] != "update_risk"]
        if update_risk is not None and baselines:
            best = min(baselines, key=lambda run: (run["mean_brier"], run["method"]))
            update_comparison = {
                **_paired_bootstrap(update_risk, best),
                "baseline_selection": "minimum_development_mean_brier_non_update_risk",
                "baseline_candidates": [run["method"] for run in baselines],
            }
        else:
            update_comparison = {
                "status": "unavailable",
                "reason": "Requires update_risk and at least one non-update_risk baseline in the same group",
            }
        results.append({
            "budget_id": budget_id,
            "cost_mode": cost_mode,
            "information_weight_mode": weight_mode,
            "run_count": len(group_runs),
            "methods": [_public_run(run) for run in group_runs],
            "uniform_soft_comparison_status": "completed" if reference is not None else "missing_uniform_soft",
            "uniform_soft_comparisons": comparisons,
            "update_risk_vs_best_non_update_risk_baseline": update_comparison,
        })
    return results


def _initial_budget_averages(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped = defaultdict(list)
    for group in groups:
        grouped[(group["cost_mode"], group["information_weight_mode"])].append(group)
    output = []
    for (cost_mode, weight_mode), rows in sorted(grouped.items()):
        by_method = defaultdict(dict)
        for group in rows:
            for run in group["methods"]:
                by_method[run["method"]][group["budget_id"]] = run["mean_brier"]
        for method, budget_means in sorted(by_method.items()):
            complete = all(budget in budget_means for budget in INITIAL_BUDGET_IDS)
            output.append({
                "cost_mode": cost_mode,
                "information_weight_mode": weight_mode,
                "method": method,
                "budget_mean_brier": dict(sorted(budget_means.items())),
                "available_initial_budget_ids": [
                    budget for budget in INITIAL_BUDGET_IDS if budget in budget_means
                ],
                "initial_budget_set_complete": complete,
                "mean_brier_across_initial_budgets": (
                    float(np.mean([budget_means[budget] for budget in INITIAL_BUDGET_IDS]))
                    if complete else None
                ),
            })
    return output


def _interval_diagnostic(comparison_result: dict[str, Any], **fields: Any) -> dict[str, Any]:
    crosses_zero = comparison_result["ci_lower"] <= 0.0 <= comparison_result["ci_upper"]
    return {
        **comparison_result, **fields,
        "ci_crosses_zero": crosses_zero,
        "statistical_superiority_claimed": False,
        "interpretation": (
            "Interval crosses zero; no statistical-superiority claim."
            if crosses_zero else "Interval is descriptive; selection uses the pre-frozen point-estimate rule."
        ),
    }


def _improvement_comparisons_and_selection(
    primary_runs: list[dict[str, Any]], complete: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    candidates = IMPROVEMENT_SELECTION_RULE["candidate_methods"]
    reference_method = IMPROVEMENT_SELECTION_RULE["reference_method"]
    by_budget: dict[str, dict[str, dict[str, Any]]] = {}
    for run in primary_runs:
        methods = by_budget.setdefault(run["budget_id"], {})
        if run["method"] in methods:
            raise ValueError(
                f"Improvement experiment has duplicate {run['method']} at {run['budget_id']}"
            )
        methods[run["method"]] = run

    candidate_reference = []
    for candidate in candidates:
        for budget_id in INITIAL_BUDGET_IDS:
            methods = by_budget.get(budget_id, {})
            if candidate not in methods or reference_method not in methods:
                continue
            candidate_reference.append(_interval_diagnostic(
                _paired_bootstrap(methods[candidate], methods[reference_method]),
                budget_id=budget_id,
            ))

    posterior, cap2 = candidates
    head_to_head = []
    for budget_id in INITIAL_BUDGET_IDS:
        methods = by_budget.get(budget_id, {})
        if posterior not in methods or cap2 not in methods:
            continue
        head_to_head.append(_interval_diagnostic(
            _paired_bootstrap(methods[posterior], methods[cap2]),
            budget_id=budget_id,
            comparison="strong_posterior_update_risk_minus_random_strong_cap2",
        ))

    def metrics(method: str) -> dict[str, Any] | None:
        budget_means = {
            budget_id: by_budget[budget_id][method]["mean_brier"]
            for budget_id in INITIAL_BUDGET_IDS
            if method in by_budget.get(budget_id, {})
        }
        if len(budget_means) != len(INITIAL_BUDGET_IDS):
            return None
        return {
            "method": method,
            "budget_mean_brier": budget_means,
            "mean_brier_across_initial_budgets": float(np.mean([
                budget_means[budget_id] for budget_id in INITIAL_BUDGET_IDS
            ])),
        }

    reference = metrics(reference_method)
    candidate_metrics = [metrics(candidate) for candidate in candidates]
    selection = {
        "status": "not_applicable_incomplete_primary_or_missing_reference",
        "selected_method": None,
        "selection_basis": "pre_frozen_two_budget_point_estimates_only",
        "reference": reference,
        "candidates": [],
        "statistical_superiority_claimed": False,
        "confidence_interval_note": IMPROVEMENT_SELECTION_RULE["confidence_interval_role"],
    }
    if not complete or reference is None or any(value is None for value in candidate_metrics):
        return candidate_reference, head_to_head, selection

    eligible = []
    for value in candidate_metrics:
        budget_differences = {
            budget_id: value["budget_mean_brier"][budget_id] - reference["budget_mean_brier"][budget_id]
            for budget_id in INITIAL_BUDGET_IDS
        }
        average_difference = (
            value["mean_brier_across_initial_budgets"]
            - reference["mean_brier_across_initial_budgets"]
        )
        strictly_below = average_difference < 0.0
        no_budget_above = all(difference <= 0.0 for difference in budget_differences.values())
        row = {
            **value,
            "budget_brier_difference_vs_reference": budget_differences,
            "average_brier_difference_vs_reference": average_difference,
            "strictly_below_reference_on_average": strictly_below,
            "no_budget_point_estimate_above_reference": no_budget_above,
            "eligible": strictly_below and no_budget_above,
        }
        selection["candidates"].append(row)
        if row["eligible"]:
            eligible.append(row)
    selected = (
        min(eligible, key=lambda row: (row["mean_brier_across_initial_budgets"], row["method"]))
        if eligible else reference
    )
    selection.update({
        "status": "completed",
        "selected_method": selected["method"],
        "selected_mean_brier_across_initial_budgets": selected["mean_brier_across_initial_budgets"],
        "fallback_to_reference": not eligible,
    })
    return candidate_reference, head_to_head, selection


def _improvement2_method_set_validation(
    manifest_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    expected_methods = set(IMPROVEMENT2_METHODS)
    unexpected_scope = []
    for run in manifest_runs:
        if (
            run.get("budget_id") not in INITIAL_BUDGET_IDS
            or run.get("method") not in expected_methods
            or run.get("screening_role") != "primary_development_screening"
            or run.get("cost_mode") != "non_oracle_calibrated"
        ):
            unexpected_scope.append({
                "run_id": run.get("run_id"),
                "budget_id": run.get("budget_id"),
                "method": run.get("method"),
                "screening_role": run.get("screening_role"),
                "cost_mode": run.get("cost_mode"),
            })
    budgets = []
    for budget_id in INITIAL_BUDGET_IDS:
        methods = [
            run.get("method") for run in manifest_runs
            if run.get("budget_id") == budget_id
            and run.get("screening_role") == "primary_development_screening"
            and run.get("cost_mode") == "non_oracle_calibrated"
        ]
        method_set = set(methods)
        budgets.append({
            "budget_id": budget_id,
            "expected_methods": sorted(expected_methods),
            "actual_methods": sorted(method for method in methods if method is not None),
            "missing_methods": sorted(expected_methods - method_set),
            "unexpected_methods": sorted(method_set - expected_methods),
            "duplicate_method_count": len(methods) - len(method_set),
            "valid": (
                len(methods) == len(expected_methods) and method_set == expected_methods
            ),
        })
    return {
        "complete": not unexpected_scope and all(row["valid"] for row in budgets),
        "expected_run_count_per_budget": len(expected_methods),
        "budgets": budgets,
        "unexpected_scope_runs": unexpected_scope,
    }


def _improvement2_comparison_coverage(
    primary_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    candidate = IMPROVEMENT2_SELECTION_RULE["candidate_method"]
    references = IMPROVEMENT2_SELECTION_RULE["comparison_reference_methods"]
    by_budget = {
        budget_id: {run["method"] for run in primary_runs if run["budget_id"] == budget_id}
        for budget_id in INITIAL_BUDGET_IDS
    }
    missing = []
    for budget_id in INITIAL_BUDGET_IDS:
        for reference in references:
            if candidate not in by_budget[budget_id] or reference not in by_budget[budget_id]:
                missing.append({
                    "budget_id": budget_id, "method": candidate, "reference": reference,
                })
    expected_count = len(INITIAL_BUDGET_IDS) * len(references)
    return {
        "complete": not missing,
        "expected_comparison_count": expected_count,
        "available_comparison_count": expected_count - len(missing),
        "missing_comparisons": missing,
    }


def _improvement2_comparisons_and_selection(
    primary_runs: list[dict[str, Any]], complete: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    candidate_method = IMPROVEMENT2_SELECTION_RULE["candidate_method"]
    cap2_method = IMPROVEMENT2_SELECTION_RULE["reference_method"]
    random_method = "random_strong_vote"
    by_budget: dict[str, dict[str, dict[str, Any]]] = {}
    for run in primary_runs:
        methods = by_budget.setdefault(run["budget_id"], {})
        if run["method"] in methods:
            raise ValueError(
                f"Improvement2 experiment has duplicate {run['method']} at {run['budget_id']}"
            )
        methods[run["method"]] = run

    hybrid_cap2 = []
    hybrid_random = []
    for budget_id in INITIAL_BUDGET_IDS:
        methods = by_budget.get(budget_id, {})
        if candidate_method not in methods:
            continue
        if cap2_method in methods:
            hybrid_cap2.append(_interval_diagnostic(
                _paired_bootstrap(methods[candidate_method], methods[cap2_method]),
                budget_id=budget_id,
            ))
        if random_method in methods:
            hybrid_random.append(_interval_diagnostic(
                _paired_bootstrap(methods[candidate_method], methods[random_method]),
                budget_id=budget_id,
            ))
    if complete and (
        len(hybrid_cap2) != len(INITIAL_BUDGET_IDS)
        or len(hybrid_random) != len(INITIAL_BUDGET_IDS)
        or {row["budget_id"] for row in hybrid_cap2} != set(INITIAL_BUDGET_IDS)
        or {row["budget_id"] for row in hybrid_random} != set(INITIAL_BUDGET_IDS)
    ):
        raise ValueError(
            "Improvement2 selection requires hybrid-cap2 and hybrid-random comparisons at both budgets"
        )

    def metrics(method: str) -> dict[str, Any] | None:
        budget_means = {
            budget_id: by_budget[budget_id][method]["mean_brier"]
            for budget_id in INITIAL_BUDGET_IDS
            if method in by_budget.get(budget_id, {})
        }
        if len(budget_means) != len(INITIAL_BUDGET_IDS):
            return None
        return {
            "method": method,
            "budget_mean_brier": budget_means,
            "mean_brier_across_initial_budgets": float(np.mean([
                budget_means[budget_id] for budget_id in INITIAL_BUDGET_IDS
            ])),
        }

    candidate = metrics(candidate_method)
    reference = metrics(cap2_method)
    selection = {
        "status": "not_applicable_incomplete_primary_or_missing_reference",
        "selected_method": None,
        "selection_basis": "pre_frozen_two_budget_point_estimates_only",
        "candidate": candidate,
        "reference": reference,
        "statistical_superiority_claimed": False,
        "confidence_interval_note": IMPROVEMENT2_SELECTION_RULE["confidence_interval_role"],
    }
    if not complete or candidate is None or reference is None:
        return hybrid_cap2, hybrid_random, selection

    budget_differences = {
        budget_id: candidate["budget_mean_brier"][budget_id] - reference["budget_mean_brier"][budget_id]
        for budget_id in INITIAL_BUDGET_IDS
    }
    average_difference = (
        candidate["mean_brier_across_initial_budgets"]
        - reference["mean_brier_across_initial_budgets"]
    )
    strictly_below = average_difference < 0.0
    no_budget_above = all(difference <= 0.0 for difference in budget_differences.values())
    eligible = strictly_below and no_budget_above
    selection["candidate"] = {
        **candidate,
        "budget_brier_difference_vs_reference": budget_differences,
        "average_brier_difference_vs_reference": average_difference,
        "strictly_below_reference_on_average": strictly_below,
        "no_budget_point_estimate_above_reference": no_budget_above,
        "eligible": eligible,
    }
    selected = candidate if eligible else reference
    selection.update({
        "status": "completed",
        "selected_method": selected["method"],
        "selected_mean_brier_across_initial_budgets": selected["mean_brier_across_initial_budgets"],
        "fallback_to_reference": not eligible,
    })
    return hybrid_cap2, hybrid_random, selection


def evaluate_development_allocations(
    validation_report_path: str | Path,
    generated_configs_path: str | Path,
    human_labels_path: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate available audited runs; never promote incomplete evidence to a pass."""
    report = read_json(validation_report_path)
    manifest = read_json(generated_configs_path)
    if report.get("execution_mode") != "offline_replay" or report.get("online_execution") is True:
        raise ValueError("Allocation label evaluation requires an offline_replay validation report")
    if manifest.get("status") != "prepared_offline_replay":
        raise ValueError("Allocation label evaluation requires prepared offline allocation configs")
    human_labels = _load_human_labels(human_labels_path)
    manifest_runs = {}
    for run in manifest.get("runs", []):
        run_id = _manifest_run_id(run)
        if run_id in manifest_runs:
            raise ValueError(f"Duplicate generated allocation run_id {run_id}")
        manifest_runs[run_id] = run

    improvement = manifest.get("experiment_id") == "development512_improvement1"
    improvement2 = manifest.get("experiment_id") == "development512_improvement2"
    if improvement and manifest.get("selection_rule") != IMPROVEMENT_SELECTION_RULE:
        raise ValueError("Improvement experiment selection rule does not match the pre-frozen rule")
    if improvement2 and manifest.get("selection_rule") != IMPROVEMENT2_SELECTION_RULE:
        raise ValueError("Improvement2 experiment selection rule does not match the pre-frozen rule")
    primary = []
    diagnostic = []
    oracle = []
    excluded = []
    seen_report_ids = set()
    for report_run in report.get("runs", []):
        run_id = report_run.get("run_id")
        if run_id in seen_report_ids:
            raise ValueError(f"Duplicate allocation report run_id {run_id}")
        if run_id:
            seen_report_ids.add(run_id)
        eligible = (
            report_run.get("execution_mode") == "offline_replay"
            and report_run.get("status") == "completed_offline_replay"
            and report_run.get("action_audit") == "passed"
            and report_run.get("validation_status") == "passed"
        )
        if not eligible:
            excluded.append({
                "run_id": run_id, "status": report_run.get("status"),
                "reason": "not_a_completed_passed_offline_replay_run",
            })
            continue
        if run_id not in manifest_runs:
            raise ValueError(f"Completed allocation report run is absent from generated configs: {run_id}")
        manifest_run = manifest_runs[run_id]
        is_primary = (
            manifest_run.get("screening_role") == "primary_development_screening"
            and manifest_run.get("cost_mode") == "non_oracle_calibrated"
        )
        is_oracle = (
            manifest_run.get("screening_role") == "offline_diagnostic_only"
            and manifest_run.get("cost_mode") == "oracle_next_vote"
        )
        is_diagnostic = (
            manifest_run.get("screening_role") == "offline_diagnostic_only"
            and manifest_run.get("cost_mode") == "non_oracle_calibrated"
        )
        if not is_primary and not is_oracle and not is_diagnostic:
            excluded.append({"run_id": run_id, "reason": "not_primary_or_explicit_diagnostic"})
            continue
        evaluated = _evaluate_run(report_run, manifest_run, human_labels)
        (primary if is_primary else oracle if is_oracle else diagnostic).append(evaluated)
    if not primary:
        raise ValueError("No completed audited primary offline allocation runs are available for evaluation")

    primary.sort(key=lambda run: run["run_id"])
    diagnostic.sort(key=lambda run: run["run_id"])
    oracle.sort(key=lambda run: run["run_id"])
    primary_groups = _evaluate_groups(primary)
    diagnostic_groups = _evaluate_groups(diagnostic)
    oracle_groups = _evaluate_groups(oracle)
    expected_primary_ids = sorted(
        run_id for run_id, run in manifest_runs.items()
        if run.get("screening_role") == "primary_development_screening"
        and run.get("cost_mode") == "non_oracle_calibrated"
    )
    expected_diagnostic_ids = sorted(
        run_id for run_id, run in manifest_runs.items()
        if run.get("screening_role") == "offline_diagnostic_only"
        and run.get("cost_mode") == "non_oracle_calibrated"
    )
    completed_primary_ids = sorted(run["run_id"] for run in primary)
    completed_diagnostic_ids = sorted(run["run_id"] for run in diagnostic)
    missing_primary_ids = sorted(set(expected_primary_ids) - set(completed_primary_ids))
    shortlist_status = report.get("shortlist_validation_status", "incomplete")
    complete = (
        shortlist_status == "validated" and bool(expected_primary_ids)
        and not missing_primary_ids and len(completed_primary_ids) == len(expected_primary_ids)
    )
    improvement2_method_validation = (
        _improvement2_method_set_validation(list(manifest_runs.values()))
        if improvement2 else None
    )
    improvement2_comparison_validation = (
        _improvement2_comparison_coverage(primary) if improvement2 else None
    )
    if improvement2:
        complete = (
            complete
            and improvement2_method_validation["complete"]
            and improvement2_comparison_validation["complete"]
        )
    payload = {
        "schema_version": 1,
        "status": "complete_shortlist_evaluation" if complete else "incomplete_shortlist_evaluation",
        "shortlist_evaluation_status": "complete" if complete else "incomplete",
        "shortlist_validation_status": shortlist_status,
        "split": "development",
        "evaluation_scope": "offline_replay_training_label_quality_only",
        "execution_mode": "offline_replay",
        "model_quality_evidence": False,
        "online_savings_evidence": False,
        "primary_endpoint": "brier_score",
        "std_definition": "population_std_ddof_0_over_pairs",
        "log_loss_epsilon": LOG_LOSS_EPSILON,
        "paired_bootstrap": {
            "resample_count": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED,
            "confidence_level": BOOTSTRAP_CONFIDENCE,
            "interval": "percentile", "independence_unit": "pair_id",
            "difference_definition": "method-reference", "negative_favors": "method",
        },
        "selection_rule": (
            IMPROVEMENT_SELECTION_RULE if improvement else
            IMPROVEMENT2_SELECTION_RULE if improvement2 else SELECTION_RULE
        ),
        "selection_execution_status": (
            "development_selection_rule_applicable" if complete
            else "not_applicable_incomplete_shortlist"
        ),
        "expected_primary_run_ids": expected_primary_ids,
        "completed_primary_run_ids": completed_primary_ids,
        "missing_primary_run_ids": missing_primary_ids,
        "expected_diagnostic_run_ids": expected_diagnostic_ids,
        "completed_diagnostic_run_ids": completed_diagnostic_ids,
        "primary_groups": primary_groups,
        "diagnostic_groups": diagnostic_groups,
        "oracle_diagnostic_groups": oracle_groups,
        "initial_budget_averages": _initial_budget_averages(primary_groups),
        "excluded_runs": excluded,
        "input_hashes": {
            "validation_report": sha256_file(validation_report_path),
            "generated_configs": sha256_file(generated_configs_path),
            "historical_human_labels": sha256_file(human_labels_path),
        },
        "warning": "Development offline-replay label diagnostics are not final model-quality evidence and cannot establish online savings.",
    }
    if improvement:
        comparisons, head_to_head, selection = _improvement_comparisons_and_selection(
            primary, complete,
        )
        payload.update({
            "experiment_id": manifest["experiment_id"],
            "candidate_random_comparisons": comparisons,
            "posterior_cap2_head_to_head": head_to_head,
            "point_estimate_selection": selection,
        })
    elif improvement2:
        hybrid_cap2, hybrid_random, selection = _improvement2_comparisons_and_selection(
            primary, complete,
        )
        payload.update({
            "experiment_id": manifest["experiment_id"],
            "method_set_validation": improvement2_method_validation,
            "comparison_coverage_validation": improvement2_comparison_validation,
            "hybrid_cap2_comparisons": hybrid_cap2,
            "hybrid_random_comparisons": hybrid_random,
            "point_estimate_selection": selection,
        })
    if output_path is not None:
        write_json(output_path, payload)
    return payload
