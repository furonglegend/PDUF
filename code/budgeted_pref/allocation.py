"""Unified fixed-budget offline replay for all allocation baselines."""

from __future__ import annotations

import hashlib
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import (
    IMPROVEMENT2_EXPERIMENT_ID, IMPROVEMENT2_METHODS, IMPROVEMENT2_RANDOM_SEED,
    METHODS, POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD,
    RANDOM_STRONG_CAP2_METHOD, RANDOM_STRONG_METHODS,
    RANDOM_STRONG_VOTE_METHOD, STRONG_POSTERIOR_UPDATE_RISK_METHOD,
    STRONG_STATIC_UPDATE_RISK_METHOD, STRONG_UPDATE_RISK_METHODS,
)
from .active_dpo import StrongVoteAcquisition, load_normalized_projections
from .calibration import CalibratorSet, IdentityCalibrator, load_calibrators
from .cost_ledger import ACTIVE_DPO_METHOD, GRADIENT_METHODS, LOGIT_METHODS, build_run_ledger, collection_costs
from .data import canonicalize_pair
from .deployment_cost_model import (
    INFORMATION_WEIGHT_MODE, OFFLINE_BATCH_MEASUREMENT_SCOPE, load_deployment_cost_model,
)
from .io_utils import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from .risk import (
    risk_reduction_per_cost, sharp_acquisition, strong_static_update_risk_per_cost,
    update_risk,
)
from .votes import load_votes, validate_complete_panel


@dataclass
class PairState:
    pair_id: str
    votes: list[dict[str, Any]] = field(default_factory=list)
    used_vote_ids: set[str] = field(default_factory=set)

    def judge_count(self, judge_id: str) -> int:
        return sum(v["judge_id"] == judge_id for v in self.votes)

    def order_count(self, judge_id: str, order: str) -> int:
        return sum(v["judge_id"] == judge_id and v["order"] == order for v in self.votes)

    def beta_parameters(self, prior: float) -> tuple[float, float]:
        a = prior + sum(v["canonical_choice"] == "A" for v in self.votes)
        b = prior + sum(v["canonical_choice"] == "B" for v in self.votes)
        return a, b


class VoteBank:
    """Index prerecorded votes; only revealed rows are returned to the controller."""

    def __init__(self, votes: list[dict[str, Any]]):
        self.by_pair_judge: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for vote in votes:
            self.by_pair_judge[(vote["pair_id"], vote["judge_id"])].append(vote)
        for values in self.by_pair_judge.values():
            values.sort(key=lambda v: (v["sample_index"], v["order"], v["vote_id"]))

    def next_vote(self, state: PairState, judge_id: str) -> dict[str, Any] | None:
        values = [v for v in self.by_pair_judge.get((state.pair_id, judge_id), []) if v["vote_id"] not in state.used_vote_ids]
        if not values:
            return None
        ab, ba = state.order_count(judge_id, "AB"), state.order_count(judge_id, "BA")
        preferred = "AB" if ab <= ba else "BA"
        return next((v for v in values if v["order"] == preferred), values[0])


TIE_BREAK_RULE = "sha256_pair_rank_alternating_a_first_v1"
RANDOM_STRONG_VOTE_HASH_RULE = "sha256_random_strong_vote_v1"
STRONG_ONLY_METHODS = (
    RANDOM_STRONG_METHODS | STRONG_UPDATE_RISK_METHODS
    | {ACTIVE_DPO_METHOD, POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD}
)


def random_strong_vote_priority(random_seed: int, pair_id: str, vote_id: str) -> float:
    """Stable random action priority; labels, sensitivities, and costs are excluded."""
    payload = f"{RANDOM_STRONG_VOTE_HASH_RULE}\0{random_seed}\0{pair_id}\0{vote_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") / float(1 << 64)


def deterministic_tie_breaks(pair_ids: set[str]) -> dict[str, int]:
    """Alternating labels over a stable hash order; A/B counts differ by at most 1."""
    ordered = sorted(pair_ids, key=lambda pair_id: (
        hashlib.sha256(f"{TIE_BREAK_RULE}\0{pair_id}".encode("utf-8")).hexdigest(), pair_id
    ))
    return {pair_id: 1 if index % 2 == 0 else 0 for index, pair_id in enumerate(ordered)}


def load_sensitivities(path: str | Path) -> dict[str, float]:
    values = {}
    for row in read_jsonl(path):
        pair_id = str(row["pair_id"])
        sensitivity = float(row["sensitivity"])
        if pair_id in values or not math.isfinite(sensitivity) or sensitivity < 0:
            raise ValueError(f"Invalid or duplicate sensitivity for {pair_id}")
        values[pair_id] = sensitivity
    return values


def load_dpo_logits(path: str | Path) -> dict[str, float]:
    values = {}
    for row in read_jsonl(path):
        pair_id = str(row["pair_id"])
        value = float(row["dpo_logit"])
        if pair_id in values or not math.isfinite(value):
            raise ValueError(f"Invalid or duplicate DPO logit for {pair_id}")
        values[pair_id] = value
    return values


def _load_calibrator(config: dict[str, Any], pair_ids: set[str]) -> CalibratorSet:
    """Load calibration-only models and reject any allocation-pair leakage."""
    if config.get("calibrator_path"):
        path = config["calibrator_path"]
        payload = read_json(path)
        if payload.get("fit_split") != "calibration":
            raise ValueError("Calibrator fit_split must be calibration")
        training_pair_ids = payload.get("training_pair_ids")
        if not isinstance(training_pair_ids, list) or not all(
            isinstance(pair_id, str) for pair_id in training_pair_ids
        ):
            raise ValueError("Calibrator training_pair_ids must be a list of pair IDs")
        overlap = pair_ids.intersection(training_pair_ids)
        if overlap:
            raise ValueError(
                f"Calibrator training pairs must be disjoint from allocation pairs; overlap={sorted(overlap)}"
            )
        return load_calibrators(path)
    if config.get("allow_uncalibrated_for_smoke_test") is True:
        models = {judge: IdentityCalibrator() for judge in config["judges"]}
        return CalibratorSet(models)
    raise ValueError("calibrator_path is required outside explicitly marked engineering smoke tests")


def run_allocation(config_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Execute one allocation round; rerun with refreshed sensitivities per DPO round."""
    started = time.perf_counter()
    config = read_json(config_path)
    method = config["method"]
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}; expected one of {METHODS}")
    controller_rate = float(config.get("controller_cost_per_second", "nan"))
    if not math.isfinite(controller_rate) or controller_rate <= 0:
        raise ValueError("controller_cost_per_second must be finite and positive; controller time is not free")
    budget = float(config["budget"])
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("budget must be finite and positive")
    pairs = [canonicalize_pair(row, i) for i, row in enumerate(read_jsonl(config["pairs_path"]))]
    pair_ids = {p["pair_id"] for p in pairs}
    if len(pair_ids) != len(pairs):
        raise ValueError("Duplicate pair_id in candidate pool")
    votes = load_votes(config["votes_path"], pair_ids)
    units = {v["cost_unit"] for v in votes}
    if units != {config["cost_unit"]}:
        raise ValueError(f"Vote cost units {sorted(units)} do not match budget unit {config['cost_unit']}")
    output_dir = Path(output_dir)
    bank = VoteBank(votes)
    states = {pair_id: PairState(pair_id) for pair_id in sorted(pair_ids)}
    calibrators = _load_calibrator(config, pair_ids)
    cost_mode = config.get("cost_mode", "non_oracle_calibrated")
    if cost_mode not in {"non_oracle_calibrated", "oracle_next_vote"}:
        raise ValueError("cost_mode must be non_oracle_calibrated or oracle_next_vote")
    information_weight_mode = config.get("information_weight_mode", "equal")
    if information_weight_mode not in {"equal", INFORMATION_WEIGHT_MODE}:
        raise ValueError("information_weight_mode must be equal or calibrated_logistic_slope_relative_to_cheap")
    cost_model = None
    cost_model_sha256 = None
    if cost_mode == "non_oracle_calibrated" or information_weight_mode == INFORMATION_WEIGHT_MODE:
        if not config.get("cost_model_path"):
            raise ValueError("non-oracle costs and calibrated information weights require cost_model_path")
        cost_model = load_deployment_cost_model(config["cost_model_path"])
        if cost_model.payload.get("measurement_scope") != OFFLINE_BATCH_MEASUREMENT_SCOPE:
            raise ValueError("Offline replay requires an offline_batch_amortized cost model")
        if cost_model.payload.get("cost_unit") != config["cost_unit"]:
            raise ValueError("Deployment cost model cost_unit does not match allocation")
        cost_model_sha256 = sha256_file(config["cost_model_path"])
        if config.get("cost_model_sha256") not in {None, cost_model_sha256}:
            raise ValueError("Configured cost_model_sha256 does not match the frozen cost model")
    sensitivities = load_sensitivities(config["sensitivities_path"]) if method in GRADIENT_METHODS and method != ACTIVE_DPO_METHOD else {}
    if method in {
        "update_risk", "sensitivity_only", POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD,
        *STRONG_UPDATE_RISK_METHODS,
    } and set(sensitivities) != pair_ids:
        raise ValueError(f"{method} requires exactly one sensitivity per candidate pair")
    dpo_logits = load_dpo_logits(config["sensitivities_path"]) if method in {"sharp_adapted", "w_sharp_adapted"} else {}
    if method in {"sharp_adapted", "w_sharp_adapted"} and set(dpo_logits) != pair_ids:
        raise ValueError(f"{method} requires exactly one DPO logit per candidate pair")
    sensitivity_summary = None
    if method in LOGIT_METHODS | GRADIENT_METHODS:
        if not config.get("sensitivity_summary_path"):
            raise ValueError(f"{method} requires sensitivity_summary_path for measured logit/gradient costs")
        sensitivity_summary = read_json(config["sensitivity_summary_path"])
        expected_mode = "logit" if method in LOGIT_METHODS else "gradient"
        actual_mode = sensitivity_summary.get("mode")
        if sensitivity_summary.get("status") != "completed" or (
            expected_mode == "logit" and actual_mode != "logit"
        ) or (expected_mode == "gradient" and actual_mode not in {"exact", "projected"}) or (
            method == ACTIVE_DPO_METHOD and actual_mode != "projected"
        ):
            raise ValueError(f"Sensitivity summary mode is incompatible with {method}")
        if sensitivity_summary.get("pairs_sha256") != sha256_file(config["pairs_path"]):
            raise ValueError("Sensitivity summary pair hash does not match allocation pairs")
        if sensitivity_summary.get("records_sha256") != sha256_file(config["sensitivities_path"]):
            raise ValueError("Sensitivity summary records hash does not match allocation inputs")
        if sensitivity_summary.get("cost_unit") != config["cost_unit"]:
            raise ValueError("Sensitivity summary cost unit does not match allocation")
    sensitivity_basis = sensitivity_summary["mode"] if method in {
        "update_risk", "sensitivity_only", POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD,
        *STRONG_UPDATE_RISK_METHODS,
    } else "not_used"
    default_judge = config["default_judge"]
    judge_info = {judge: float(value.get("information_weight", 1.0)) for judge, value in config["judges"].items()}
    if default_judge not in judge_info:
        raise ValueError("default_judge must occur in judges")
    if any(weight <= 0 or not math.isfinite(weight) for weight in judge_info.values()):
        raise ValueError("Judge information weights must be finite and positive")
    if information_weight_mode == INFORMATION_WEIGHT_MODE:
        judge_info = cost_model.calibrated_information_weights(set(judge_info))
    active_acquisition = None
    strong_judge = None
    active_lambda = None
    random_seed = None
    if method in STRONG_ONLY_METHODS:
        strong_judge = config.get("strong_judge")
        if strong_judge not in judge_info or strong_judge == default_judge:
            raise ValueError(f"{method} requires a non-default strong_judge")
    if method in STRONG_UPDATE_RISK_METHODS | {POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD} and (
        information_weight_mode != "equal" or judge_info[strong_judge] != 1.0
    ):
        raise ValueError(f"{method} is frozen to equal information weight w=1")
    if method in RANDOM_STRONG_METHODS | {POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD}:
        random_seed = config.get("random_seed")
        if not isinstance(random_seed, int) or isinstance(random_seed, bool):
            raise ValueError(f"{method} requires an explicit integer random_seed")
    if (
        config.get("experiment_id") == IMPROVEMENT2_EXPERIMENT_ID
        and method in IMPROVEMENT2_METHODS and random_seed != IMPROVEMENT2_RANDOM_SEED
    ):
        raise ValueError(
            f"{IMPROVEMENT2_EXPERIMENT_ID} requires random_seed={IMPROVEMENT2_RANDOM_SEED} for {method}"
        )
    if method in {RANDOM_STRONG_CAP2_METHOD, POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD} and config.get(
        "max_allocation_strong_votes_per_pair", 2,
    ) != 2:
        raise ValueError(f"{method} is frozen to two allocation strong votes per pair")
    if method == ACTIVE_DPO_METHOD:
        if config.get("projection_dim") != sensitivity_summary.get("projection_dim") or config.get("projection_seed") != sensitivity_summary.get("projection_seed"):
            raise ValueError("Registered projection dimension/seed do not match sensitivity summary")
        active_lambda = config.get("active_dpo_lambda")
        projections = load_normalized_projections(
            config["sensitivities_path"], pair_ids, config["projection_dim"], config["projection_seed"]
        )
        active_acquisition = StrongVoteAcquisition(projections, active_lambda)
    panel_audit = validate_complete_panel(votes, pair_ids, set(judge_info))
    collection_manifest = None
    collection_cost = None
    if config.get("collection_manifest_path"):
        collection_manifest = read_json(config["collection_manifest_path"])
        if collection_manifest.get("valid_panel_ready") is not True:
            raise ValueError("Collection manifest does not certify a complete valid panel")
        valid_output = collection_manifest.get("outputs", {}).get("valid_votes", {})
        if valid_output.get("sha256") != sha256_file(config["votes_path"]):
            raise ValueError("Vote bank hash does not match the collection manifest valid_votes output")
        collection_cost = collection_costs(collection_manifest)
    prior = float(config.get("beta_prior", 1.0))
    if prior <= 0:
        raise ValueError("beta_prior must be positive")
    selection_cost = float(config.get("selection_cost_per_action", 0.0))
    if not math.isfinite(selection_cost) or selection_cost < 0:
        raise ValueError("selection_cost_per_action must be finite and nonnegative")
    nonpositive_action = config.get("nonpositive_score_action", "continue")
    if nonpositive_action not in {"continue", "stop"}:
        raise ValueError("nonpositive_score_action must be continue or stop for every ranked method")
    spent, trace, revealed = 0.0, [], []
    budget_scope = (
        "revealed-vote + selection allocation budget only; not end-to-end; "
        "excludes vote-bank collection, sensitivity, controller, training, and final evaluation"
    )
    screening_role = config.get(
        "screening_role",
        "primary_development_screening" if cost_mode == "non_oracle_calibrated"
        else "offline_diagnostic_only",
    )

    def q(state: PairState) -> float:
        if not state.votes:
            raise ValueError("Strict history-calibrated q requires at least one revealed vote")
        return calibrators.predict(state.pair_id, state.votes)

    def deployment_cost(vote: dict[str, Any], judge: str) -> tuple[float, float]:
        if cost_mode == "oracle_next_vote":
            realized = float(vote["cost"])
            return realized, realized
        return cost_model.estimate_and_bound(judge, vote["input_tokens"])

    def allocation_actions_by_judge() -> dict[str, int]:
        counts = Counter(row["judge_id"] for row in trace if row["phase"] == "allocation")
        return {judge: counts.get(judge, 0) for judge in sorted(judge_info)}

    def fail_realized_overrun(action: dict[str, Any]) -> None:
        write_jsonl(output_dir / "allocation_trace.jsonl", trace)
        write_jsonl(output_dir / "revealed_votes.jsonl", revealed)
        failure = {
            "schema_version": 1, "method": method,
            "status": "failed_realized_budget_overrun",
            "pair_count": len(pairs), "budget": budget, "spent": spent,
            "remaining_budget": budget - spent, "cost_unit": config["cost_unit"],
            "revealed_vote_count": len(revealed),
            "cost_mode": cost_mode, "cost_model_path": (
                None if cost_model is None else str(Path(config["cost_model_path"]).resolve())
            ),
            "cost_model_sha256": cost_model_sha256,
            "information_weight_mode": information_weight_mode,
            "judge_information_weights": dict(sorted(judge_info.items())),
            "allocation_actions_by_judge": allocation_actions_by_judge(),
            "budget_scope": budget_scope, "screening_role": screening_role,
            "realized_budget_overrun": spent - budget,
            "failed_action": action,
            "config_path": str(Path(config_path).resolve()),
        }
        write_json(output_dir / "allocation_summary.json", failure)
        raise RuntimeError(
            f"Realized action cost exceeded budget after reveal at step {action['step']}; "
            "failure trace and summary were preserved"
        )

    def reveal(state: PairState, judge: str, phase: str, score: float | None = None) -> bool:
        nonlocal spent
        vote = bank.next_vote(state, judge)
        if vote is None:
            return False
        cost_estimate, cost_bound = deployment_cost(vote, judge)
        estimated_action_cost = cost_estimate + selection_cost
        action_cost_bound = cost_bound + selection_cost
        if spent + action_cost_bound > budget + 1e-12:
            return False
        use_no_vote_prior = phase == "initial" and not state.votes
        q_before = 0.5 if use_no_vote_prior else q(state)
        q_basis = "symmetric_no_vote_prior" if use_no_vote_prior else "history_calibrator"
        hybrid_first_action = (
            method == POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD
            and phase == "allocation" and state.judge_count(strong_judge) == 0
        )
        sensitivity_value = (
            sensitivities.get(state.pair_id)
            if method in {
                "update_risk", "sensitivity_only", POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD,
                *STRONG_UPDATE_RISK_METHODS,
            }
            else None
        )
        risk_before = update_risk(q_before, sensitivities.get(state.pair_id, 0.0))
        beta_a, beta_b = state.beta_parameters(prior)
        expected_absolute_reduction = None
        reduction_per_cost = None
        if method in {"update_risk", STRONG_POSTERIOR_UPDATE_RISK_METHOD} or hybrid_first_action:
            information_weight = judge_info[judge] if method == "update_risk" else 1.0
            expected_absolute_reduction, reduction_per_cost = risk_reduction_per_cost(
                q_before, sensitivity_value, cost_estimate, beta_a, beta_b,
                information_weight, selection_cost,
            )
        elif method == STRONG_STATIC_UPDATE_RISK_METHOD:
            expected_absolute_reduction, reduction_per_cost = strong_static_update_risk_per_cost(
                q_before, sensitivity_value, cost_estimate, selection_cost,
            )
        state.votes.append(vote)
        state.used_vote_ids.add(vote["vote_id"])
        revealed.append(vote)
        realized_vote_cost = float(vote["cost"])
        realized_action_cost = realized_vote_cost + selection_cost
        spent += realized_action_cost
        action = {
            "step": len(trace), "phase": phase, "pair_id": state.pair_id,
            "judge_id": judge, "vote_id": vote["vote_id"], "order": vote["order"],
            "q": q_before, "q_before": q_before, "q_basis": q_basis,
            "risk_before": risk_before, "score": score,
            "random_seed": (
                random_seed if method in RANDOM_STRONG_METHODS | {
                    POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD,
                } else None
            ),
            "random_score": (
                score if phase == "allocation" and (
                    method in RANDOM_STRONG_METHODS
                    or (method == POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD and not hybrid_first_action)
                ) else None
            ),
            "sensitivity_basis": sensitivity_basis, "sensitivity_value": sensitivity_value,
            "beta_a": beta_a, "beta_b": beta_b,
            "judge_information_weight": judge_info[judge],
            "expected_absolute_reduction": expected_absolute_reduction,
            "reduction_per_cost": reduction_per_cost,
            "cost_mode": cost_mode, "cost_estimate": cost_estimate, "cost_bound": cost_bound,
            "estimated_action_cost": estimated_action_cost, "action_cost_bound": action_cost_bound,
            "cost_model_sha256": cost_model_sha256,
            "realized_vote_cost": realized_vote_cost, "realized_action_cost": realized_action_cost,
            "vote_cost": realized_vote_cost, "selection_cost": selection_cost,
            "cost": realized_action_cost, "cumulative_cost": spent,
        }
        trace.append(action)
        if spent > budget + 1e-12:
            fail_realized_overrun(action)
        return True

    initial = int(config.get("initial_votes_per_pair", 2))
    if initial <= 0:
        raise ValueError(
            "initial_votes_per_pair must be positive; zero initialization cannot use "
            "strict history-calibrated candidate q"
        )
    initialization_cost_bound = 0.0
    for pair_id in sorted(states):
        simulated = PairState(pair_id)
        for _ in range(initial):
            vote = bank.next_vote(simulated, default_judge)
            if vote is None:
                raise ValueError(f"Pair {pair_id} lacks one of the {initial} required initial votes for {default_judge}")
            _, cost_bound = deployment_cost(vote, default_judge)
            initialization_cost_bound += selection_cost + cost_bound
            simulated.votes.append(vote)
            simulated.used_vote_ids.add(vote["vote_id"])
    if initialization_cost_bound > budget + 1e-12:
        raise ValueError(
            f"Uniform initialization has conservative cost bound {initialization_cost_bound} "
            f"{config['cost_unit']} for every pair, exceeding budget {budget}; "
            "no pair was partially initialized"
        )
    for _ in range(initial):
        for pair_id in sorted(states):
            if not reveal(states[pair_id], default_judge, "initial"):
                raise RuntimeError("Preflighted initialization became unavailable")
    initialization_cost = sum(
        row["realized_action_cost"] for row in trace if row["phase"] == "initial"
    )

    v_update_seconds = 0.0

    def candidates() -> list[tuple[float, str, str]]:
        if method == POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD:
            first_candidates = []
            second_candidates = []
            for pair_id, state in states.items():
                strong_count = state.judge_count(strong_judge)
                if strong_count >= 2:
                    continue
                vote = bank.next_vote(state, strong_judge)
                if vote is None:
                    continue
                cost_estimate, cost_bound = deployment_cost(vote, strong_judge)
                if spent + cost_bound + selection_cost > budget + 1e-12:
                    continue
                if strong_count == 0:
                    a, b = state.beta_parameters(prior)
                    _, score = risk_reduction_per_cost(
                        q(state), sensitivities[pair_id], cost_estimate, a, b,
                        1.0, selection_cost,
                    )
                    first_candidates.append((score, pair_id, strong_judge))
                else:
                    score = random_strong_vote_priority(random_seed, pair_id, vote["vote_id"])
                    second_candidates.append((score, pair_id, strong_judge))
            return first_candidates if first_candidates else second_candidates

        ranked = []
        for pair_id, state in states.items():
            probability = q(state)
            sensitivity = sensitivities.get(pair_id, 0.0)
            if method in {"uniform_hard", "uniform_soft", "uncertainty"}:
                judges = [default_judge]
            elif method in STRONG_ONLY_METHODS:
                judges = [strong_judge]
            elif method == "fixed_cascade":
                cascade = config.get("fixed_cascade", {})
                max_cheap = int(cascade.get("max_cheap_votes", 8))
                threshold = float(cascade.get("uncertainty_threshold", 0.05))
                if state.judge_count(default_judge) < max_cheap:
                    judges = [default_judge]
                elif probability * (1 - probability) >= threshold:
                    judges = [j for j in judge_info if j != default_judge]
                else:
                    judges = []
            else:
                judges = list(judge_info)
            if method == RANDOM_STRONG_CAP2_METHOD and state.judge_count(strong_judge) >= 2:
                continue
            for judge in judges:
                vote = bank.next_vote(state, judge)
                if vote is None:
                    continue
                cost_estimate, cost_bound = deployment_cost(vote, judge)
                estimated_action_cost = cost_estimate + selection_cost
                if spent + cost_bound + selection_cost > budget + 1e-12:
                    continue
                if method.startswith("uniform"):
                    score = 0.0
                elif method in {"uncertainty", "fixed_cascade"}:
                    score = probability * (1 - probability) / estimated_action_cost
                elif method == "sensitivity_only":
                    score = sensitivity ** 2 / estimated_action_cost
                elif method in {"sharp_adapted", "w_sharp_adapted"}:
                    score = sharp_acquisition(
                        dpo_logits[pair_id], weighted=method == "w_sharp_adapted"
                    ) / estimated_action_cost
                elif method in RANDOM_STRONG_METHODS:
                    score = random_strong_vote_priority(random_seed, pair_id, vote["vote_id"])
                elif method == ACTIVE_DPO_METHOD:
                    score = active_acquisition.acquisition(pair_id)
                elif method == STRONG_STATIC_UPDATE_RISK_METHOD:
                    _, score = strong_static_update_risk_per_cost(
                        probability, sensitivity, cost_estimate, selection_cost,
                    )
                else:
                    a, b = state.beta_parameters(prior)
                    information_weight = (
                        judge_info[judge] if method == "update_risk" else 1.0
                    )
                    _, score = risk_reduction_per_cost(
                        probability, sensitivity, cost_estimate, a, b,
                        information_weight, selection_cost,
                    )
                ranked.append((score, pair_id, judge))
        return ranked

    if method.startswith("uniform"):
        while True:
            progress = False
            for pair_id in sorted(states):
                if reveal(states[pair_id], default_judge, "allocation", 0.0):
                    progress = True
            if not progress:
                break
    else:
        while True:
            ranked = candidates()
            if not ranked:
                break
            score, pair_id, judge = max(ranked, key=lambda item: (item[0], item[1], item[2]))
            if (
                method not in RANDOM_STRONG_METHODS | {POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD}
                and score <= 0 and nonpositive_action == "stop"
            ):
                break
            if not reveal(states[pair_id], judge, "allocation", score):
                raise RuntimeError("Selected action became unavailable; allocator state is inconsistent")
            if method == ACTIVE_DPO_METHOD:
                update_started = time.perf_counter()
                active_acquisition.update(pair_id)
                v_update_seconds += time.perf_counter() - update_started
                trace[-1]["active_dpo_lambda"] = active_lambda
                trace[-1]["v_update_count"] = active_acquisition.update_count

    labels = []
    tied_pair_ids = set()
    for pair_id in sorted(states):
        state = states[pair_id]
        probability = q(state)
        raw_a = sum(v["canonical_choice"] == "A" for v in state.votes)
        raw_fraction = raw_a / len(state.votes) if state.votes else 0.5
        tied = raw_fraction == 0.5
        if tied:
            tied_pair_ids.add(pair_id)
        hard_label = 1 if raw_fraction > 0.5 else 0 if raw_fraction < 0.5 else None
        labels.append({
            "pair_id": pair_id, "method": method, "q": probability,
            "target_type": "hard" if method == "uniform_hard" else "soft",
            "raw_a_votes": raw_a, "raw_a_fraction": raw_fraction,
            "hard_label": hard_label, "soft_label": probability,
            "training_label": hard_label if method == "uniform_hard" else probability,
            "tie_break_applied": tied, "tie_break_rule": TIE_BREAK_RULE if tied else None,
            "vote_count": len(state.votes),
            "votes_by_judge": dict(Counter(v["judge_id"] for v in state.votes)),
            "sensitivity": sensitivities.get(pair_id),
            "dpo_logit": dpo_logits.get(pair_id),
            "update_risk": update_risk(probability, sensitivities.get(pair_id, 0.0)),
        })
    tie_breaks = deterministic_tie_breaks(tied_pair_ids)
    tie_audit = []
    for row in labels:
        if not row["tie_break_applied"]:
            continue
        assigned = tie_breaks[row["pair_id"]]
        row["hard_label"] = assigned
        if method == "uniform_hard":
            row["training_label"] = assigned
        tie_audit.append({
            "pair_id": row["pair_id"], "raw_a_fraction": row["raw_a_fraction"],
            "assigned_label": assigned, "canonical_choice": "A" if assigned == 1 else "B",
            "rule": TIE_BREAK_RULE,
        })
    output_dir = Path(output_dir)
    write_jsonl(output_dir / "revealed_votes.jsonl", revealed)
    write_jsonl(output_dir / "allocation_trace.jsonl", trace)
    write_jsonl(output_dir / "labels.jsonl", labels)
    write_jsonl(output_dir / "tie_audit.jsonl", tie_audit)
    controller_seconds = time.perf_counter() - started
    revealed_vote_cost = sum(float(vote["cost"]) for vote in revealed)
    components = {
        "revealed_judging_votes": revealed_vote_cost,
        "selection": selection_cost * len(revealed),
        "invalid_generation": 0.0,
        "model_loading": 0.0 if sensitivity_summary is None else sensitivity_summary["measured_model_load_gpu_hours"],
        "logit_sensitivity": 0.0 if sensitivity_summary is None else sensitivity_summary["measured_logit_gpu_hours"],
        "gradient_sensitivity": 0.0 if sensitivity_summary is None else sensitivity_summary["measured_gradient_gpu_hours"],
    }
    sources = {}
    if cost_model is not None:
        sources["deployment_cost_model"] = {
            "path": str(Path(config["cost_model_path"]).resolve()),
            "sha256": cost_model_sha256,
        }
    if sensitivity_summary is not None:
        sources["sensitivity_summary"] = {
            "path": str(Path(config["sensitivity_summary_path"]).resolve()),
            "sha256": sha256_file(config["sensitivity_summary_path"]),
        }
    offline_replay = {}
    if collection_cost is not None:
        offline_replay = {
            "full_vote_bank_collection_cost": collection_cost["total"],
            "full_vote_bank_invalid_generation_cost": collection_cost["invalid_generation"],
        }
        sources["collection_manifest"] = {
            "path": str(Path(config["collection_manifest_path"]).resolve()),
            "sha256": sha256_file(config["collection_manifest_path"]),
        }
    ledger = build_run_ledger(
        config.get("run_id", f"offline-{method}-{sha256_file(config['votes_path'])[:16]}"),
        method, config["cost_unit"], execution_mode="offline_replay",
        controller_seconds=controller_seconds, controller_cost_per_second=controller_rate,
        components=components,
        sensitivity_mode="none" if sensitivity_summary is None else sensitivity_summary["mode"],
        offline_replay=offline_replay, sources=sources,
        v_update_seconds=v_update_seconds if method == ACTIVE_DPO_METHOD else None,
        run_metadata=config.get("run_metadata", {}),
        comparison_manifest={
            "allocation_only": True,
            "end_to_end_total_savings_claim": False,
        },
    )
    summary = {
        "schema_version": 1, "method": method, "status": "completed_offline_replay",
        "pair_count": len(pairs), "budget": budget, "spent": spent,
        "remaining_budget": budget - spent, "cost_unit": config["cost_unit"],
        "allocation_cost": ledger["totals"]["allocation_cost"],
        "revealed_vote_count": len(revealed), "available_vote_count": len(votes),
        "initial_votes_per_pair": initial, "initialization_cost": initialization_cost,
        "nonpositive_score_action": nonpositive_action,
        "cost_mode": cost_mode,
        "cost_model_path": None if cost_model is None else str(Path(config["cost_model_path"]).resolve()),
        "cost_model_sha256": cost_model_sha256,
        "information_weight_mode": information_weight_mode,
        "judge_information_weights": dict(sorted(judge_info.items())),
        "allocation_actions_by_judge": allocation_actions_by_judge(),
        "budget_scope": budget_scope,
        "screening_role": screening_role,
        "vote_panel": {"complete": True, "balanced": True, "valid": True, "votes_per_pair_judge": panel_audit["votes_per_pair_judge"]},
        "votes_sha256": sha256_file(config["votes_path"]),
        "tie_audit": {
            "rule": TIE_BREAK_RULE, "tie_count": len(tie_audit),
            "assigned_A": sum(row["assigned_label"] == 1 for row in tie_audit),
            "assigned_B": sum(row["assigned_label"] == 0 for row in tie_audit),
        },
        "controller_seconds": controller_seconds,
        "active_dpo_adapted": None if method != ACTIVE_DPO_METHOD else {
            "official_activedpo_pair_selection": False,
            "action_space": "append one non-default strong-judge vote to one pair",
            "default_judge": default_judge, "strong_judge": strong_judge,
            "active_dpo_lambda": active_lambda,
            "projection_dim": config["projection_dim"], "projection_seed": config["projection_seed"],
            "phi": "L2-normalized projected LoRA gradient, fixed for this round",
            "v_initialization": "lambda * I", "v_update": "V += phi phi^T after every selected strong vote",
            "acquisition": "sqrt(phi^T V^-1 phi); no action-cost division",
            "v_update_count": active_acquisition.update_count,
            "v_update_seconds": v_update_seconds,
        },
        "random_strong_vote_adapted": None if method != RANDOM_STRONG_VOTE_METHOD else {
            "baseline": "adapted random strong-vote baseline",
            "action_space": "append one non-default strong-judge vote to one pair",
            "default_judge": default_judge, "strong_judge": strong_judge,
            "random_seed": random_seed, "hash_rule": RANDOM_STRONG_VOTE_HASH_RULE,
            "priority": "maximize SHA-256 first 64 bits / 2^64 over seed, pair_id, and vote_id",
            "uses_labels_or_sensitivities": False, "cost_optimized": False,
            "nonpositive_score_action_applies": False,
        },
        "random_strong_cap2_adapted": None if method != RANDOM_STRONG_CAP2_METHOD else {
            "baseline": "adapted random strong-vote baseline capped at two allocation votes per pair",
            "action_space": "append one non-default strong-judge vote to one pair with fewer than two allocation strong votes",
            "default_judge": default_judge, "strong_judge": strong_judge,
            "random_seed": random_seed, "hash_rule": RANDOM_STRONG_VOTE_HASH_RULE,
            "priority": "maximize SHA-256 first 64 bits / 2^64 over seed, pair_id, and vote_id among cap-eligible pairs",
            "max_allocation_strong_votes_per_pair": 2,
            "uses_labels_or_sensitivities": False, "cost_optimized": False,
            "nonpositive_score_action_applies": False,
        },
        "posterior_first_random_second_cap2_adapted": (
            None if method != POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD else {
                "method": method,
                "action_space": "append at most two non-default strong-judge votes per pair",
                "default_judge": default_judge, "strong_judge": strong_judge,
                "max_allocation_strong_votes_per_pair": 2,
                "first_stage": "while any affordable k=0 action exists, select only among k=0 pairs",
                "first_stage_score": "sensitivity^2*q*(1-q)/((n+1)^2*(cost_estimate+selection_cost))",
                "second_stage": "only when no affordable k=0 action exists, select among affordable k=1 pairs",
                "second_stage_priority": "maximize SHA-256 first 64 bits / 2^64 over seed, pair_id, and next vote_id",
                "random_seed": random_seed, "hash_rule": RANDOM_STRONG_VOTE_HASH_RULE,
                "information_weight_mode": "equal", "strong_information_weight": 1.0,
                "concentration": "n=a+b",
                "mean_reset": "alpha=n*q; beta=n*(1-q)",
                "evidence_count_source": "raw canonical A/B vote counts plus beta_prior pseudo-counts on each side",
                "nonpositive_score_action_applies": False,
                "scope": "local two-stage strong-only proxy only; does not guarantee final model quality",
            }
        ),
        "strong_update_risk_proxy": None if method not in STRONG_UPDATE_RISK_METHODS else {
            "method": method,
            "action_space": "append one non-default strong-judge vote to one pair",
            "default_judge": default_judge, "strong_judge": strong_judge,
            "information_weight_mode": "equal", "strong_information_weight": 1.0,
            "score": (
                "sensitivity^2*q*(1-q)/((n+1)^2*(cost_estimate+selection_cost))"
                if method == STRONG_POSTERIOR_UPDATE_RISK_METHOD else
                "sensitivity^2*q*(1-q)/(cost_estimate+selection_cost)"
            ),
            "concentration": "n=a+b" if method == STRONG_POSTERIOR_UPDATE_RISK_METHOD else None,
            "mean_reset": "alpha=n*q; beta=n*(1-q)" if method == STRONG_POSTERIOR_UPDATE_RISK_METHOD else None,
            "evidence_count_source": (
                "raw canonical A/B vote counts plus beta_prior pseudo-counts on each side"
                if method == STRONG_POSTERIOR_UPDATE_RISK_METHOD else None
            ),
            "scope": "local strong-only proxy only; does not guarantee final model quality",
        },
        "update_risk_beta_proxy": None if method != "update_risk" else {
            "concentration": "n=a+b",
            "mean_reset": "alpha=n*q; beta=n*(1-q)",
            "evidence_count_source": "raw canonical A/B vote counts plus beta_prior pseudo-counts on each side",
            "scope": "local proxy only; does not guarantee final model quality",
        },
        "cost_ledger": ledger,
        "warning": "Offline replay separates full-bank and counterfactual revealed-vote costs; neither is measured online execution or wall-time savings.",
        "config_path": str(Path(config_path).resolve()),
    }
    write_json(output_dir / "allocation_summary.json", summary)
    return summary
