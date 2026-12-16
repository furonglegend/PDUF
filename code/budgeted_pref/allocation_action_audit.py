"""Independent per-action recomputation for completed offline allocation replay."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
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
from .allocation import (
    PairState, STRONG_ONLY_METHODS, VoteBank, _load_calibrator, load_dpo_logits,
)
from .cost_ledger import ACTIVE_DPO_METHOD
from .data import canonicalize_pair
from .deployment_cost_model import INFORMATION_WEIGHT_MODE, load_deployment_cost_model
from .io_utils import read_json, read_jsonl, sha256_file
from .risk import (
    risk_reduction_per_cost, sharp_acquisition, strong_static_update_risk_per_cost,
    update_risk,
)
from .votes import load_votes, validate_complete_panel

_REL_TOL = 1e-9
_ABS_TOL = 1e-12
_PROJECTION_REL_TOL = 1e-6
_PROJECTION_ABS_TOL = 1e-8
_RANDOM_HASH_RULE = "sha256_random_strong_vote_v1"


def _random_priority(seed: int, pair_id: str, vote_id: str) -> float:
    """Independently reconstruct the baseline's stable hash priority."""
    payload = f"{_RANDOM_HASH_RULE}\0{seed}\0{pair_id}\0{vote_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") / float(1 << 64)


def _fail(step: int | str, field: str, expected: Any, actual: Any) -> None:
    raise ValueError(
        f"Offline action audit failed at step {step}, field {field}: "
        f"expected {expected!r}, got {actual!r}"
    )


def _expect(actual: dict[str, Any], field: str, expected: Any, step: int | str) -> None:
    if field not in actual:
        _fail(step, field, expected, "<missing>")
    if actual[field] != expected:
        _fail(step, field, expected, actual[field])


def _expect_number(
    actual: dict[str, Any], field: str, expected: float, step: int | str,
) -> None:
    if field not in actual:
        _fail(step, field, expected, "<missing>")
    value = actual[field]
    if isinstance(value, bool):
        _fail(step, field, expected, value)
    try:
        value = float(value)
    except (TypeError, ValueError):
        _fail(step, field, expected, value)
    if not math.isfinite(value) or not math.isclose(
        value, float(expected), rel_tol=_REL_TOL, abs_tol=_ABS_TOL,
    ):
        _fail(step, field, expected, actual[field])


def _expect_number_or_none(
    actual: dict[str, Any], field: str, expected: float | None, step: int,
) -> None:
    if expected is None:
        _expect(actual, field, None, step)
    else:
        _expect_number(actual, field, expected, step)


def _load_sensitivity_records(
    config: dict[str, Any], pair_ids: set[str], method: str,
) -> tuple[dict[str, float], dict[str, float], dict[str, Any] | None, str, Any]:
    """Load and authenticate method-specific sensitivity inputs."""
    if method not in {
        "update_risk", "sensitivity_only", "sharp_adapted", "w_sharp_adapted",
        ACTIVE_DPO_METHOD, POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD,
        *STRONG_UPDATE_RISK_METHODS,
    }:
        return {}, {}, None, "not_used", None
    records_path = config.get("sensitivities_path")
    summary_path = config.get("sensitivity_summary_path")
    if not records_path or not summary_path:
        raise ValueError(f"{method} action audit requires sensitivities_path and sensitivity_summary_path")
    rows = list(read_jsonl(records_path))
    summary = read_json(summary_path)
    if summary.get("status") != "completed":
        raise ValueError("Sensitivity summary is not completed")
    if summary.get("pairs_sha256") != sha256_file(config["pairs_path"]):
        raise ValueError("Sensitivity summary pair hash does not match allocation pairs")
    if summary.get("records_sha256") != sha256_file(records_path):
        raise ValueError("Sensitivity summary records hash does not match allocation inputs")
    if summary.get("cost_unit") != config["cost_unit"]:
        raise ValueError("Sensitivity summary cost unit does not match allocation")
    by_pair = {}
    for row in rows:
        pair_id = str(row.get("pair_id"))
        if pair_id in by_pair or pair_id not in pair_ids:
            raise ValueError(f"Duplicate or unknown sensitivity pair_id {pair_id}")
        by_pair[pair_id] = row
    if set(by_pair) != pair_ids:
        raise ValueError(f"Sensitivity pair coverage mismatch: {sorted(pair_ids - set(by_pair))}")

    if method in {"sharp_adapted", "w_sharp_adapted"}:
        if summary.get("mode") != "logit":
            raise ValueError("SHARP action audit requires logit sensitivity mode")
        logits = load_dpo_logits(records_path)
        return {}, logits, summary, "not_used", None

    if method == ACTIVE_DPO_METHOD:
        if summary.get("mode") != "projected":
            raise ValueError("ActiveDPO action audit requires projected sensitivity mode")
        if (
            config.get("projection_dim") != summary.get("projection_dim")
            or config.get("projection_seed") != summary.get("projection_seed")
        ):
            raise ValueError("ActiveDPO projection dim/seed do not match sensitivity summary")
        projections = load_normalized_projections(
            records_path, pair_ids, config["projection_dim"], config["projection_seed"],
        )
        acquisition = StrongVoteAcquisition(projections, config.get("active_dpo_lambda"))
        return {}, {}, summary, "not_used", acquisition

    basis = summary.get("mode")
    if basis not in {"exact", "projected"}:
        raise ValueError(f"{method} action audit requires exact or projected sensitivity mode")
    sensitivities = {}
    for pair_id, row in by_pair.items():
        if row.get("mode") != basis:
            raise ValueError(f"Sensitivity record mode does not match summary for {pair_id}")
        value = float(row.get("sensitivity", "nan"))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid sensitivity for {pair_id}")
        if basis == "exact":
            if "exact_norm" in row:
                _expect_number(row, "exact_norm", value, pair_id)
        else:
            if (
                "projection_dim" not in config
                or "projection_seed" not in config
                or config["projection_dim"] != summary.get("projection_dim")
                or config["projection_seed"] != summary.get("projection_seed")
            ):
                raise ValueError("Projected action audit requires matching registered config/summary projection_dim and projection_seed")
            vector = row.get("projection")
            if not isinstance(vector, list) or len(vector) != config["projection_dim"]:
                raise ValueError(f"Invalid projection dimension for {pair_id}")
            if row.get("projection_dim") != config["projection_dim"] or row.get("projection_seed") != config["projection_seed"]:
                raise ValueError(f"Projection parameters do not match registered values for {pair_id}")
            if any(isinstance(x, bool) or not math.isfinite(float(x)) for x in vector):
                raise ValueError(f"Nonfinite projection for {pair_id}")
            norm = math.hypot(*(float(x) for x in vector))
            if not math.isclose(value, norm, rel_tol=_PROJECTION_REL_TOL, abs_tol=_PROJECTION_ABS_TOL):
                raise ValueError(f"Projected sensitivity is not the projection L2 norm for {pair_id}")
        sensitivities[pair_id] = value
    return sensitivities, {}, summary, basis, None


def audit_offline_actions(
    config_path: str | Path,
    summary_path: str | Path,
    trace_path: str | Path,
) -> dict[str, Any]:
    """Rebuild every revealed state from vote IDs and fail on any mismatch.

    The returned evidence is an offline action-level diagnostic only. It does
    not certify online execution, final model quality, or a new allocation run.
    """
    config = read_json(config_path)
    summary = read_json(summary_path)
    trace = list(read_jsonl(trace_path))
    method = config.get("method")
    if method not in METHODS:
        raise ValueError(f"Unknown allocation method {method}")
    _expect(summary, "method", method, "summary")
    _expect(summary, "status", "completed_offline_replay", "summary")
    if Path(summary.get("config_path", "")).resolve() != Path(config_path).resolve():
        raise ValueError("Allocation summary config_path does not match the audited config")
    ledger = summary.get("cost_ledger", {})
    if ledger.get("execution_mode") != "offline_replay":
        raise ValueError("Action-level audit accepts only offline_replay ledgers")
    if ledger.get("offline_replay", {}).get("online_execution_cost") is not None:
        raise ValueError("Offline action audit cannot accept an online execution cost claim")

    pairs = [canonicalize_pair(row, index) for index, row in enumerate(read_jsonl(config["pairs_path"]))]
    pair_ids = {pair["pair_id"] for pair in pairs}
    if len(pair_ids) != len(pairs):
        raise ValueError("Duplicate pair_id in candidate pool")
    votes = load_votes(config["votes_path"], pair_ids)
    if {vote["cost_unit"] for vote in votes} != {config["cost_unit"]}:
        raise ValueError("Vote cost units do not match allocation config")
    validate_complete_panel(votes, pair_ids, set(config["judges"]))
    if summary.get("votes_sha256") != sha256_file(config["votes_path"]):
        raise ValueError("Allocation summary vote hash does not match the audited vote bank")
    bank = VoteBank(votes)
    states = {pair_id: PairState(pair_id) for pair_id in sorted(pair_ids)}
    calibrators = _load_calibrator(config, pair_ids)
    cost_mode = config.get("cost_mode", "non_oracle_calibrated")
    if cost_mode not in {"non_oracle_calibrated", "oracle_next_vote"}:
        raise ValueError("cost_mode must be non_oracle_calibrated or oracle_next_vote")
    information_weight_mode = config.get("information_weight_mode", "equal")
    if information_weight_mode not in {"equal", INFORMATION_WEIGHT_MODE}:
        raise ValueError("Invalid information_weight_mode")
    cost_model = None
    cost_model_sha256 = None
    if cost_mode == "non_oracle_calibrated" or information_weight_mode == INFORMATION_WEIGHT_MODE:
        if not config.get("cost_model_path"):
            raise ValueError("Action audit requires the frozen cost_model_path")
        cost_model = load_deployment_cost_model(config["cost_model_path"])
        if cost_model.payload.get("cost_unit") != config["cost_unit"]:
            raise ValueError("Deployment cost model cost_unit does not match allocation")
        cost_model_sha256 = sha256_file(config["cost_model_path"])
        if config.get("cost_model_sha256") not in {None, cost_model_sha256}:
            raise ValueError("Configured cost_model_sha256 does not match the frozen cost model")
    expected_cost_model_path = (
        None if cost_model is None else str(Path(config["cost_model_path"]).resolve())
    )
    _expect(summary, "cost_mode", cost_mode, "summary")
    _expect(summary, "cost_model_path", expected_cost_model_path, "summary")
    _expect(summary, "cost_model_sha256", cost_model_sha256, "summary")
    _expect(summary, "information_weight_mode", information_weight_mode, "summary")
    _expect(
        summary, "screening_role",
        config.get(
            "screening_role",
            "primary_development_screening" if cost_mode == "non_oracle_calibrated"
            else "offline_diagnostic_only",
        ),
        "summary",
    )
    _expect(
        summary, "budget_scope",
        "revealed-vote + selection allocation budget only; not end-to-end; "
        "excludes vote-bank collection, sensitivity, controller, training, and final evaluation",
        "summary",
    )
    sensitivities, dpo_logits, sensitivity_summary, sensitivity_basis, active_acquisition = _load_sensitivity_records(
        config, pair_ids, method,
    )

    default_judge = config["default_judge"]
    judge_info = {
        judge: float(value.get("information_weight", 1.0))
        for judge, value in config["judges"].items()
    }
    if default_judge not in judge_info or any(
        not math.isfinite(weight) or weight <= 0 for weight in judge_info.values()
    ):
        raise ValueError("Invalid default judge or information weights")
    if information_weight_mode == INFORMATION_WEIGHT_MODE:
        judge_info = cost_model.calibrated_information_weights(set(judge_info))
    _expect(summary, "judge_information_weights", dict(sorted(judge_info.items())), "summary")

    def deployment_cost(vote: dict[str, Any], judge: str) -> tuple[float, float]:
        if cost_mode == "oracle_next_vote":
            realized = float(vote["cost"])
            return realized, realized
        return cost_model.estimate_and_bound(judge, vote["input_tokens"])
    strong_judge = config.get("strong_judge") if method in STRONG_ONLY_METHODS else None
    random_seed = None
    if method in STRONG_ONLY_METHODS and (
        strong_judge not in judge_info or strong_judge == default_judge
    ):
        raise ValueError(f"{method} action audit requires a non-default strong_judge")
    if method in STRONG_UPDATE_RISK_METHODS | {POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD} and (
        information_weight_mode != "equal" or judge_info[strong_judge] != 1.0
    ):
        raise ValueError(f"{method} action audit is frozen to equal information weight w=1")
    if method in RANDOM_STRONG_METHODS | {POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD}:
        random_seed = config.get("random_seed")
        if not isinstance(random_seed, int) or isinstance(random_seed, bool):
            raise ValueError(f"{method} action audit requires an explicit integer random_seed")
    if (
        config.get("experiment_id") == IMPROVEMENT2_EXPERIMENT_ID
        and method in IMPROVEMENT2_METHODS and random_seed != IMPROVEMENT2_RANDOM_SEED
    ):
        raise ValueError(
            f"{IMPROVEMENT2_EXPERIMENT_ID} action audit requires "
            f"random_seed={IMPROVEMENT2_RANDOM_SEED} for {method}"
        )
    if method in {RANDOM_STRONG_CAP2_METHOD, POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD} and config.get(
        "max_allocation_strong_votes_per_pair", 2,
    ) != 2:
        raise ValueError(f"{method} action audit is frozen to two allocation strong votes per pair")
    if method == RANDOM_STRONG_VOTE_METHOD:
        metadata = summary.get("random_strong_vote_adapted")
        if not isinstance(metadata, dict):
            raise ValueError("Random strong-vote action audit requires adapted baseline summary metadata")
        for field, expected in (
            ("baseline", "adapted random strong-vote baseline"),
            ("action_space", "append one non-default strong-judge vote to one pair"),
            ("default_judge", default_judge), ("strong_judge", strong_judge),
            ("random_seed", random_seed), ("hash_rule", _RANDOM_HASH_RULE),
            ("uses_labels_or_sensitivities", False), ("cost_optimized", False),
            ("nonpositive_score_action_applies", False),
        ):
            _expect(metadata, field, expected, "summary")
    if method == RANDOM_STRONG_CAP2_METHOD:
        metadata = summary.get("random_strong_cap2_adapted")
        if not isinstance(metadata, dict):
            raise ValueError("random_strong_cap2 action audit requires capped baseline summary metadata")
        for field, expected in (
            ("default_judge", default_judge), ("strong_judge", strong_judge),
            ("random_seed", random_seed), ("hash_rule", _RANDOM_HASH_RULE),
            ("max_allocation_strong_votes_per_pair", 2),
            ("uses_labels_or_sensitivities", False), ("cost_optimized", False),
            ("nonpositive_score_action_applies", False),
        ):
            _expect(metadata, field, expected, "summary")
    if method == POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD:
        metadata = summary.get("posterior_first_random_second_cap2_adapted")
        if not isinstance(metadata, dict):
            raise ValueError("Hybrid action audit requires two-stage summary metadata")
        for field, expected in (
            ("method", method),
            ("action_space", "append at most two non-default strong-judge votes per pair"),
            ("default_judge", default_judge), ("strong_judge", strong_judge),
            ("max_allocation_strong_votes_per_pair", 2),
            ("first_stage", "while any affordable k=0 action exists, select only among k=0 pairs"),
            ("first_stage_score", "sensitivity^2*q*(1-q)/((n+1)^2*(cost_estimate+selection_cost))"),
            ("second_stage", "only when no affordable k=0 action exists, select among affordable k=1 pairs"),
            ("second_stage_priority", "maximize SHA-256 first 64 bits / 2^64 over seed, pair_id, and next vote_id"),
            ("random_seed", random_seed), ("hash_rule", _RANDOM_HASH_RULE),
            ("information_weight_mode", "equal"), ("strong_information_weight", 1.0),
            ("nonpositive_score_action_applies", False),
        ):
            _expect(metadata, field, expected, "summary")
    if method in STRONG_UPDATE_RISK_METHODS:
        metadata = summary.get("strong_update_risk_proxy")
        if not isinstance(metadata, dict):
            raise ValueError(f"{method} action audit requires strong risk summary metadata")
        for field, expected in (
            ("method", method),
            ("action_space", "append one non-default strong-judge vote to one pair"),
            ("default_judge", default_judge), ("strong_judge", strong_judge),
            ("information_weight_mode", "equal"), ("strong_information_weight", 1.0),
        ):
            _expect(metadata, field, expected, "summary")
    prior = float(config.get("beta_prior", 1.0))
    selection_cost = float(config.get("selection_cost_per_action", 0.0))
    budget = float(config["budget"])
    if prior <= 0 or not math.isfinite(prior) or selection_cost < 0 or not math.isfinite(selection_cost):
        raise ValueError("Invalid Beta prior or selection cost")

    spent = 0.0
    initialization_cost = 0.0
    initial_counts: Counter[str] = Counter()
    allocation_started = False
    for expected_step, action in enumerate(trace):
        _expect(action, "step", expected_step, expected_step)
        phase = action.get("phase")
        if phase not in {"initial", "allocation"}:
            _fail(expected_step, "phase", "initial or allocation", phase)
        if phase == "allocation":
            allocation_started = True
        elif allocation_started:
            _fail(expected_step, "phase", "no initialization after allocation", phase)
        pair_id = action.get("pair_id")
        if pair_id not in states:
            _fail(expected_step, "pair_id", "known candidate pair", pair_id)
        state = states[pair_id]
        use_no_vote_prior = phase == "initial" and not state.votes
        if not state.votes and not use_no_vote_prior:
            _fail(expected_step, "q", "nonempty history outside first initialization", action.get("q"))
        expected_q_basis = "symmetric_no_vote_prior" if use_no_vote_prior else "history_calibrator"
        probability = 0.5 if use_no_vote_prior else float(calibrators.predict(pair_id, state.votes))
        if "q_basis" in action:
            _expect(action, "q_basis", expected_q_basis, expected_step)
        judge = action.get("judge_id")
        if phase == "initial":
            expected_judges = [default_judge]
        elif method in {"uniform_hard", "uniform_soft", "uncertainty"}:
            expected_judges = [default_judge]
        elif method in STRONG_ONLY_METHODS:
            expected_judges = [strong_judge]
        elif method == "fixed_cascade":
            cascade = config.get("fixed_cascade", {})
            max_cheap = int(cascade.get("max_cheap_votes", 8))
            threshold = float(cascade.get("uncertainty_threshold", 0.05))
            if state.judge_count(default_judge) < max_cheap:
                expected_judges = [default_judge]
            elif probability * (1.0 - probability) >= threshold:
                expected_judges = [j for j in judge_info if j != default_judge]
            else:
                expected_judges = []
        else:
            expected_judges = list(judge_info)
        if judge not in expected_judges:
            _fail(expected_step, "judge_id", expected_judges, judge)
        vote = bank.next_vote(state, judge)
        if vote is None:
            _fail(expected_step, "vote_id", "next available real vote", action.get("vote_id"))
        for field in ("vote_id", "order"):
            _expect(action, field, vote[field], expected_step)
        _expect(action, "pair_id", vote["pair_id"], expected_step)
        if phase == "allocation" and method in RANDOM_STRONG_METHODS:
            random_candidates = []
            for candidate_pair, candidate_state in states.items():
                if (
                    method == RANDOM_STRONG_CAP2_METHOD
                    and candidate_state.judge_count(strong_judge) >= 2
                ):
                    continue
                candidate_vote = bank.next_vote(candidate_state, strong_judge)
                if candidate_vote is None:
                    continue
                _, candidate_bound = deployment_cost(candidate_vote, strong_judge)
                if spent + candidate_bound + selection_cost > budget + 1e-12:
                    continue
                random_candidates.append((
                    _random_priority(random_seed, candidate_pair, candidate_vote["vote_id"]),
                    candidate_pair, candidate_vote["vote_id"],
                ))
            if not random_candidates:
                _fail(expected_step, "random_action", "an affordable cap-eligible strong-vote action", None)
            _, expected_pair, expected_vote = max(random_candidates, key=lambda item: (item[0], item[1]))
            _expect(action, "pair_id", expected_pair, expected_step)
            _expect(action, "vote_id", expected_vote, expected_step)

        if phase == "allocation" and method == POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD:
            first_candidates = []
            second_candidates = []
            for candidate_pair, candidate_state in states.items():
                strong_count = candidate_state.judge_count(strong_judge)
                if strong_count >= 2:
                    continue
                candidate_vote = bank.next_vote(candidate_state, strong_judge)
                if candidate_vote is None:
                    continue
                candidate_estimate, candidate_bound = deployment_cost(candidate_vote, strong_judge)
                if spent + candidate_bound + selection_cost > budget + 1e-12:
                    continue
                if strong_count == 0:
                    candidate_a, candidate_b = candidate_state.beta_parameters(prior)
                    _, candidate_score = risk_reduction_per_cost(
                        float(calibrators.predict(candidate_pair, candidate_state.votes)),
                        sensitivities[candidate_pair], candidate_estimate,
                        candidate_a, candidate_b, 1.0, selection_cost,
                    )
                    first_candidates.append((candidate_score, candidate_pair, candidate_vote["vote_id"]))
                else:
                    second_candidates.append((
                        _random_priority(random_seed, candidate_pair, candidate_vote["vote_id"]),
                        candidate_pair, candidate_vote["vote_id"],
                    ))
            eligible_candidates = first_candidates if first_candidates else second_candidates
            if not eligible_candidates:
                _fail(expected_step, "hybrid_action", "an affordable cap-eligible strong-vote action", None)
            _, expected_pair, expected_vote = max(
                eligible_candidates, key=lambda item: (item[0], item[1]),
            )
            _expect(action, "pair_id", expected_pair, expected_step)
            _expect(action, "vote_id", expected_vote, expected_step)

        beta_a, beta_b = state.beta_parameters(prior)
        sensitivity_value = (
            sensitivities.get(pair_id)
            if method in {
                "update_risk", "sensitivity_only", POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD,
                *STRONG_UPDATE_RISK_METHODS,
            }
            else None
        )
        risk_before = update_risk(probability, sensitivities.get(pair_id, 0.0))
        cost_estimate, cost_bound = deployment_cost(vote, judge)
        estimated_action_cost = cost_estimate + selection_cost
        action_cost_bound = cost_bound + selection_cost
        if spent + action_cost_bound > budget + 1e-12:
            _fail(expected_step, "action_cost_bound", "action within conservative remaining budget", spent + action_cost_bound)
        realized_vote_cost = float(vote["cost"])
        realized_action_cost = realized_vote_cost + selection_cost
        expected_absolute_reduction = None
        reduction_per_cost = None
        hybrid_first_action = (
            method == POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD
            and phase == "allocation" and state.judge_count(strong_judge) == 0
        )
        if method in {"update_risk", STRONG_POSTERIOR_UPDATE_RISK_METHOD} or hybrid_first_action:
            information_weight = judge_info[judge] if method == "update_risk" else 1.0
            expected_absolute_reduction, reduction_per_cost = risk_reduction_per_cost(
                probability, sensitivity_value, cost_estimate, beta_a, beta_b,
                information_weight, selection_cost,
            )
        elif method == STRONG_STATIC_UPDATE_RISK_METHOD:
            expected_absolute_reduction, reduction_per_cost = strong_static_update_risk_per_cost(
                probability, sensitivity_value, cost_estimate, selection_cost,
            )
        _expect_number(action, "q", probability, expected_step)
        _expect_number(action, "q_before", probability, expected_step)
        _expect_number(action, "risk_before", risk_before, expected_step)
        _expect(
            action, "random_seed",
            random_seed if method in RANDOM_STRONG_METHODS | {
                POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD,
            } else None,
            expected_step,
        )
        _expect(action, "sensitivity_basis", sensitivity_basis, expected_step)
        _expect_number_or_none(action, "sensitivity_value", sensitivity_value, expected_step)
        _expect_number(action, "beta_a", beta_a, expected_step)
        _expect_number(action, "beta_b", beta_b, expected_step)
        _expect_number(action, "judge_information_weight", judge_info[judge], expected_step)
        _expect(action, "cost_mode", cost_mode, expected_step)
        _expect_number(action, "cost_estimate", cost_estimate, expected_step)
        _expect_number(action, "cost_bound", cost_bound, expected_step)
        _expect_number(action, "estimated_action_cost", estimated_action_cost, expected_step)
        _expect_number(action, "action_cost_bound", action_cost_bound, expected_step)
        _expect(action, "cost_model_sha256", cost_model_sha256, expected_step)
        _expect_number(action, "realized_vote_cost", realized_vote_cost, expected_step)
        _expect_number(action, "realized_action_cost", realized_action_cost, expected_step)
        _expect_number(action, "vote_cost", realized_vote_cost, expected_step)
        _expect_number(action, "selection_cost", selection_cost, expected_step)
        _expect_number(action, "cost", realized_action_cost, expected_step)
        _expect_number_or_none(action, "expected_absolute_reduction", expected_absolute_reduction, expected_step)
        _expect_number_or_none(action, "reduction_per_cost", reduction_per_cost, expected_step)

        if phase == "initial":
            expected_score = None
        elif method.startswith("uniform"):
            expected_score = 0.0
        elif method in {"uncertainty", "fixed_cascade"}:
            expected_score = probability * (1.0 - probability) / estimated_action_cost
        elif method == "sensitivity_only":
            expected_score = sensitivity_value ** 2 / estimated_action_cost
        elif method in {"sharp_adapted", "w_sharp_adapted"}:
            expected_score = sharp_acquisition(
                dpo_logits[pair_id], weighted=method == "w_sharp_adapted",
            ) / estimated_action_cost
        elif method in RANDOM_STRONG_METHODS:
            expected_score = _random_priority(random_seed, pair_id, vote["vote_id"])
        elif method == POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD:
            expected_score = (
                reduction_per_cost if hybrid_first_action
                else _random_priority(random_seed, pair_id, vote["vote_id"])
            )
        elif method == ACTIVE_DPO_METHOD:
            expected_score = active_acquisition.acquisition(pair_id)
        else:
            expected_score = reduction_per_cost
        _expect_number_or_none(action, "score", expected_score, expected_step)
        _expect_number_or_none(
            action, "random_score",
            expected_score if phase == "allocation" and (
                method in RANDOM_STRONG_METHODS
                or (method == POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD and not hybrid_first_action)
            ) else None,
            expected_step,
        )

        state.votes.append(vote)
        state.used_vote_ids.add(vote["vote_id"])
        spent += realized_action_cost
        if spent > budget + 1e-12:
            _fail(expected_step, "realized_action_cost", "completed run within realized budget", spent)
        _expect_number(action, "cumulative_cost", spent, expected_step)
        if phase == "initial":
            initial_counts[pair_id] += 1
            initialization_cost += realized_action_cost
        elif method == ACTIVE_DPO_METHOD:
            active_acquisition.update(pair_id)
            _expect_number(action, "active_dpo_lambda", active_acquisition.regularization, expected_step)
            _expect(action, "v_update_count", active_acquisition.update_count, expected_step)

    initial = int(config.get("initial_votes_per_pair", 2))
    if initial < 0 or any(initial_counts[pair_id] != initial for pair_id in pair_ids):
        raise ValueError("Offline action audit initialization counts do not match config")
    _expect(summary, "initial_votes_per_pair", initial, "summary")
    _expect(summary, "pair_count", len(pairs), "summary")
    _expect(summary, "revealed_vote_count", len(trace), "summary")
    _expect(summary, "available_vote_count", len(votes), "summary")
    _expect(summary, "cost_unit", config["cost_unit"], "summary")
    _expect_number(summary, "budget", budget, "summary")
    _expect_number(summary, "spent", spent, "summary")
    _expect_number(summary, "remaining_budget", budget - spent, "summary")
    _expect_number(summary, "initialization_cost", initialization_cost, "summary")
    components = ledger.get("components", {})
    _expect_number(components, "revealed_judging_votes", sum(
        float(vote["cost"]) for state in states.values() for vote in state.votes
    ), "summary")
    _expect_number(components, "selection", selection_cost * len(trace), "summary")
    allocation_counts = Counter(
        action["judge_id"] for action in trace if action["phase"] == "allocation"
    )
    expected_allocation_counts = {
        judge: allocation_counts.get(judge, 0) for judge in sorted(judge_info)
    }
    _expect(summary, "allocation_actions_by_judge", expected_allocation_counts, "summary")
    ledger_sources = ledger.get("sources", {})
    if cost_model is None:
        if "deployment_cost_model" in ledger_sources:
            _fail("summary", "sources.deployment_cost_model", None, ledger_sources["deployment_cost_model"])
    else:
        _expect(ledger_sources, "deployment_cost_model", {
            "path": expected_cost_model_path, "sha256": cost_model_sha256,
        }, "summary")

    input_hashes = {
        "config": sha256_file(config_path),
        "pairs": sha256_file(config["pairs_path"]),
        "votes": sha256_file(config["votes_path"]),
        "summary": sha256_file(summary_path),
        "trace": sha256_file(trace_path),
    }
    if config.get("calibrator_path"):
        input_hashes["calibrator"] = sha256_file(config["calibrator_path"])
    if cost_model is not None:
        input_hashes["deployment_cost_model"] = cost_model_sha256
    if sensitivity_summary is not None:
        input_hashes["sensitivities"] = sha256_file(config["sensitivities_path"])
        input_hashes["sensitivity_summary"] = sha256_file(config["sensitivity_summary_path"])
    return {
        "status": "passed",
        "diagnostic_type": "offline_action_level_diagnostic",
        "execution_mode": "offline_replay",
        "method": method,
        "action_count": len(trace),
        "allocation_action_count": sum(action["phase"] == "allocation" for action in trace),
        "allocation_actions_by_judge": expected_allocation_counts,
        "initial_votes_per_pair": initial,
        "spent": spent,
        "cost_unit": config["cost_unit"],
        "cost_mode": cost_mode,
        "cost_model_sha256": cost_model_sha256,
        "input_hashes": input_hashes,
        "checks": [
            "real_vote_id_order_and_state_reconstruction",
            "q_beta_counts_information_weight_and_risk",
            "method_score_estimated_cost_and_conservative_bound",
            "frozen_cost_model_hash_and_realized_cost_reconciliation",
            "summary_ledger_and_initialization_reconciliation",
            "sensitivity_records_hash_and_projection_parameters",
        ],
        "online_execution": False,
        "model_quality_evidence": False,
        "warning": "Offline action-level diagnostic only; not an online execution or model-quality claim.",
    }
