"""History-aware joint calibration from real votes with fixed G1 evaluation states."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .calibration import calibration_metrics
from .io_utils import read_jsonl, sha256_file, write_json
from .votes import load_votes, validate_complete_panel

CALIBRATOR_TYPE = "history_aware_joint_logistic"
HISTORY_RULE = "fixed_balanced_ab_ba_prefix_cheap_strong_v1"
TRAINING_HISTORY_RULE = "all_nonempty_cheap_strong_counts_ab_ba_prefix_v1"
DEFAULT_VOTE_COUNTS = (2, 4, 8)
JUDGES = ("cheap", "strong")
COUNT_SCALE = 8.0
MAX_VOTES_PER_JUDGE = int(COUNT_SCALE)
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 1729
BOOTSTRAP_CONFIDENCE = 0.95
EPS = 1e-6


def _sigmoid(value: np.ndarray | float) -> np.ndarray:
    value = np.asarray(value, dtype=float)
    return np.where(value >= 0, 1.0 / (1.0 + np.exp(-value)), np.exp(value) / (1.0 + np.exp(value)))


def _payload_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_vote_counts(vote_counts: Iterable[int]) -> tuple[int, ...]:
    values = tuple(vote_counts)
    if (
        not values
        or any(isinstance(value, bool) or not isinstance(value, int) or value not in DEFAULT_VOTE_COUNTS for value in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError("history_vote_counts must be unique integers selected from 2, 4, 8")
    return tuple(sorted(values))


def _state_specs(vote_counts: Iterable[int]) -> list[dict[str, Any]]:
    """Fixed balanced states used by G1 evaluation, independent of fit coverage."""
    specs = []
    for combination in ("cheap_only", "strong_only", "mixed"):
        for vote_count in _validate_vote_counts(vote_counts):
            if combination == "cheap_only":
                counts = {"cheap": vote_count, "strong": 0}
                selection = {"cheap": {"AB": vote_count // 2, "BA": vote_count // 2}}
            elif combination == "strong_only":
                counts = {"cheap": 0, "strong": vote_count}
                selection = {"strong": {"AB": vote_count // 2, "BA": vote_count // 2}}
            else:
                counts = {"cheap": vote_count // 2, "strong": vote_count // 2}
                if vote_count == 2:
                    # One vote per judge: opposite orders preserve overall AB/BA balance.
                    selection = {"cheap": {"AB": 1}, "strong": {"BA": 1}}
                else:
                    per_order = vote_count // 4
                    selection = {
                        judge: {"AB": per_order, "BA": per_order}
                        for judge in JUDGES
                    }
            specs.append({
                "state_id": f"{combination}_n{vote_count}",
                "judge_combination": combination.replace("_only", "").replace("mixed", "cheap+strong"),
                "vote_count": vote_count,
                "judge_vote_counts": counts,
                "selection": selection,
            })
    return specs


def _training_state_specs() -> list[dict[str, Any]]:
    """Every nonempty deployment count state reachable from two 8-vote panels."""
    specs = []
    for cheap in range(MAX_VOTES_PER_JUDGE + 1):
        for strong in range(MAX_VOTES_PER_JUDGE + 1):
            vote_count = cheap + strong
            if vote_count == 0:
                continue
            counts = {"cheap": cheap, "strong": strong}
            selection = {
                judge: {"AB": (count + 1) // 2, "BA": count // 2}
                for judge, count in counts.items()
                if count
            }
            combination = "cheap+strong" if cheap and strong else "cheap" if cheap else "strong"
            specs.append({
                "state_id": f"joint_c{cheap}_s{strong}",
                "judge_combination": combination,
                "vote_count": vote_count,
                "judge_vote_counts": counts,
                "selection": selection,
            })
    return specs


def _build_history_states(
    votes: Iterable[dict[str, Any]],
    pair_id: str,
    specs: list[dict[str, Any]],
    require_balanced: bool,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for vote in votes:
        if vote["pair_id"] != pair_id:
            continue
        judge = vote["judge_id"]
        if judge not in JUDGES:
            raise ValueError(f"History calibration supports only cheap/strong votes, not {judge}")
        grouped[(judge, vote["order"])].append(vote)
    for values in grouped.values():
        values.sort(key=lambda vote: (vote["sample_index"], vote["vote_id"]))
    states = []
    for spec in specs:
        selected = []
        for judge in JUDGES:
            for order, count in sorted(spec["selection"].get(judge, {}).items()):
                available = grouped.get((judge, order), [])
                if len(available) < count:
                    raise ValueError(
                        f"Pair {pair_id} lacks {count} {judge} {order} votes required by "
                        f"{spec['state_id']}; no history state was fabricated"
                    )
                selected.extend(available[:count])
        orders = Counter(vote["order"] for vote in selected)
        if len(selected) != spec["vote_count"] or (
            require_balanced and orders["AB"] != orders["BA"]
        ):
            raise RuntimeError(f"Internal history construction is invalid for {pair_id}/{spec['state_id']}")
        states.append({"pair_id": pair_id, **spec, "votes": selected})
    return states


def build_history_states(
    votes: Iterable[dict[str, Any]],
    pair_id: str,
    vote_counts: Iterable[int] = DEFAULT_VOTE_COUNTS,
) -> list[dict[str, Any]]:
    """Select the fixed deterministic balanced prefixes used by G1 evaluation."""
    return _build_history_states(votes, pair_id, _state_specs(vote_counts), require_balanced=True)


def build_history_training_states(
    votes: Iterable[dict[str, Any]],
    pair_id: str,
) -> list[dict[str, Any]]:
    """Cover all 80 nonempty count states using only real AB/BA prefixes."""
    return _build_history_states(votes, pair_id, _training_state_specs(), require_balanced=False)


def _feature_names() -> list[str]:
    names = ["intercept", "overall_a_fraction", "total_vote_count_over_8"]
    for judge in JUDGES:
        names.extend([
            f"{judge}:present", f"{judge}:missing",
            f"{judge}:a_fraction", f"{judge}:vote_count_over_8",
        ])
    return names


def _features_from_votes(votes: list[dict[str, Any]]) -> np.ndarray:
    if not votes:
        raise ValueError("History features require at least one vote")
    counts = Counter()
    a_counts = Counter()
    for vote in votes:
        judge = vote["judge_id"]
        choice = vote["canonical_choice"]
        if judge not in JUDGES or choice not in {"A", "B"}:
            raise ValueError("History features require canonical A/B votes from cheap/strong judges")
        counts[judge] += 1
        a_counts[judge] += choice == "A"
    total = sum(counts.values())
    features = [1.0, sum(a_counts.values()) / total, total / COUNT_SCALE]
    for judge in JUDGES:
        present = counts[judge] > 0
        features.extend([
            float(present), float(not present),
            a_counts[judge] / counts[judge] if present else 0.0,
            counts[judge] / COUNT_SCALE,
        ])
    return np.asarray(features, dtype=float)


def _coverage_key(state: dict[str, Any]) -> tuple[int, int]:
    counts = state["judge_vote_counts"]
    return int(counts["cheap"]), int(counts["strong"])


class HistoryAwareJointCalibrator:
    """One joint logistic model with exact deployment-state coverage checks."""

    def __init__(
        self,
        weights: Iterable[float],
        covered_states: list[dict[str, Any]],
        history_construction: dict[str, Any],
    ):
        self.weights = np.asarray(list(weights), dtype=float)
        self.feature_names = _feature_names()
        if self.weights.shape != (len(self.feature_names),) or not np.isfinite(self.weights).all():
            raise ValueError("Joint calibrator weights do not match finite history features")
        if not covered_states:
            raise ValueError("Joint calibrator requires nonempty covered_states")
        self.covered_states = covered_states
        self.coverage = {}
        for state in covered_states:
            key = _coverage_key(state)
            if key in self.coverage:
                raise ValueError(f"Duplicate joint-calibrator state coverage: {key}")
            self.coverage[key] = state
        self.history_construction = history_construction

    @property
    def vote_counts(self) -> tuple[int, ...]:
        # Evaluation remains on the configured fixed states, not the 80 fit states.
        configured = self.history_construction.get("vote_counts")
        if configured is not None:
            return _validate_vote_counts(configured)
        # Backward-compatible fallback for early payloads without a manifest value.
        return tuple(sorted({int(state["vote_count"]) for state in self.covered_states}))

    def state_and_features(
        self,
        pair_id: str,
        votes: Iterable[dict[str, Any]],
    ) -> tuple[dict[str, Any], np.ndarray]:
        values = list(votes)
        if any(vote["pair_id"] != pair_id for vote in values):
            raise ValueError("Joint calibrator votes must all belong to the requested pair_id")
        counts = Counter(vote["judge_id"] for vote in values)
        if set(counts) - set(JUDGES):
            raise ValueError(f"Unknown judge in deployment history: {sorted(set(counts) - set(JUDGES))}")
        key = (counts["cheap"], counts["strong"])
        if key not in self.coverage:
            raise ValueError(
                f"Deployment history state is not covered by training: "
                f"judge_vote_counts={{'cheap': {key[0]}, 'strong': {key[1]}}}"
            )
        return self.coverage[key], _features_from_votes(values)

    def predict(self, pair_id: str, votes: Iterable[dict[str, Any]]) -> float:
        _, features = self.state_and_features(pair_id, votes)
        probability = float(_sigmoid(self.weights @ features))
        return min(1.0 - EPS, max(EPS, probability))

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": CALIBRATOR_TYPE,
            "judges": list(JUDGES),
            "feature_names": self.feature_names,
            "weights": self.weights.tolist(),
            "covered_states": self.covered_states,
            "history_construction": self.history_construction,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "HistoryAwareJointCalibrator":
        if value.get("type") != CALIBRATOR_TYPE or value.get("judges") != list(JUDGES):
            raise ValueError("Invalid history-aware joint calibrator type or judge identities")
        if value.get("feature_names") != _feature_names():
            raise ValueError("Joint calibrator feature schema does not match this implementation")
        return cls(value["weights"], value["covered_states"], value["history_construction"])


def _fit_weighted_logistic(
    features: np.ndarray,
    labels: np.ndarray,
    sample_weights: np.ndarray,
    l2: float,
) -> np.ndarray:
    if not math.isfinite(l2) or l2 <= 0:
        raise ValueError("Joint logistic l2 must be finite and positive")
    weights = np.zeros(features.shape[1], dtype=float)
    penalty = np.eye(features.shape[1], dtype=float) * l2
    penalty[0, 0] = 0.0
    for _ in range(200):
        probabilities = _sigmoid(features @ weights)
        gradient = features.T @ (sample_weights * (probabilities - labels)) + penalty @ weights
        curvature = sample_weights * probabilities * (1 - probabilities)
        information = features.T @ (features * curvature[:, None]) + penalty + np.eye(features.shape[1]) * 1e-9
        step = np.linalg.solve(information, gradient)
        weights -= step
        if not np.isfinite(weights).all():
            raise ValueError("Joint logistic fitting produced nonfinite weights")
        if np.max(np.abs(step)) < 1e-8:
            break
    return weights


def _read_labels(path: str | Path) -> dict[str, int]:
    labels = {}
    for row in read_jsonl(path):
        pair_id = str(row["pair_id"])
        label = row["human_label"]
        if pair_id in labels or label not in (0, 1):
            raise ValueError("Historical human labels require unique pair_id and human_label 0/1")
        labels[pair_id] = int(label)
    if not labels:
        raise ValueError("Historical human labels must be nonempty")
    return labels


def _training_pair_ids(payload: dict[str, Any]) -> list[str]:
    pairs = payload.get("training_pair_ids")
    if (
        not isinstance(pairs, list) or not pairs
        or not all(isinstance(pair, str) and pair for pair in pairs)
        or pairs != sorted(pairs) or len(set(pairs)) != len(pairs)
    ):
        raise ValueError("Calibrator lacks a valid sorted training_pair_ids manifest")
    return pairs


def _state_audit_rows(states: list[dict[str, Any]], labels: dict[str, int]) -> list[dict[str, Any]]:
    rows = []
    for state in states:
        rows.append({
            "pair_id": state["pair_id"], "state_id": state["state_id"],
            "judge_combination": state["judge_combination"], "vote_count": state["vote_count"],
            "judge_vote_counts": state["judge_vote_counts"],
            "vote_ids": [vote["vote_id"] for vote in state["votes"]],
            "human_label": labels[state["pair_id"]],
            "features": _features_from_votes(state["votes"]).tolist(),
        })
    return rows


def _metric_reports(
    probabilities: list[float],
    labels: list[int],
    states: list[dict[str, Any]],
    bins: int,
) -> dict[str, Any]:
    reports: dict[str, Any] = {"overall": calibration_metrics(probabilities, labels, bins=bins)}
    for field, name in (("judge_combination", "by_judge_combination"), ("vote_count", "by_vote_count")):
        strata = {}
        for value in sorted({state[field] for state in states}, key=str):
            indices = [index for index, state in enumerate(states) if state[field] == value]
            strata[str(value)] = calibration_metrics(
                [probabilities[index] for index in indices],
                [labels[index] for index in indices], bins=bins,
            )
        reports[name] = strata
    return reports


def _labeled_panel(
    votes: list[dict[str, Any]],
    pair_ids: list[str],
    required_votes: int,
) -> list[dict[str, Any]]:
    selected = [vote for vote in votes if vote["pair_id"] in set(pair_ids)]
    judges = {vote["judge_id"] for vote in selected}
    if judges != set(JUDGES):
        raise ValueError(f"History calibration requires exactly cheap/strong panel judges; found {sorted(judges)}")
    audit = validate_complete_panel(selected, set(pair_ids), set(JUDGES))
    if audit["votes_per_pair_judge"] < required_votes:
        raise ValueError(
            f"Balanced history construction requires at least {required_votes} votes per pair/judge; "
            f"found {audit['votes_per_pair_judge']}; unsupported states are not fabricated"
        )
    return selected


def fit_history_calibrator_file(
    votes_path: str | Path,
    labels_path: str | Path,
    output_path: str | Path,
    min_pairs: int = 20,
    history_vote_counts: Iterable[int] = DEFAULT_VOTE_COUNTS,
    l2: float = 1e-3,
) -> dict[str, Any]:
    """Fit one joint model; each pair has total sample weight one."""
    vote_counts = _validate_vote_counts(history_vote_counts)
    if not isinstance(min_pairs, int) or isinstance(min_pairs, bool) or min_pairs <= 0:
        raise ValueError("min_pairs must be a positive integer")
    votes = load_votes(votes_path)
    labels = _read_labels(labels_path)
    pair_ids = sorted(labels)
    if len(pair_ids) < min_pairs:
        raise ValueError(f"Joint history calibration has {len(pair_ids)} labeled pairs; need {min_pairs}")
    if len(set(labels.values())) < 2:
        raise ValueError("Joint history calibration requires both human-label classes")
    # Full 8-vote panels are required even when G1 evaluates a configured subset.
    panel = _labeled_panel(votes, pair_ids, MAX_VOTES_PER_JUDGE)
    training_specs = _training_state_specs()
    evaluation_specs = _state_specs(vote_counts)
    states = [
        state
        for pair_id in pair_ids
        for state in build_history_training_states(panel, pair_id)
    ]
    audit_rows = _state_audit_rows(states, labels)
    features = np.asarray([row["features"] for row in audit_rows], dtype=float)
    targets = np.asarray([row["human_label"] for row in audit_rows], dtype=float)
    # Every pair contributes the same 80-state set and has total weight one.
    states_per_pair = Counter(row["pair_id"] for row in audit_rows)
    sample_weights = np.asarray([
        1.0 / states_per_pair[row["pair_id"]] for row in audit_rows
    ], dtype=float)
    coefficients = _fit_weighted_logistic(features, targets, sample_weights, float(l2))
    history_construction = {
        # Legacy fields continue to describe the fixed evaluation construction.
        "rule": HISTORY_RULE,
        "judges": list(JUDGES),
        "vote_counts": list(vote_counts),
        "states": evaluation_specs,
        "ab_ba_balanced": True,
        "training_coverage_rule": TRAINING_HISTORY_RULE,
        "training_state_count": len(training_specs),
        "training_states_per_pair": len(training_specs),
        "training_states": training_specs,
        "training_coverage_counts": "cheap_and_strong_each_0_through_8_excluding_0_0",
        "training_selection_rule": "per_judge_sorted_AB_prefix_ceil_n_over_2_then_BA_prefix_floor_n_over_2",
        "training_ab_ba_balanced": False,
        "evaluation_rule": HISTORY_RULE,
        "evaluation_state_count": len(evaluation_specs),
        "evaluation_states": evaluation_specs,
        "pair_weighting": "each_pair_total_sample_weight_equals_one",
        "source": "complete_balanced_prerecorded_vote_bank_only_no_synthetic_votes",
    }
    model = HistoryAwareJointCalibrator(coefficients, training_specs, history_construction)
    fitted_probabilities = _sigmoid(features @ model.weights).tolist()
    reports = _metric_reports(fitted_probabilities, targets.astype(int).tolist(), states, bins=10)
    payload = {
        "schema_version": 2,
        "calibrator_type": CALIBRATOR_TYPE,
        "reference_type": "historical_human",
        "joint_model": model.to_dict(),
        "fit_split": "calibration",
        "training_pair_ids": pair_ids,
        "training_pair_count": len(pair_ids),
        "training_state_count": len(states),
        "labels_sha256": sha256_file(labels_path),
        "votes_sha256": sha256_file(votes_path),
        "history_construction": history_construction,
        "history_construction_sha256": _payload_sha256(history_construction),
        "training_states_sha256": _payload_sha256(audit_rows),
        "training_metrics": {"overall": reports["overall"]},
        "training_stratified_metrics": {
            "by_judge_combination": reports["by_judge_combination"],
            "by_vote_count": reports["by_vote_count"],
        },
        "training_metrics_scope": "in_sample_diagnostic_only_not_G1_evidence",
        "training_metrics_warning": "Training states are fitted on calibration pairs; use disjoint development/test pairs for evidence.",
    }
    write_json(output_path, payload)
    return payload


def _paired_bootstrap_interval(differences: np.ndarray) -> dict[str, Any]:
    """Percentile CI over pair-level differences; states are averaged beforehand."""
    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Paired bootstrap requires finite nonempty pair-level differences")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, len(values), size=(BOOTSTRAP_SAMPLES, len(values)))
    bootstrap_means = values[indices].mean(axis=1)
    alpha = 1.0 - BOOTSTRAP_CONFIDENCE
    lower, upper = np.quantile(bootstrap_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "method": "pair_level_percentile_bootstrap",
        "metric": "brier_score",
        "difference_direction": "history_minus_identity_negative_favors_history",
        "independence_unit": "pair_id",
        "resample_count": BOOTSTRAP_SAMPLES,
        "seed": BOOTSTRAP_SEED,
        "confidence_level": BOOTSTRAP_CONFIDENCE,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
    }


def _full_coverage_evaluation(
    model: HistoryAwareJointCalibrator,
    panel: list[dict[str, Any]],
    evaluation_pairs: list[str],
    labels: dict[str, int],
    bins: int,
) -> dict[str, Any]:
    """Evaluate all count states while retaining pair as the independent unit."""
    specs = _training_state_specs()
    states = [
        state
        for pair_id in evaluation_pairs
        for state in build_history_training_states(panel, pair_id)
    ]
    if len(states) != len(evaluation_pairs) * len(specs):
        raise RuntimeError("Full history evaluation did not construct exactly 80 states per pair")
    history_probabilities = np.asarray([
        model.predict(state["pair_id"], state["votes"]) for state in states
    ], dtype=float)
    identity_probabilities = np.asarray([
        sum(vote["canonical_choice"] == "A" for vote in state["votes"]) / len(state["votes"])
        for state in states
    ], dtype=float)
    targets = np.asarray([labels[state["pair_id"]] for state in states], dtype=int)
    history_brier = (history_probabilities - targets) ** 2
    identity_brier = (identity_probabilities - targets) ** 2
    brier_differences = history_brier - identity_brier

    overall = {
        "history": calibration_metrics(history_probabilities, targets, bins=bins),
        "identity": calibration_metrics(identity_probabilities, targets, bins=bins),
        "mean_brier_difference_history_minus_identity": float(np.mean(brier_differences)),
    }
    strata = {}
    for state_index, spec in enumerate(specs):
        indices = np.arange(state_index, len(states), len(specs))
        counts = spec["judge_vote_counts"]
        key = f"cheap={counts['cheap']},strong={counts['strong']}"
        strata[key] = {
            "state_id": spec["state_id"],
            "judge_vote_counts": counts,
            "pair_count": len(evaluation_pairs),
            "history": calibration_metrics(history_probabilities[indices], targets[indices], bins=bins),
            "identity": calibration_metrics(identity_probabilities[indices], targets[indices], bins=bins),
            "mean_brier_difference_history_minus_identity": float(np.mean(brier_differences[indices])),
        }
    worst_state = min(
        strata.values(),
        key=lambda row: (-row["history"]["brier"], row["state_id"]),
    )

    state_count = len(specs)
    pair_history_brier = history_brier.reshape(len(evaluation_pairs), state_count).mean(axis=1)
    pair_identity_brier = identity_brier.reshape(len(evaluation_pairs), state_count).mean(axis=1)
    pair_differences = pair_history_brier - pair_identity_brier
    pair_rows = [
        {
            "pair_id": pair_id,
            "history_mean_brier_over_80_states": float(pair_history_brier[index]),
            "identity_mean_brier_over_80_states": float(pair_identity_brier[index]),
            "brier_difference_history_minus_identity": float(pair_differences[index]),
        }
        for index, pair_id in enumerate(evaluation_pairs)
    ]
    bootstrap = {
        **_paired_bootstrap_interval(pair_differences),
        "pair_count": len(evaluation_pairs),
        "state_count_per_pair": state_count,
        "pair_aggregation": "mean_over_all_80_states_within_each_pair_before_resampling",
        "observed_mean_difference": float(np.mean(pair_differences)),
        "pair_differences": pair_rows,
    }
    audit_rows = _state_audit_rows(states, labels)
    return {
        "schema_version": 1,
        "status": "completed",
        "rule": TRAINING_HISTORY_RULE,
        "pair_count": len(evaluation_pairs),
        "state_count": state_count,
        "evaluation_observation_count": len(states),
        "independence_unit": "pair_id",
        "dependence_warning": "The 80 states reuse votes and labels within each pair and are not independent samples.",
        "source": "complete_balanced_prerecorded_vote_bank_only_no_synthetic_votes",
        "metrics": {
            "overall": overall,
            "by_judge_vote_counts": strata,
            "worst_state": worst_state,
            "worst_state_selection": "maximum_history_brier_then_lexicographic_state_id",
        },
        "paired_bootstrap": bootstrap,
        "state_audit_sha256": _payload_sha256(audit_rows),
    }


def evaluate_history_calibrator_file(
    calibrator_payload: dict[str, Any],
    calibrator_path: str | Path,
    votes_path: str | Path,
    labels_path: str | Path,
    output_path: str | Path,
    evaluation_split: str = "development",
    bins: int = 10,
) -> dict[str, Any]:
    """Evaluate fixed diagnostics and all 80 states on disjoint real-vote pairs."""
    if evaluation_split not in {"development", "test"}:
        raise ValueError("evaluation_split must be development or test")
    if not isinstance(bins, int) or isinstance(bins, bool) or bins <= 0:
        raise ValueError("bins must be a positive integer")
    if calibrator_payload.get("fit_split") != "calibration":
        raise ValueError("Calibrator fit_split must be calibration")
    training_pairs = _training_pair_ids(calibrator_payload)
    labels = _read_labels(labels_path)
    overlap = sorted(set(training_pairs) & set(labels))
    if overlap:
        raise ValueError(f"Evaluation pair_ids must be disjoint from training pair_ids; overlap: {overlap}")
    model = HistoryAwareJointCalibrator.from_dict(calibrator_payload["joint_model"])
    expected_coverage = {_coverage_key(spec) for spec in _training_state_specs()}
    if set(model.coverage) != expected_coverage:
        raise ValueError("Full disjoint history evaluation requires exact 80-state training coverage")
    votes = load_votes(votes_path)
    evaluation_pairs = sorted(labels)
    panel = _labeled_panel(votes, evaluation_pairs, MAX_VOTES_PER_JUDGE)
    states = [
        state
        for pair_id in evaluation_pairs
        for state in build_history_states(panel, pair_id, model.vote_counts)
    ]
    probabilities = [model.predict(state["pair_id"], state["votes"]) for state in states]
    targets = [labels[state["pair_id"]] for state in states]
    reports = _metric_reports(probabilities, targets, states, bins)
    audit_rows = _state_audit_rows(states, labels)
    full_coverage = _full_coverage_evaluation(model, panel, evaluation_pairs, labels, bins)
    payload = {
        "schema_version": 2,
        "status": "completed",
        "calibrator_type": CALIBRATOR_TYPE,
        "fit_split": "calibration",
        "evaluation_split": evaluation_split,
        "calibrator_sha256": sha256_file(calibrator_path),
        "fit_votes_sha256": calibrator_payload["votes_sha256"],
        "fit_labels_sha256": calibrator_payload["labels_sha256"],
        "evaluation_votes_sha256": sha256_file(votes_path),
        "evaluation_labels_sha256": sha256_file(labels_path),
        "training_pair_count": len(training_pairs),
        "evaluation_pair_count": len(evaluation_pairs),
        "evaluation_state_count": len(states),
        "evaluation_pair_ids": evaluation_pairs,
        "pair_overlap_count": 0,
        "pair_ids_disjoint": True,
        "evaluation_metrics": reports,
        "evaluation_history_states_sha256": _payload_sha256(audit_rows),
        "full_coverage_evaluation": full_coverage,
        "history_construction_sha256": calibrator_payload["history_construction_sha256"],
    }
    write_json(output_path, payload)
    return payload
