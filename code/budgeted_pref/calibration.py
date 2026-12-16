"""Calibrate judge vote fractions against isolated historical human labels."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .io_utils import read_jsonl, sha256_file, write_json
from .votes import aggregate_votes

EPS = 1e-6


def _clip(q: float) -> float:
    return min(1.0 - EPS, max(EPS, float(q)))


def _logit(q: float) -> float:
    q = _clip(q)
    return math.log(q / (1.0 - q))


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def calibration_metrics(probabilities: Iterable[float], labels: Iterable[int], bins: int = 10) -> dict[str, Any]:
    p = np.asarray(list(probabilities), dtype=float)
    y = np.asarray(list(labels), dtype=float)
    if len(p) == 0 or len(p) != len(y):
        raise ValueError("Calibration metrics need equally sized nonempty inputs")
    clipped = np.clip(p, EPS, 1 - EPS)
    reliability = []
    ece = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for index in range(bins):
        mask = (p >= edges[index]) & (p < edges[index + 1] if index < bins - 1 else p <= edges[index + 1])
        if mask.any():
            fraction = float(mask.mean())
            ece += fraction * abs(float(p[mask].mean()) - float(y[mask].mean()))
            reliability.append({"lower": float(edges[index]), "upper": float(edges[index + 1]), "count": int(mask.sum()), "mean_prediction": float(p[mask].mean()), "observed_frequency": float(y[mask].mean())})
    return {"count": len(p), "brier": float(np.mean((p - y) ** 2)), "log_loss": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))), "ece": float(ece), "reliability": reliability}


class IdentityCalibrator:
    def predict(self, raw: float) -> float:
        return _clip(raw)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "identity"}


class LogisticCalibrator:
    def __init__(self, weights: Iterable[float]):
        self.weights = list(map(float, weights))
        if len(self.weights) != 2:
            raise ValueError("Logistic calibrator needs intercept and slope")

    def predict(self, raw: float) -> float:
        return _clip(float(_sigmoid(self.weights[0] + self.weights[1] * _logit(raw))))

    def to_dict(self) -> dict[str, Any]:
        return {"type": "logistic", "weights": self.weights}

    @classmethod
    def fit(cls, raw: list[float], labels: list[int], l2: float = 1e-3) -> "LogisticCalibrator":
        if len(raw) != len(labels) or len(raw) < 2 or len(set(labels)) < 2:
            raise ValueError("Logistic calibration requires paired labels from both classes")
        x = np.column_stack([np.ones(len(raw)), np.asarray([_logit(v) for v in raw])])
        y = np.asarray(labels, dtype=float)
        weights = np.zeros(2)
        penalty = np.diag([0.0, l2])
        for _ in range(100):
            p = _sigmoid(x @ weights)
            gradient = x.T @ (p - y) + penalty @ weights
            information = x.T @ (x * (p * (1 - p))[:, None]) + penalty + np.eye(2) * 1e-9
            step = np.linalg.solve(information, gradient)
            weights -= step
            if np.max(np.abs(step)) < 1e-8:
                break
        return cls(weights)


class IsotonicCalibrator:
    def __init__(self, thresholds: Iterable[float], values: Iterable[float]):
        self.thresholds, self.values = list(map(float, thresholds)), list(map(float, values))
        if len(self.thresholds) != len(self.values) or not self.thresholds:
            raise ValueError("Invalid isotonic calibrator")

    def predict(self, raw: float) -> float:
        return _clip(float(np.interp(raw, self.thresholds, self.values)))

    def to_dict(self) -> dict[str, Any]:
        return {"type": "isotonic", "thresholds": self.thresholds, "values": self.values}

    @classmethod
    def fit(cls, raw: list[float], labels: list[int]) -> "IsotonicCalibrator":
        if len(raw) != len(labels) or len(raw) < 2 or len(set(labels)) < 2:
            raise ValueError("Isotonic calibration requires paired labels from both classes")
        order = np.argsort(raw, kind="stable")
        x, y = np.asarray(raw)[order], np.asarray(labels, dtype=float)[order]
        blocks = [[float(value), 1, float(x[i]), float(x[i])] for i, value in enumerate(y)]
        merged: list[list[float]] = []
        for block in blocks:
            merged.append(block)
            while len(merged) > 1 and merged[-2][0] / merged[-2][1] > merged[-1][0] / merged[-1][1]:
                right = merged.pop()
                left = merged.pop()
                merged.append([left[0] + right[0], left[1] + right[1], left[2], right[3]])
        thresholds, values = [], []
        for total, count, left, right in merged:
            thresholds.extend([left, right])
            values.extend([total / count, total / count])
        # np.interp expects increasing x; collapse duplicate endpoints by mean.
        unique = sorted(set(thresholds))
        means = [float(np.mean([v for t, v in zip(thresholds, values) if t == value])) for value in unique]
        return cls(unique, means)


def calibrator_from_dict(value: dict[str, Any]):
    kind = value["type"]
    if kind == "identity":
        return IdentityCalibrator()
    if kind == "logistic":
        return LogisticCalibrator(value["weights"])
    if kind == "isotonic":
        return IsotonicCalibrator(value["thresholds"], value["values"])
    if kind == "history_aware_joint_logistic":
        from .history_calibration import HistoryAwareJointCalibrator
        return HistoryAwareJointCalibrator.from_dict(value)
    raise ValueError(f"Unknown calibrator type: {kind}")


class CalibratorSet:
    def __init__(
        self,
        models: dict[str, Any],
        reference_type: str = "historical_human",
        joint_model: Any | None = None,
    ):
        if reference_type != "historical_human":
            raise ValueError("Primary calibration requires isolated historical human labels")
        self.models, self.reference_type = models, reference_type
        self.joint_model = joint_model

    def predict(self, pair_id: str, votes: Iterable[dict[str, Any]]) -> float:
        values = list(votes)
        if not values:
            return 0.5
        if self.joint_model is not None:
            return self.joint_model.predict(pair_id, values)
        grouped: dict[str, list[str]] = defaultdict(list)
        for vote in values:
            if vote["pair_id"] == pair_id:
                grouped[vote["judge_id"]].append(vote["canonical_choice"])
        estimates = []
        for judge, choices in grouped.items():
            if judge not in self.models:
                raise ValueError(f"No calibrator for judge {judge}")
            raw = sum(c == "A" for c in choices) / len(choices)
            estimates.append(self.models[judge].predict(raw))
        return float(np.mean(estimates)) if estimates else 0.5

    def to_dict(self) -> dict[str, Any]:
        if self.joint_model is not None:
            return {
                "schema_version": 2, "calibrator_type": "history_aware_joint_logistic",
                "reference_type": self.reference_type, "joint_model": self.joint_model.to_dict(),
            }
        return {"schema_version": 1, "reference_type": self.reference_type, "models": {judge: model.to_dict() for judge, model in self.models.items()}}


def load_calibrators(path: str | Path) -> CalibratorSet:
    import json
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if value.get("calibrator_type") == "history_aware_joint_logistic":
        from .history_calibration import HistoryAwareJointCalibrator
        model = HistoryAwareJointCalibrator.from_dict(value["joint_model"])
        return CalibratorSet({}, value.get("reference_type", ""), joint_model=model)
    return CalibratorSet({judge: calibrator_from_dict(model) for judge, model in value["models"].items()}, value.get("reference_type", ""))


def fit_calibrator_file(
    votes_path: str | Path,
    labels_path: str | Path,
    output_path: str | Path,
    method: str = "logistic",
    min_pairs: int = 20,
    history_vote_counts: Iterable[int] = (2, 4, 8),
    l2: float = 1e-3,
) -> dict[str, Any]:
    """Fit legacy per-judge models or one history-aware joint logistic model."""
    if method == "history_logistic":
        from .history_calibration import fit_history_calibrator_file
        return fit_history_calibrator_file(
            votes_path, labels_path, output_path, min_pairs=min_pairs,
            history_vote_counts=history_vote_counts, l2=l2,
        )
    from .votes import load_votes
    votes = load_votes(votes_path)
    labels = {str(row["pair_id"]): row["human_label"] for row in read_jsonl(labels_path)}
    if any(label not in (0, 1) for label in labels.values()):
        raise ValueError("Every human_label must be 0 or 1")
    raw = aggregate_votes(votes)
    models, reports = {}, {}
    judges = sorted({judge for _, judge in raw})
    for judge in judges:
        keys = [(pair, j) for (pair, j) in raw if j == judge and pair in labels]
        if len(keys) < min_pairs:
            raise ValueError(f"Judge {judge} has {len(keys)} labeled pairs; need {min_pairs}")
        x, y = [raw[k] for k in keys], [int(labels[k[0]]) for k in keys]
        model = LogisticCalibrator.fit(x, y) if method == "logistic" else IsotonicCalibrator.fit(x, y) if method == "isotonic" else None
        if model is None:
            raise ValueError("method must be logistic or isotonic")
        models[judge] = model
        reports[judge] = calibration_metrics([model.predict(v) for v in x], y)
    training_pair_ids = sorted({pair for pair, _ in raw if pair in labels})
    calibrators = CalibratorSet(models)
    payload = calibrators.to_dict()
    payload.update({
        "fit_split": "calibration",
        "training_pair_ids": training_pair_ids,
        "labels_sha256": sha256_file(labels_path),
        "votes_sha256": sha256_file(votes_path),
        "training_metrics": reports,
        "training_metrics_scope": "in_sample_diagnostic_only_not_G1_evidence",
        "training_metrics_warning": "Training metrics are fitted on calibration pairs and must not be used as G1 evidence; evaluate on disjoint development/test pairs.",
    })
    write_json(output_path, payload)
    return payload


def evaluate_calibrator_file(
    calibrator_path: str | Path,
    votes_path: str | Path,
    labels_path: str | Path,
    output_path: str | Path,
    evaluation_split: str = "development",
    bins: int = 10,
) -> dict[str, Any]:
    """Evaluate a saved calibrator only on pairs disjoint from its fit split."""
    import json
    from .votes import load_votes

    if evaluation_split not in {"development", "test"}:
        raise ValueError("evaluation_split must be development or test")
    if not isinstance(bins, int) or isinstance(bins, bool) or bins <= 0:
        raise ValueError("bins must be a positive integer")
    with Path(calibrator_path).open("r", encoding="utf-8") as handle:
        calibrator_payload = json.load(handle)
    if calibrator_payload.get("calibrator_type") == "history_aware_joint_logistic":
        from .history_calibration import evaluate_history_calibrator_file
        return evaluate_history_calibrator_file(
            calibrator_payload, calibrator_path, votes_path, labels_path, output_path,
            evaluation_split=evaluation_split, bins=bins,
        )
    training_pair_ids = calibrator_payload.get("training_pair_ids")
    if (
        not isinstance(training_pair_ids, list)
        or not training_pair_ids
        or not all(isinstance(pair_id, str) and pair_id for pair_id in training_pair_ids)
        or len(set(training_pair_ids)) != len(training_pair_ids)
        or training_pair_ids != sorted(training_pair_ids)
    ):
        raise ValueError("Calibrator lacks a valid sorted training_pair_ids manifest; refusing evaluation without isolation evidence")
    if calibrator_payload.get("fit_split") != "calibration":
        raise ValueError("Calibrator fit_split must be calibration")

    votes = load_votes(votes_path)
    labels = {str(row["pair_id"]): row["human_label"] for row in read_jsonl(labels_path)}
    if not labels or any(label not in (0, 1) for label in labels.values()):
        raise ValueError("Evaluation labels must be nonempty and every human_label must be 0 or 1")
    overlap = sorted(set(training_pair_ids) & set(labels))
    if overlap:
        raise ValueError(f"Evaluation pair_ids must be disjoint from training pair_ids; overlap: {overlap}")

    raw = aggregate_votes(votes)
    models = {
        judge: calibrator_from_dict(model)
        for judge, model in calibrator_payload["models"].items()
    }
    calibrators = CalibratorSet(models, calibrator_payload.get("reference_type", ""))
    reports = {}
    evaluation_pair_ids = set()
    judges = sorted({judge for pair, judge in raw if pair in labels})
    for judge in judges:
        if judge not in calibrators.models:
            raise ValueError(f"No calibrator for evaluation judge {judge}")
        keys = [(pair, j) for (pair, j) in raw if j == judge and pair in labels]
        y = [int(labels[key[0]]) for key in keys]
        judge_votes = [vote for vote in votes if vote["judge_id"] == judge and vote["pair_id"] in labels]
        judge_calibrator = CalibratorSet({judge: calibrators.models[judge]})
        reports[judge] = calibration_metrics(
            [judge_calibrator.predict(key[0], judge_votes) for key in keys], y, bins=bins
        )
        evaluation_pair_ids.update(key[0] for key in keys)
    if not reports:
        raise ValueError("No labeled evaluation votes match the saved calibrator")

    payload = {
        "schema_version": 1,
        "status": "completed",
        "fit_split": "calibration",
        "evaluation_split": evaluation_split,
        "calibrator_sha256": sha256_file(calibrator_path),
        "fit_votes_sha256": calibrator_payload["votes_sha256"],
        "fit_labels_sha256": calibrator_payload["labels_sha256"],
        "evaluation_votes_sha256": sha256_file(votes_path),
        "evaluation_labels_sha256": sha256_file(labels_path),
        "training_pair_count": len(training_pair_ids),
        "evaluation_pair_count": len(evaluation_pair_ids),
        "evaluation_pair_ids": sorted(evaluation_pair_ids),
        "pair_overlap_count": 0,
        "pair_ids_disjoint": True,
        "evaluation_metrics": reports,
    }
    write_json(output_path, payload)
    return payload
