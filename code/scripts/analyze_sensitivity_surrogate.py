"""Development-only cross-validated diagnostics for cheap sensitivity surrogates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from budgeted_pref.io_utils import read_jsonl, sha256_file, write_json


def _features(row: dict, mode: str) -> list[float]:
    length = math.log1p(float(row["response_tokens"]))
    logit = math.log(max(1e-12, abs(float(row["dpo_logit"]))))
    if mode == "length":
        return [length]
    if mode == "logit":
        return [logit]
    if mode == "combined":
        return [length, logit]
    if mode == "combined_interaction":
        return [length, logit, length * logit]
    raise ValueError(f"Unknown feature mode {mode}")


def _fit_predict(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray) -> np.ndarray:
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    x = (train_x - mean) / scale
    z = (test_x - mean) / scale
    x = np.column_stack([np.ones(len(x)), x])
    z = np.column_stack([np.ones(len(z)), z])
    penalty = np.eye(x.shape[1]) * 1e-6
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(x.T @ x + penalty, x.T @ train_y)
    return np.expm1(z @ coefficients)


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | int]:
    k = math.ceil(len(actual) * 0.1)
    actual_top = set(np.argsort(-actual, kind="stable")[:k].tolist())
    predicted_top = set(np.argsort(-predicted, kind="stable")[:k].tolist())
    return {
        "spearman": float(spearmanr(actual, predicted).statistic),
        "top_decile_overlap": len(actual_top & predicted_top) / k,
        "top_decile_sensitivity_capture": float(actual[list(predicted_top)].sum() / actual[list(actual_top)].sum()),
        "rmse": float(np.sqrt(np.mean((actual - predicted) ** 2))),
        "mae": float(np.mean(np.abs(actual - predicted))),
        "pair_count": len(actual),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    rows = list(read_jsonl(args.records))
    if len(rows) < args.folds or args.folds < 2:
        raise ValueError("Cross-validation requires at least two folds and enough rows")
    actual = np.asarray([float(row["exact_norm"]) for row in rows])
    fold = np.asarray([
        int.from_bytes(hashlib.sha256(row["pair_id"].encode("utf-8")).digest()[:8], "big") % args.folds
        for row in rows
    ])
    results = {}
    for mode in ("length", "logit", "combined", "combined_interaction"):
        features = np.asarray([_features(row, mode) for row in rows])
        predicted = np.zeros(len(rows))
        for value in range(args.folds):
            test = fold == value
            train = ~test
            if not np.any(test) or not np.any(train):
                raise ValueError("Empty cross-validation fold")
            target = np.log1p(actual[train])
            predicted[test] = _fit_predict(features[train], target, features[test])
        results[mode] = _metrics(actual, predicted)
    write_json(args.output, {
        "status": "completed_development_diagnostic",
        "research_result": False,
        "split": "development",
        "evaluation": "deterministic pair-level out-of-fold cross-validation",
        "warning": "Development model-selection diagnostic only; final surrogate training requires disjoint calibration gradients and separate evaluation.",
        "records_path": str(Path(args.records).resolve()),
        "records_sha256": sha256_file(args.records),
        "fold_assignment": "SHA256(pair_id) modulo fold count",
        "fold_count": args.folds,
        "target": "exact_norm",
        "target_transform": "log1p",
        "feature_modes": results,
    })
    print(json.dumps({"status": "completed_development_diagnostic", "feature_modes": results}, indent=2))


if __name__ == "__main__":
    main()
