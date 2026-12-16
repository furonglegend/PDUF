"""Calibration-fitted sensitivity surrogates with one-shot development evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .g1 import top_decile_metrics
from .io_utils import read_json, read_jsonl, sha256_file, write_json

FEATURE_MODES = ("length", "logit", "combined", "combined_interaction")
RIDGE_PENALTY = 1e-6
MIN_FEATURE_SCALE = 1e-12
LOGIT_EPSILON = 1e-12
RELATIVE_ERROR_EPSILON = 1e-12
RELATIVE_ERROR_QUANTILES = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)


@dataclass(frozen=True)
class _Split:
    name: str
    rows: list[dict[str, Any]]
    records_path: Path
    summary_path: Path
    records_sha256: str
    summary_sha256: str
    projection_dim: int
    projection_seed: int

    def provenance(self) -> dict[str, Any]:
        return {
            "split": self.name,
            "records_path": str(self.records_path),
            "records_sha256": self.records_sha256,
            "summary_path": str(self.summary_path),
            "summary_sha256": self.summary_sha256,
            "pair_count": len(self.rows),
        }


@dataclass(frozen=True)
class _FrozenModel:
    mode: str
    feature_names: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    intercept: float
    coefficients: np.ndarray

    def raw_predict(self, rows: list[dict[str, Any]]) -> np.ndarray:
        features = _feature_matrix(rows, self.mode)
        standardized = (features - self.mean) / self.scale
        linear_prediction = self.intercept + standardized @ self.coefficients
        with np.errstate(over="ignore", invalid="ignore"):
            raw_prediction = np.expm1(linear_prediction)
        if not np.isfinite(raw_prediction).all():
            raise ValueError(f"Nonfinite raw development prediction for {self.mode}")
        return raw_prediction

    def frozen_record(self, calibration: _Split) -> dict[str, Any]:
        feature_definitions = {
            "length": "log1p(response_tokens)",
            "logit": "log(max(1e-12, abs(dpo_logit)))",
        }
        if self.mode == "combined_interaction":
            feature_definitions["length_logit_interaction"] = "length * logit"
        return {
            "schema_version": 1,
            "status": "frozen_calibration_fit",
            "model_selection_performed": False,
            "feature_mode": self.mode,
            "feature_names": list(self.feature_names),
            "feature_definitions": feature_definitions,
            "target": "exact_norm",
            "target_transform": "log1p",
            "inverse_target_transform": "expm1",
            "prediction_lower_bound": 0.0,
            "intercept": self.intercept,
            "coefficients": {
                name: float(value) for name, value in zip(self.feature_names, self.coefficients)
            },
            "standardization": {
                "fitted_split": "calibration",
                "ddof": 0,
                "minimum_scale": MIN_FEATURE_SCALE,
                "mean": {name: float(value) for name, value in zip(self.feature_names, self.mean)},
                "scale": {name: float(value) for name, value in zip(self.feature_names, self.scale)},
            },
            "ridge_penalty": RIDGE_PENALTY,
            "intercept_penalized": False,
            "training": calibration.provenance(),
            "frozen_before_development_evaluation": True,
        }


def _finite_number(value: Any, description: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{description} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{description} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{description} must be a finite number")
    return number


def _validate_row(row: dict[str, Any], split: str) -> tuple[str, int, int]:
    pair_id = row.get("pair_id")
    if not isinstance(pair_id, str) or not pair_id:
        raise ValueError(f"{split} records require nonempty string pair_id values")
    prefix = f"{split} pair {pair_id}"
    if row.get("mode") != "projected":
        raise ValueError(f"{prefix} must have mode=projected")
    exact_norm = _finite_number(row.get("exact_norm"), f"{prefix} exact_norm")
    if exact_norm < 0:
        raise ValueError(f"{prefix} exact_norm must be nonnegative")
    response_tokens = _finite_number(row.get("response_tokens"), f"{prefix} response_tokens")
    if response_tokens < 0:
        raise ValueError(f"{prefix} response_tokens must be nonnegative")
    _finite_number(row.get("dpo_logit"), f"{prefix} dpo_logit")
    sensitivity = _finite_number(row.get("sensitivity"), f"{prefix} sensitivity")
    if sensitivity < 0:
        raise ValueError(f"{prefix} sensitivity must be nonnegative")

    projection_dim = row.get("projection_dim")
    if isinstance(projection_dim, bool) or not isinstance(projection_dim, int) or projection_dim <= 0:
        raise ValueError(f"{prefix} projection_dim must be a positive integer")
    projection_seed = row.get("projection_seed")
    if isinstance(projection_seed, bool) or not isinstance(projection_seed, int):
        raise ValueError(f"{prefix} projection_seed must be an integer")
    projection = row.get("projection")
    if not isinstance(projection, list) or len(projection) != projection_dim:
        raise ValueError(f"{prefix} projection length must equal projection_dim")
    projection_values = [
        _finite_number(value, f"{prefix} projection value") for value in projection
    ]
    projected_norm = math.hypot(*projection_values)
    # Projection norms are persisted from float32 torch tensors, whereas
    # math.hypot recomputes in float64. Allow only sub-ppm float32 roundoff.
    if not math.isclose(projected_norm, sensitivity, rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError(f"{prefix} sensitivity does not equal the projection norm")
    return pair_id, projection_dim, projection_seed


def _load_split(name: str, records_path: str | Path, summary_path: str | Path) -> _Split:
    records_path = Path(records_path).resolve()
    summary_path = Path(summary_path).resolve()
    summary = read_json(summary_path)
    if summary.get("status") != "completed" or summary.get("mode") != "projected":
        raise ValueError(f"{name} summary must describe completed projected sensitivity extraction")
    records_sha256 = sha256_file(records_path)
    if summary.get("records_sha256") != records_sha256:
        raise ValueError(f"{name} records SHA-256 does not match its summary")
    rows = list(read_jsonl(records_path))
    pair_count = summary.get("pair_count")
    if isinstance(pair_count, bool) or not isinstance(pair_count, int) or pair_count != len(rows):
        raise ValueError(f"{name} summary pair_count does not match its records")
    if not rows:
        raise ValueError(f"{name} records must be nonempty")

    pair_ids: set[str] = set()
    dimensions: set[int] = set()
    seeds: set[int] = set()
    for row in rows:
        pair_id, projection_dim, projection_seed = _validate_row(row, name)
        if pair_id in pair_ids:
            raise ValueError(f"{name} records contain duplicate pair_id: {pair_id}")
        pair_ids.add(pair_id)
        dimensions.add(projection_dim)
        seeds.add(projection_seed)
    if len(dimensions) != 1 or len(seeds) != 1:
        raise ValueError(f"{name} records must have consistent projection dimensions and seeds")
    projection_dim = dimensions.pop()
    projection_seed = seeds.pop()
    if summary.get("projection_dim") != projection_dim:
        raise ValueError(f"{name} summary projection_dim does not match its records")
    return _Split(
        name=name,
        rows=rows,
        records_path=records_path,
        summary_path=summary_path,
        records_sha256=records_sha256,
        summary_sha256=sha256_file(summary_path),
        projection_dim=projection_dim,
        projection_seed=projection_seed,
    )


def _feature_names(mode: str) -> tuple[str, ...]:
    if mode == "length":
        return ("length",)
    if mode == "logit":
        return ("logit",)
    if mode == "combined":
        return ("length", "logit")
    if mode == "combined_interaction":
        return ("length", "logit", "length_logit_interaction")
    raise ValueError(f"Unknown feature mode: {mode}")


def _feature_matrix(rows: list[dict[str, Any]], mode: str) -> np.ndarray:
    features = []
    for row in rows:
        length = math.log1p(float(row["response_tokens"]))
        logit = math.log(max(LOGIT_EPSILON, abs(float(row["dpo_logit"]))))
        values = {
            "length": length,
            "logit": logit,
            "length_logit_interaction": length * logit,
        }
        features.append([values[name] for name in _feature_names(mode)])
    matrix = np.asarray(features, dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError(f"Nonfinite surrogate features for {mode}")
    return matrix


def _fit_model(rows: list[dict[str, Any]], mode: str) -> _FrozenModel:
    features = _feature_matrix(rows, mode)
    target = np.log1p(np.asarray([float(row["exact_norm"]) for row in rows], dtype=float))
    mean = features.mean(axis=0)
    scale = features.std(axis=0, ddof=0)
    scale = np.where(scale > MIN_FEATURE_SCALE, scale, 1.0)
    standardized = (features - mean) / scale
    design = np.column_stack([np.ones(len(rows)), standardized])
    penalty = np.eye(design.shape[1]) * RIDGE_PENALTY
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ target)
    if not np.isfinite(coefficients).all():
        raise ValueError(f"Nonfinite fitted coefficients for {mode}")
    return _FrozenModel(
        mode=mode,
        feature_names=_feature_names(mode),
        mean=mean,
        scale=scale,
        intercept=float(coefficients[0]),
        coefficients=coefficients[1:],
    )


def _actual_by_pair(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {row["pair_id"]: float(row["exact_norm"]) for row in rows}


def _surrogate_metrics(
    rows: list[dict[str, Any]], raw_prediction: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not np.isfinite(raw_prediction).all():
        raise ValueError("Development predictions must be finite before nonnegative clipping")
    clipped = np.maximum(0.0, raw_prediction)
    clipped_pair_ids = [
        row["pair_id"] for row, value in zip(rows, raw_prediction) if value < 0.0
    ]
    predicted = {row["pair_id"]: float(value) for row, value in zip(rows, clipped)}
    actual = _actual_by_pair(rows)
    errors = np.asarray([actual[row["pair_id"]] for row in rows], dtype=float)
    differences = clipped - errors
    rmse = math.hypot(*(float(value) for value in differences)) / math.sqrt(len(rows))
    mae = math.fsum(abs(float(value)) / len(rows) for value in differences)
    metrics = top_decile_metrics(predicted, actual)
    metrics.update({"rmse": float(rmse), "mae": float(mae)})
    prediction = {
        "raw_predictions_finite": True,
        "inverse_target_transform": "expm1",
        "nonnegative_clipping": {
            "lower_bound": 0.0,
            "count": len(clipped_pair_ids),
            "pair_ids": clipped_pair_ids,
        },
    }
    return metrics, prediction


def _projected_diagnostic(rows: list[dict[str, Any]]) -> dict[str, Any]:
    projected = {row["pair_id"]: float(row["sensitivity"]) for row in rows}
    actual = _actual_by_pair(rows)
    result = top_decile_metrics(projected, actual)
    relative_errors = []
    for row in rows:
        exact_norm = float(row["exact_norm"])
        denominator = max(abs(exact_norm), RELATIVE_ERROR_EPSILON)
        relative_errors.append(abs(float(row["sensitivity"]) - exact_norm) / denominator)
    if not all(math.isfinite(value) for value in relative_errors):
        raise ValueError("Projected sensitivity relative errors must be finite")
    quantile_values = np.quantile(np.asarray(relative_errors, dtype=float), RELATIVE_ERROR_QUANTILES)
    result["relative_norm_error"] = {
        "definition": "abs(sensitivity - exact_norm) / max(abs(exact_norm), epsilon)",
        "epsilon": RELATIVE_ERROR_EPSILON,
        "exact_zero_count": sum(float(row["exact_norm"]) == 0.0 for row in rows),
        "quantile_method": "numpy.linear",
        "quantiles": {
            f"p{probability * 100:g}": float(value)
            for probability, value in zip(RELATIVE_ERROR_QUANTILES, quantile_values)
        },
    }
    return result


def fit_sensitivity_surrogates(
    calibration_records_path: str | Path,
    calibration_summary_path: str | Path,
    development_records_path: str | Path,
    development_summary_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Fit all presets on calibration only, then evaluate once on development."""
    calibration = _load_split("calibration", calibration_records_path, calibration_summary_path)
    development = _load_split("development", development_records_path, development_summary_path)
    calibration_pairs = {row["pair_id"] for row in calibration.rows}
    development_pairs = {row["pair_id"] for row in development.rows}
    overlap = calibration_pairs & development_pairs
    if overlap:
        raise ValueError(f"Calibration and development pair sets overlap: {sorted(overlap)[:5]}")
    if (
        calibration.projection_dim != development.projection_dim
        or calibration.projection_seed != development.projection_seed
    ):
        raise ValueError("Calibration and development projection dimensions and seeds must match")

    # Development labels and predictions are never inputs to any fitting step.
    frozen_models = {mode: _fit_model(calibration.rows, mode) for mode in FEATURE_MODES}
    model_records = {
        mode: model.frozen_record(calibration) for mode, model in frozen_models.items()
    }
    evaluations = {}
    for mode, model in frozen_models.items():
        raw_prediction = model.raw_predict(development.rows)
        metrics, prediction = _surrogate_metrics(development.rows, raw_prediction)
        evaluations[mode] = {
            "feature_mode": mode,
            "metrics": metrics,
            "prediction": prediction,
        }

    output_dir = Path(output_dir).resolve()
    model_dir = output_dir / "frozen_models"
    for mode in FEATURE_MODES:
        model_path = model_dir / f"{mode}.json"
        write_json(model_path, model_records[mode])
        evaluations[mode]["model_path"] = str(model_path)
        evaluations[mode]["model_sha256"] = sha256_file(model_path)

    result = {
        "schema_version": 1,
        "status": "completed_development_evaluation",
        "research_result": False,
        "split": "development",
        "evaluation_scope": "one_shot_development_after_calibration_fit",
        "test_set_used": False,
        "final_model_quality_evidence": False,
        "allocation_benefit_evidence": False,
        "warning": (
            "Development-only surrogate diagnostics; not test evidence, final model-quality "
            "evidence, or evidence of allocation benefit. All four models are reported without selection."
        ),
        "calibration": calibration.provenance(),
        "development": development.provenance(),
        "pair_ids_disjoint": True,
        "pair_overlap_count": 0,
        "projection_dim": calibration.projection_dim,
        "projection_seed": calibration.projection_seed,
        "model_selection_performed": False,
        "models": evaluations,
        "projected_sensitivity_diagnostic": _projected_diagnostic(development.rows),
    }
    evaluation_path = output_dir / "development_evaluation.json"
    write_json(evaluation_path, result)
    result["evaluation_path"] = str(evaluation_path)
    return result
