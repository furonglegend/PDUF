import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from budgeted_pref.io_utils import read_json, sha256_file, write_json, write_jsonl
from budgeted_pref.sensitivity_surrogate import FEATURE_MODES, fit_sensitivity_surrogates


def _row(
    pair_id,
    response_tokens,
    dpo_logit,
    exact_norm,
    sensitivity=None,
    projection_dim=2,
    projection_seed=17,
):
    sensitivity = exact_norm if sensitivity is None else sensitivity
    return {
        "pair_id": pair_id,
        "mode": "projected",
        "exact_norm": exact_norm,
        "sensitivity": sensitivity,
        "projection": [sensitivity] + [0.0] * (projection_dim - 1),
        "projection_dim": projection_dim,
        "projection_seed": projection_seed,
        "dpo_logit": dpo_logit,
        "response_tokens": response_tokens,
    }


def _write_split(root, name, rows, summary_overrides=None):
    directory = root / name
    records_path = directory / "sensitivities.jsonl"
    summary_path = directory / "sensitivity_summary.json"
    write_jsonl(records_path, rows)
    summary = {
        "status": "completed",
        "mode": "projected",
        "pair_count": len(rows),
        "projection_dim": rows[0]["projection_dim"],
        "records_sha256": sha256_file(records_path),
    }
    if summary_overrides:
        summary.update(summary_overrides)
    write_json(summary_path, summary)
    return records_path, summary_path


def _fixture(root):
    calibration_rows = []
    for index in range(12):
        length = float(index + 3)
        exact_norm = math.expm1(length - 2.0)
        calibration_rows.append(_row(
            f"cal-{index}",
            round(math.exp(length) - 1.0),
            (-1 if index % 2 else 1) * math.exp(-2.0 + 0.1 * index),
            exact_norm,
            sensitivity=exact_norm * 1.05,
        ))
    development_rows = []
    for index in range(10):
        exact_norm = float(index)
        development_rows.append(_row(
            f"dev-{index}", 0, math.exp(-3.0 + 0.2 * index), exact_norm,
            sensitivity=exact_norm * 1.1,
        ))
    calibration = _write_split(root, "calibration", calibration_rows)
    development = _write_split(root, "development", development_rows)
    return calibration, development, calibration_rows, development_rows


def _run(root, calibration, development, output_name="out"):
    return fit_sensitivity_surrogates(
        *calibration,
        *development,
        root / output_name,
    )


class SensitivitySurrogateTests(unittest.TestCase):
    def test_all_four_models_use_calibration_only_standardization(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            calibration, development, calibration_rows, _ = _fixture(root)
            result = _run(root, calibration, development)
            self.assertEqual(tuple(result["models"]), FEATURE_MODES)
            self.assertFalse(result["model_selection_performed"])
            expected = np.log1p(np.asarray([row["response_tokens"] for row in calibration_rows]))
            for mode in FEATURE_MODES:
                model_path = root / "out" / "frozen_models" / f"{mode}.json"
                self.assertTrue(model_path.is_file())
                model = read_json(model_path)
                self.assertEqual(model["status"], "frozen_calibration_fit")
                self.assertEqual(model["training"]["split"], "calibration")
                self.assertEqual(model["training"]["records_sha256"], sha256_file(calibration[0]))
                self.assertNotIn("development", model)
                self.assertFalse(model["intercept_penalized"])
                self.assertEqual(model["ridge_penalty"], 1e-6)
            length_model = read_json(root / "out" / "frozen_models" / "length.json")
            self.assertAlmostEqual(length_model["standardization"]["mean"]["length"], float(expected.mean()))
            self.assertAlmostEqual(length_model["standardization"]["scale"]["length"], float(expected.std(ddof=0)))
            self.assertEqual(length_model["standardization"]["ddof"], 0)
            self.assertEqual(length_model["feature_names"], ["length"])

    def test_development_metrics_clipping_and_projected_diagnostic(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            calibration, development, _, development_rows = _fixture(root)
            result = _run(root, calibration, development)
            self.assertEqual(result["split"], "development")
            self.assertFalse(result["test_set_used"])
            self.assertFalse(result["final_model_quality_evidence"])
            self.assertFalse(result["allocation_benefit_evidence"])
            self.assertTrue(result["pair_ids_disjoint"])
            for mode in FEATURE_MODES:
                evaluation = result["models"][mode]
                metrics = evaluation["metrics"]
                for key in (
                    "spearman_correlation", "top_decile_overlap_rate",
                    "top_decile_total_error_capture_rate", "rmse", "mae",
                ):
                    self.assertIn(key, metrics)
                self.assertTrue(evaluation["prediction"]["raw_predictions_finite"])
                self.assertTrue(math.isfinite(metrics["rmse"]))
                self.assertTrue(math.isfinite(metrics["mae"]))
            clipping = result["models"]["length"]["prediction"]["nonnegative_clipping"]
            self.assertEqual(clipping["count"], len(development_rows))
            self.assertEqual(clipping["pair_ids"], [row["pair_id"] for row in development_rows])

            diagnostic = result["projected_sensitivity_diagnostic"]
            self.assertAlmostEqual(diagnostic["spearman_correlation"], 1.0)
            self.assertAlmostEqual(diagnostic["top_decile_overlap_rate"], 1.0)
            self.assertAlmostEqual(diagnostic["top_decile_total_error_capture_rate"], 9.0 / 45.0)
            relative = diagnostic["relative_norm_error"]
            self.assertEqual(relative["epsilon"], 1e-12)
            self.assertEqual(relative["exact_zero_count"], 1)
            self.assertAlmostEqual(relative["quantiles"]["p0"], 0.0)
            self.assertAlmostEqual(relative["quantiles"]["p50"], 0.1)
            self.assertAlmostEqual(relative["quantiles"]["p100"], 0.1)

    def test_development_changes_do_not_change_frozen_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            calibration, development, _, development_rows = _fixture(root)
            first = _run(root, calibration, development, "first")
            changed_rows = []
            for index, row in enumerate(development_rows):
                changed = dict(row)
                changed["response_tokens"] = 1000 + index
                changed["dpo_logit"] = 100.0 + index
                changed_rows.append(changed)
            changed_development = _write_split(root, "changed_development", changed_rows)
            second = _run(root, calibration, changed_development, "second")
            for mode in FEATURE_MODES:
                self.assertEqual(
                    first["models"][mode]["model_sha256"],
                    second["models"][mode]["model_sha256"],
                )

    def test_cli_writes_frozen_models_and_development_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            calibration, development, _, _ = _fixture(root)
            code_root = Path(__file__).resolve().parents[1]
            environment = os.environ.copy()
            environment["PYTHONPATH"] = str(code_root) + os.pathsep + environment.get("PYTHONPATH", "")
            completed = subprocess.run(
                [
                    sys.executable, str(code_root / "scripts" / "fit_sensitivity_surrogates.py"),
                    "--calibration-records", str(calibration[0]),
                    "--calibration-summary", str(calibration[1]),
                    "--development-records", str(development[0]),
                    "--development-summary", str(development[1]),
                    "--output-dir", str(root / "cli-out"),
                ],
                cwd=code_root,
                env=environment,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            printed = json.loads(completed.stdout)
            self.assertEqual(printed["status"], "completed_development_evaluation")
            self.assertEqual(printed["split"], "development")
            self.assertEqual(tuple(printed["feature_modes"]), FEATURE_MODES)
            evaluation = read_json(root / "cli-out" / "development_evaluation.json")
            self.assertEqual(evaluation["development"]["pair_count"], 10)
            self.assertEqual(set(evaluation["models"]), set(FEATURE_MODES))

    def test_pair_overlap_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            calibration, development, calibration_rows, development_rows = _fixture(root)
            changed = [dict(row) for row in development_rows]
            changed[0]["pair_id"] = calibration_rows[0]["pair_id"]
            development = _write_split(root, "overlap", changed)
            with self.assertRaisesRegex(ValueError, "overlap"):
                _run(root, calibration, development)

    def test_records_hash_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            calibration, development, _, development_rows = _fixture(root)
            development = _write_split(
                root, "bad_hash", development_rows,
                summary_overrides={"records_sha256": "0" * 64},
            )
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                _run(root, calibration, development)

    def test_inconsistent_projection_dimension_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            calibration, development, _, development_rows = _fixture(root)
            changed = [dict(row) for row in development_rows]
            changed[1] = _row("dev-1", 0, 0.2, 1.0, projection_dim=3)
            development = _write_split(root, "bad_dimension", changed)
            with self.assertRaisesRegex(ValueError, "consistent projection dimensions"):
                _run(root, calibration, development)

    def test_cross_split_projection_seed_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            calibration, development, _, development_rows = _fixture(root)
            changed = [dict(row, projection_seed=18) for row in development_rows]
            development = _write_split(root, "bad_seed", changed)
            with self.assertRaisesRegex(ValueError, "dimensions and seeds must match"):
                _run(root, calibration, development)

    def test_invalid_exact_norm_fails_closed(self):
        for invalid in (-1.0, "NaN", "not-a-number"):
            with self.subTest(invalid=invalid), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                calibration, development, _, development_rows = _fixture(root)
                changed = [dict(row) for row in development_rows]
                changed[0]["exact_norm"] = invalid
                development = _write_split(root, "bad_exact", changed)
                with self.assertRaisesRegex(ValueError, "exact_norm"):
                    _run(root, calibration, development)

    def test_duplicate_pair_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            calibration, development, calibration_rows, _ = _fixture(root)
            changed = [dict(row) for row in calibration_rows]
            changed[1]["pair_id"] = changed[0]["pair_id"]
            calibration = _write_split(root, "duplicate_calibration", changed)
            with self.assertRaisesRegex(ValueError, "duplicate pair_id"):
                _run(root, calibration, development)

    def test_projection_norm_accepts_float32_roundoff(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            calibration, development, _, development_rows = _fixture(root)
            changed = [dict(row) for row in development_rows]
            changed[0]["sensitivity"] = float(changed[0]["projection"][0]) * (1.0 + 1e-7)
            development = _write_split(root, "float32_roundoff", changed)
            result = _run(root, calibration, development)
            self.assertEqual(result["status"], "completed_development_evaluation")

    def test_projection_norm_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            calibration, development, _, development_rows = _fixture(root)
            changed = [dict(row) for row in development_rows]
            changed[0]["sensitivity"] = 1.0
            development = _write_split(root, "bad_norm", changed)
            with self.assertRaisesRegex(ValueError, "projection norm"):
                _run(root, calibration, development)


if __name__ == "__main__":
    unittest.main()
