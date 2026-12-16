import json
import tempfile
import unittest
from pathlib import Path

from budgeted_pref.calibration import CalibratorSet, IdentityCalibrator, IsotonicCalibrator, LogisticCalibrator, calibration_metrics, calibrator_from_dict, evaluate_calibrator_file, fit_calibrator_file
from budgeted_pref.io_utils import read_json, sha256_file, write_json, write_jsonl


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.raw = [0.1, 0.2, 0.3, 0.4, 0.45, 0.55, 0.6, 0.7, 0.8, 0.9] * 2
        self.labels = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1] * 2

    def test_logistic_fit_and_roundtrip(self):
        model = LogisticCalibrator.fit(self.raw, self.labels)
        self.assertLess(model.predict(0.2), model.predict(0.8))
        self.assertLess(model.predict(0.2), 0.5)
        self.assertGreater(model.predict(0.8), 0.5)
        restored = calibrator_from_dict(model.to_dict())
        self.assertAlmostEqual(model.predict(0.4), restored.predict(0.4))

    def test_isotonic_monotonic_and_roundtrip(self):
        model = IsotonicCalibrator.fit(self.raw, self.labels)
        predictions = [model.predict(x) for x in [0.1, 0.3, 0.5, 0.7, 0.9]]
        self.assertEqual(predictions, sorted(predictions))
        restored = calibrator_from_dict(model.to_dict())
        self.assertAlmostEqual(model.predict(0.4), restored.predict(0.4))

    def test_requires_both_classes(self):
        with self.assertRaises(ValueError):
            LogisticCalibrator.fit([0.2, 0.8], [0, 0])

    def test_metrics_are_finite(self):
        metrics = calibration_metrics([0.1, 0.9], [0, 1], bins=2)
        self.assertAlmostEqual(metrics["brier"], 0.01)
        self.assertAlmostEqual(metrics["ece"], 0.1)

    def test_set_requires_human_reference_and_averages_judges(self):
        with self.assertRaises(ValueError):
            CalibratorSet({}, "old_synthetic_chosen")
        models = CalibratorSet({"j": IdentityCalibrator()})
        q = models.predict("p", [{"pair_id": "p", "judge_id": "j", "canonical_choice": "A"}, {"pair_id": "p", "judge_id": "j", "canonical_choice": "B"}])
        self.assertAlmostEqual(q, 0.5)

    @staticmethod
    def _write_panel(votes_path, labels_path, labels):
        votes = []
        for pair_id, label in labels.items():
            for judge in ("cheap", "strong"):
                for sample_index, order in enumerate(("AB", "BA")):
                    canonical = "A" if label else "B"
                    displayed = canonical if order == "AB" else ("B" if canonical == "A" else "A")
                    votes.append({
                        "vote_id": f"{pair_id}:{judge}:{sample_index}",
                        "pair_id": pair_id,
                        "judge_id": judge,
                        "sample_index": sample_index,
                        "order": order,
                        "displayed_choice": displayed,
                        "canonical_choice": canonical,
                        "raw_response": json.dumps({"answer": displayed}),
                        "cost": 0.1,
                        "cost_unit": "gpu_hour",
                    })
        write_jsonl(votes_path, votes)
        write_jsonl(labels_path, [{"pair_id": pair_id, "human_label": label} for pair_id, label in labels.items()])

    def test_file_evaluation_is_disjoint_and_auditable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train_votes, train_labels = root / "train_votes.jsonl", root / "train_labels.jsonl"
            eval_votes, eval_labels = root / "eval_votes.jsonl", root / "eval_labels.jsonl"
            calibrator_path, evaluation_path = root / "calibrators.json", root / "evaluation.json"
            self._write_panel(train_votes, train_labels, {"t0": 0, "t1": 0, "t2": 1, "t3": 1})
            self._write_panel(eval_votes, eval_labels, {"e0": 0, "e1": 1})
            fitted = fit_calibrator_file(train_votes, train_labels, calibrator_path, min_pairs=2)
            self.assertEqual(fitted["training_pair_ids"], ["t0", "t1", "t2", "t3"])
            self.assertEqual(fitted["fit_split"], "calibration")
            self.assertIn("cheap", fitted["training_metrics"])
            self.assertIn("not_G1_evidence", fitted["training_metrics_scope"])

            evaluated = evaluate_calibrator_file(calibrator_path, eval_votes, eval_labels, evaluation_path)
            self.assertEqual(evaluated["training_pair_count"], 4)
            self.assertEqual(evaluated["evaluation_pair_count"], 2)
            self.assertEqual(evaluated["pair_overlap_count"], 0)
            self.assertTrue(evaluated["pair_ids_disjoint"])
            self.assertEqual(evaluated["calibrator_sha256"], sha256_file(calibrator_path))
            self.assertEqual(evaluated["fit_votes_sha256"], sha256_file(train_votes))
            self.assertEqual(evaluated["fit_labels_sha256"], sha256_file(train_labels))
            self.assertEqual(evaluated["evaluation_votes_sha256"], sha256_file(eval_votes))
            self.assertEqual(evaluated["evaluation_labels_sha256"], sha256_file(eval_labels))
            self.assertEqual(set(evaluated["evaluation_metrics"]), {"cheap", "strong"})
            for report in evaluated["evaluation_metrics"].values():
                self.assertEqual(report["count"], 2)
                self.assertTrue({"brier", "log_loss", "ece", "reliability"} <= set(report))
            self.assertEqual(read_json(evaluation_path), evaluated)

            overlap_labels = root / "overlap_labels.jsonl"
            write_jsonl(overlap_labels, [{"pair_id": "t0", "human_label": 0}, {"pair_id": "e1", "human_label": 1}])
            with self.assertRaisesRegex(ValueError, "disjoint.*overlap"):
                evaluate_calibrator_file(calibrator_path, eval_votes, overlap_labels, root / "overlap.json")

            legacy = read_json(calibrator_path)
            del legacy["training_pair_ids"]
            write_json(calibrator_path, legacy)
            with self.assertRaisesRegex(ValueError, "training_pair_ids"):
                evaluate_calibrator_file(calibrator_path, eval_votes, eval_labels, root / "legacy.json")


if __name__ == "__main__":
    unittest.main()
