import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

from budgeted_pref.allocation import run_allocation
from budgeted_pref.allocation_action_audit import audit_offline_actions
from budgeted_pref.deployment_cost_model import fit_deployment_cost_model
from budgeted_pref.io_utils import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from budgeted_pref.risk import risk_reduction_per_cost


def make_vote(pair, index, choice):
    order = "AB" if index % 2 == 0 else "BA"
    displayed = choice if order == "AB" else ("B" if choice == "A" else "A")
    return {
        "vote_id": f"{pair}:cheap:{index}", "pair_id": pair, "judge_id": "cheap",
        "sample_index": index, "order": order, "displayed_choice": displayed,
        "canonical_choice": choice, "raw_response": json.dumps({"answer": displayed}),
        "input_tokens": 10, "output_tokens": 2, "cost": 1.0, "cost_unit": "gpu_hour",
    }


class OfflineActionAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.pairs = self.root / "pairs.jsonl"
        self.votes = self.root / "votes.jsonl"
        self.sensitivities = self.root / "sensitivities.jsonl"
        self.sensitivity_summary = self.root / "sensitivity_summary.json"
        write_jsonl(self.pairs, [
            {
                "pair_id": pair, "prompt": [{"role": "user", "content": pair}],
                "response_a": "a", "response_b": "b",
            }
            for pair in ("p1", "p2")
        ])
        write_jsonl(self.votes, [
            make_vote(pair, index, "A" if pair == "p1" or index % 2 == 0 else "B")
            for pair in ("p1", "p2") for index in range(8)
        ])
        self.write_exact_sensitivities()

    def tearDown(self):
        self.tmp.cleanup()

    def write_exact_sensitivities(self):
        write_jsonl(self.sensitivities, [
            {"pair_id": "p1", "mode": "exact", "sensitivity": 0.5, "exact_norm": 0.5},
            {"pair_id": "p2", "mode": "exact", "sensitivity": 2.0, "exact_norm": 2.0},
        ])
        self.write_sensitivity_summary("exact")

    def write_sensitivity_summary(self, mode):
        summary = {
            "status": "completed", "mode": mode, "cost_unit": "gpu_hour",
            "pairs_sha256": sha256_file(self.pairs),
            "records_sha256": sha256_file(self.sensitivities),
            "measured_model_load_gpu_hours": 0.03,
            "measured_logit_gpu_hours": 0.01,
            "measured_gradient_gpu_hours": 0.02,
        }
        if mode == "projected":
            summary.update({"projection_dim": 2, "projection_seed": 17})
        write_json(self.sensitivity_summary, summary)

    def config(self, method):
        cost_model = self.root / "cost_model.json"
        calibration = self.root / "calibration_votes.jsonl"
        write_jsonl(calibration, [
            make_vote(f"c{index}", 0, "A") for index in range(40)
        ])
        fit_deployment_cost_model(calibration, cost_model)
        value = {
            "method": method, "budget": 9.0, "cost_unit": "gpu_hour",
            "cost_model_path": str(cost_model),
            "pairs_path": str(self.pairs), "votes_path": str(self.votes),
            "sensitivities_path": str(self.sensitivities),
            "sensitivity_summary_path": str(self.sensitivity_summary),
            "default_judge": "cheap", "judges": {"cheap": {"information_weight": 0.75}},
            "initial_votes_per_pair": 2, "selection_cost_per_action": 0.25,
            "beta_prior": 1.0, "allow_uncalibrated_for_smoke_test": True,
            "controller_cost_per_second": 0.01,
        }
        if method == "sensitivity_only":
            value.update({"projection_dim": 2, "projection_seed": 17})
        return value

    def run_and_audit(self, method, name):
        config = self.root / f"{name}.json"
        write_json(config, self.config(method))
        summary_path = self.root / name / "allocation_summary.json"
        trace_path = self.root / name / "allocation_trace.jsonl"
        run_allocation(config, self.root / name)
        return config, summary_path, trace_path, audit_offline_actions(config, summary_path, trace_path)

    def test_update_risk_every_action_recomputes_reduction_and_cost(self):
        config, summary_path, trace_path, report = self.run_and_audit("update_risk", "risk")
        trace = list(read_jsonl(trace_path))
        self.assertGreater(len(trace), 4)
        for row in trace:
            expected, per_cost = risk_reduction_per_cost(
                row["q"], row["sensitivity_value"], row["cost_estimate"],
                row["beta_a"], row["beta_b"], row["judge_information_weight"],
                row["selection_cost"],
            )
            self.assertAlmostEqual(row["expected_absolute_reduction"], expected)
            self.assertAlmostEqual(row["reduction_per_cost"], per_cost)
            self.assertEqual(row["q"], row["q_before"])
            self.assertEqual(row["sensitivity_basis"], "exact")
            if row["phase"] == "initial":
                self.assertIsNone(row["score"])
            else:
                self.assertAlmostEqual(row["score"], per_cost)
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["diagnostic_type"], "offline_action_level_diagnostic")
        self.assertEqual(report["execution_mode"], "offline_replay")
        self.assertFalse(report["online_execution"])
        self.assertFalse(report["model_quality_evidence"])
        self.assertEqual(report["action_count"], len(trace))
        self.assertEqual(report["input_hashes"]["trace"], sha256_file(trace_path))
        self.assertEqual(read_json(summary_path)["method"], "update_risk")
        self.assertTrue(config.is_file())

    def test_projected_sensitivity_only_uses_projection_norm_and_passes_audit(self):
        write_jsonl(self.sensitivities, [
            {
                "pair_id": "p1", "mode": "projected", "sensitivity": 0.5,
                "exact_norm": 99.0, "projection": [0.3, 0.4],
                "projection_dim": 2, "projection_seed": 17,
            },
            {
                "pair_id": "p2", "mode": "projected", "sensitivity": 2.0,
                "exact_norm": 88.0, "projection": [2.0, 0.0],
                "projection_dim": 2, "projection_seed": 17,
            },
        ])
        self.write_sensitivity_summary("projected")
        _, _, trace_path, report = self.run_and_audit("sensitivity_only", "projected")
        trace = list(read_jsonl(trace_path))
        self.assertTrue(all(row["sensitivity_basis"] == "projected" for row in trace))
        self.assertTrue(all(row["expected_absolute_reduction"] is None for row in trace))
        self.assertTrue(all(row["reduction_per_cost"] is None for row in trace))
        for row in trace:
            if row["phase"] == "allocation":
                self.assertAlmostEqual(
                    row["score"], row["sensitivity_value"] ** 2 / row["estimated_action_cost"],
                )
        self.assertEqual(report["status"], "passed")

    def test_initialization_prior_audit_and_optional_basis_remain_compatible(self):
        from unittest.mock import patch

        class SpyCalibrators:
            def __init__(self):
                self.calls = []

            def predict(self, pair_id, votes):
                votes = list(votes)
                if not votes:
                    raise AssertionError("empty history must not reach the audit calibrator")
                self.calls.append((pair_id, len(votes)))
                return 0.5

        calibrators = SpyCalibrators()
        config_value = self.config("uncertainty")
        config_value.update({"initial_votes_per_pair": 2, "budget": 5.0})
        config = self.root / "initialization_prior.json"
        write_json(config, config_value)
        output = self.root / "initialization_prior"
        summary_path = output / "allocation_summary.json"
        trace_path = output / "allocation_trace.jsonl"
        with (
            patch("budgeted_pref.allocation._load_calibrator", return_value=calibrators),
            patch("budgeted_pref.allocation_action_audit._load_calibrator", return_value=calibrators),
        ):
            run_allocation(config, output)
            report = audit_offline_actions(config, summary_path, trace_path)

        self.assertEqual(report["status"], "passed")
        trace = list(read_jsonl(trace_path))
        self.assertEqual([row["q"] for row in trace], [0.5] * 4)
        self.assertEqual(
            [row["q_basis"] for row in trace],
            ["symmetric_no_vote_prior"] * 2 + ["history_calibrator"] * 2,
        )
        self.assertTrue(calibrators.calls)
        self.assertTrue(all(vote_count > 0 for _, vote_count in calibrators.calls))

        tampered = copy.deepcopy(trace)
        tampered[2]["q_basis"] = "symmetric_no_vote_prior"
        tampered_path = self.root / "tampered_q_basis.jsonl"
        write_jsonl(tampered_path, tampered)
        with self.assertRaisesRegex(ValueError, "field q_basis"):
            audit_offline_actions(config, summary_path, tampered_path)

        # Traces written before q_basis was introduced remain auditable.
        legacy = copy.deepcopy(trace)
        for row in legacy:
            row.pop("q_basis")
        legacy_path = self.root / "legacy_without_q_basis.jsonl"
        write_jsonl(legacy_path, legacy)
        with patch("budgeted_pref.allocation_action_audit._load_calibrator", return_value=calibrators):
            self.assertEqual(
                audit_offline_actions(config, summary_path, legacy_path)["status"], "passed",
            )

    def test_tampered_action_fields_fail_closed(self):
        config, summary_path, trace_path, _ = self.run_and_audit("update_risk", "tamper")
        original = list(read_jsonl(trace_path))
        target = next(index for index, row in enumerate(original) if row["phase"] == "allocation")
        modifications = {
            "q": lambda row: row.update(q=row["q"] + 0.01),
            "beta_a": lambda row: row.update(beta_a=row["beta_a"] + 1.0),
            "score": lambda row: row.update(score=row["score"] + 0.1),
            "vote_cost": lambda row: row.update(vote_cost=row["vote_cost"] + 0.1),
            "cost_estimate": lambda row: row.update(cost_estimate=row["cost_estimate"] + 0.1),
            "cost_bound": lambda row: row.update(cost_bound=row["cost_bound"] + 0.1),
            "estimated_action_cost": lambda row: row.update(
                estimated_action_cost=row["estimated_action_cost"] + 0.1,
            ),
            "action_cost_bound": lambda row: row.update(action_cost_bound=row["action_cost_bound"] + 0.1),
            "cost_model_sha256": lambda row: row.update(cost_model_sha256="0" * 64),
            "realized_vote_cost": lambda row: row.update(realized_vote_cost=row["realized_vote_cost"] + 0.1),
            "realized_action_cost": lambda row: row.update(realized_action_cost=row["realized_action_cost"] + 0.1),
            "sensitivity_value": lambda row: row.update(sensitivity_value=row["sensitivity_value"] + 0.1),
            "expected_absolute_reduction": lambda row: row.update(
                expected_absolute_reduction=row["expected_absolute_reduction"] + 0.1,
            ),
            "vote_id": lambda row: row.update(vote_id="not-a-real-vote"),
        }
        for field, modify in modifications.items():
            with self.subTest(field=field):
                tampered = copy.deepcopy(original)
                modify(tampered[target])
                path = self.root / f"tampered_{field}.jsonl"
                write_jsonl(path, tampered)
                with self.assertRaisesRegex(ValueError, "Offline action audit failed"):
                    audit_offline_actions(config, summary_path, path)

    def test_summary_cost_provenance_and_action_counts_fail_closed(self):
        config, summary_path, trace_path, _ = self.run_and_audit("update_risk", "summary_tamper")
        original = read_json(summary_path)
        modifications = {
            "cost_model_sha256": "0" * 64,
            "screening_role": "offline_diagnostic_only",
            "judge_information_weights": {"cheap": 99.0},
            "allocation_actions_by_judge": {"cheap": 99},
        }
        for field, value in modifications.items():
            with self.subTest(field=field):
                bad = copy.deepcopy(original)
                bad[field] = value
                write_json(summary_path, bad)
                with self.assertRaisesRegex(ValueError, "Offline action audit failed"):
                    audit_offline_actions(config, summary_path, trace_path)
        write_json(summary_path, original)
        self.assertEqual(audit_offline_actions(config, summary_path, trace_path)["status"], "passed")

    def test_sensitivity_records_hash_and_projection_parameters_fail_closed(self):
        write_jsonl(self.sensitivities, [
            {
                "pair_id": pair, "mode": "projected", "sensitivity": 1.0,
                "projection": [1.0, 0.0], "projection_dim": 2, "projection_seed": 17,
            }
            for pair in ("p1", "p2")
        ])
        self.write_sensitivity_summary("projected")
        config, summary_path, trace_path, _ = self.run_and_audit("sensitivity_only", "projection_checks")
        original = read_json(self.sensitivity_summary)
        for field, value, pattern in (
            ("records_sha256", "0" * 64, "records hash"),
            ("projection_seed", 18, "projection_dim and projection_seed"),
            ("projection_dim", 3, "projection_dim and projection_seed"),
        ):
            with self.subTest(field=field):
                bad = copy.deepcopy(original)
                bad[field] = value
                write_json(self.sensitivity_summary, bad)
                with self.assertRaisesRegex(ValueError, pattern):
                    audit_offline_actions(config, summary_path, trace_path)
        write_json(self.sensitivity_summary, original)
        self.assertEqual(audit_offline_actions(config, summary_path, trace_path)["status"], "passed")

    def test_projected_sensitivity_must_equal_actual_vector_norm(self):
        write_jsonl(self.sensitivities, [
            {
                "pair_id": pair, "mode": "projected", "sensitivity": 1.0 + 5e-7,
                "projection": [1.0, 0.0], "projection_dim": 2, "projection_seed": 17,
            }
            for pair in ("p1", "p2")
        ])
        self.write_sensitivity_summary("projected")
        config, summary_path, trace_path, _ = self.run_and_audit("sensitivity_only", "norm_check")
        rows = list(read_jsonl(self.sensitivities))
        rows[0]["sensitivity"] = 2.0
        write_jsonl(self.sensitivities, rows)
        summary = read_json(self.sensitivity_summary)
        summary["records_sha256"] = sha256_file(self.sensitivities)
        write_json(self.sensitivity_summary, summary)
        with self.assertRaisesRegex(ValueError, "projection L2 norm"):
            audit_offline_actions(config, summary_path, trace_path)


if __name__ == "__main__":
    unittest.main()
