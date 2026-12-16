import json
import tempfile
import unittest
from pathlib import Path

from budgeted_pref.allocation import run_allocation
from budgeted_pref.deployment_cost_model import fit_deployment_cost_model
from budgeted_pref.io_utils import read_json, read_jsonl, sha256_file, write_json, write_jsonl


def make_vote(pair, index, choice, judge="cheap", cost=1.0):
    order = "AB" if index % 2 == 0 else "BA"
    displayed = choice if order == "AB" else ("B" if choice == "A" else "A")
    return {
        "vote_id": f"{pair}:{judge}:{index}", "pair_id": pair, "judge_id": judge,
        "sample_index": index, "order": order, "displayed_choice": displayed,
        "canonical_choice": choice, "raw_response": json.dumps({"answer": displayed}),
        "input_tokens": 10, "output_tokens": 2, "cost": cost, "cost_unit": "gpu_hour",
    }


class AllocationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.pairs = self.root / "pairs.jsonl"
        self.votes = self.root / "votes.jsonl"
        self.sensitivity = self.root / "sensitivity.jsonl"
        self.logits = self.root / "logits.jsonl"
        self.gradient_summary = self.root / "gradient_summary.json"
        self.logit_summary = self.root / "logit_summary.json"
        rows = []
        for pair in ("p1", "p2"):
            rows.append({"pair_id": pair, "prompt": [{"role": "user", "content": pair}], "response_a": "a", "response_b": "b"})
        write_jsonl(self.pairs, rows)
        votes = []
        for pair in ("p1", "p2"):
            for index in range(8):
                choice = "A" if pair == "p1" or index % 2 == 0 else "B"
                votes.append(make_vote(pair, index, choice))
        write_jsonl(self.votes, votes)
        write_jsonl(self.sensitivity, [
            {"pair_id": "p1", "sensitivity": 0.1, "dpo_logit": 4.0},
            {"pair_id": "p2", "sensitivity": 10.0, "dpo_logit": 0.1},
        ])
        write_jsonl(self.logits, [
            {"pair_id": "p1", "dpo_logit": 4.0}, {"pair_id": "p2", "dpo_logit": 0.1},
        ])
        for path, mode, records, gradient in (
            (self.gradient_summary, "exact", self.sensitivity, 0.02),
            (self.logit_summary, "logit", self.logits, 0.0),
        ):
            write_json(path, {
                "status": "completed", "mode": mode, "cost_unit": "gpu_hour",
                "pairs_sha256": sha256_file(self.pairs), "records_sha256": sha256_file(records),
                "measured_model_load_gpu_hours": 0.03,
                "measured_logit_gpu_hours": 0.01, "measured_gradient_gpu_hours": gradient,
            })

    def tearDown(self):
        self.tmp.cleanup()

    def config(self, method):
        logit_method = method in {"sharp_adapted", "w_sharp_adapted"}
        cost_model = self.root / "cost_model.json"
        calibration = self.root / "calibration_votes.jsonl"
        write_jsonl(calibration, [
            make_vote(f"c{index}", 0, "A") for index in range(40)
        ])
        fit_deployment_cost_model(calibration, cost_model)
        return {
            "method": method, "budget": 8.0, "cost_unit": "gpu_hour",
            "cost_model_path": str(cost_model),
            "pairs_path": str(self.pairs), "votes_path": str(self.votes),
            "sensitivities_path": str(self.logits if logit_method else self.sensitivity),
            "sensitivity_summary_path": str(self.logit_summary if logit_method else self.gradient_summary),
            "output_dir": str(self.root / method),
            "default_judge": "cheap", "judges": {"cheap": {"information_weight": 1.0}},
            "initial_votes_per_pair": 2, "allow_uncalibrated_for_smoke_test": True,
            "controller_cost_per_second": 0.01,
        }

    def test_uniform_hard_and_soft_share_exact_allocation(self):
        outputs = {}
        for method in ("uniform_hard", "uniform_soft"):
            config = self.root / f"{method}.json"
            write_json(config, self.config(method))
            outputs[method] = run_allocation(config, self.root / method)
            self.assertAlmostEqual(outputs[method]["spent"], 8.0)
            labels = list(read_jsonl(self.root / method / "labels.jsonl"))
            self.assertTrue(all(row["vote_count"] == 4 for row in labels))
        hard_votes = [r["vote_id"] for r in read_jsonl(self.root / "uniform_hard/revealed_votes.jsonl")]
        soft_votes = [r["vote_id"] for r in read_jsonl(self.root / "uniform_soft/revealed_votes.jsonl")]
        self.assertEqual(hard_votes, soft_votes)

    def test_update_risk_targets_high_sensitivity_uncertain_pair(self):
        config = self.root / "risk.json"
        write_json(config, self.config("update_risk"))
        summary = run_allocation(config, self.root / "risk")
        self.assertLessEqual(summary["spent"], summary["budget"])
        labels = {r["pair_id"]: r for r in read_jsonl(self.root / "risk/labels.jsonl")}
        self.assertGreater(labels["p2"]["vote_count"], labels["p1"]["vote_count"])
        revealed = list(read_jsonl(self.root / "risk/revealed_votes.jsonl"))
        self.assertEqual(len({r["vote_id"] for r in revealed}), len(revealed))
        self.assertEqual(summary["cost_ledger"]["execution_mode"], "offline_replay")
        self.assertEqual(summary["cost_ledger"]["offline_replay"]["online_execution_cost"], None)
        self.assertGreater(summary["cost_ledger"]["components"]["controller"], 0.0)
        self.assertEqual(summary["update_risk_beta_proxy"]["concentration"], "n=a+b")
        self.assertEqual(summary["update_risk_beta_proxy"]["mean_reset"], "alpha=n*q; beta=n*(1-q)")
        self.assertIn("local proxy", summary["update_risk_beta_proxy"]["scope"])

    def test_sensitivity_only_targets_high_sensitivity(self):
        config = self.root / "sensitivity_only.json"
        write_json(config, self.config("sensitivity_only"))
        run_allocation(config, self.root / "sensitivity_only")
        labels = {r["pair_id"]: r for r in read_jsonl(self.root / "sensitivity_only/labels.jsonl")}
        self.assertGreater(labels["p2"]["vote_count"], labels["p1"]["vote_count"])

    def test_sharp_variants_target_smaller_absolute_logit(self):
        for method in ("sharp_adapted", "w_sharp_adapted"):
            with self.subTest(method=method):
                config = self.root / f"{method}.json"
                write_json(config, self.config(method))
                summary = run_allocation(config, self.root / method)
                labels = {r["pair_id"]: r for r in read_jsonl(self.root / method / "labels.jsonl")}
                self.assertGreater(labels["p2"]["vote_count"], labels["p1"]["vote_count"])
                self.assertEqual(labels["p2"]["dpo_logit"], 0.1)
                self.assertEqual(summary["cost_ledger"]["sensitivity_mode"], "logit")
                self.assertGreater(summary["cost_ledger"]["components"]["logit_sensitivity"], 0.0)
                self.assertEqual(summary["cost_ledger"]["components"]["gradient_sensitivity"], 0.0)

    def test_empty_history_uses_prior_and_nonempty_history_uses_calibrator(self):
        from unittest.mock import patch

        class SpyCalibrators:
            def __init__(self):
                self.calls = []

            def predict(self, pair_id, votes):
                votes = list(votes)
                if not votes:
                    raise AssertionError("empty history must not reach the calibrator")
                self.calls.append((pair_id, [vote["vote_id"] for vote in votes]))
                return {"p1": 0.2, "p2": 0.4}[pair_id]

        calibrators = SpyCalibrators()
        config_value = self.config("uncertainty")
        config_value["budget"] = 6.0
        config = self.root / "history_prior.json"
        write_json(config, config_value)
        with patch("budgeted_pref.allocation._load_calibrator", return_value=calibrators):
            run_allocation(config, self.root / "history_prior")

        trace = list(read_jsonl(self.root / "history_prior/allocation_trace.jsonl"))
        self.assertEqual(
            [row["pair_id"] for row in trace],
            ["p1", "p2", "p1", "p2", "p2", "p2"],
        )
        self.assertEqual([row["q"] for row in trace], [0.5, 0.5, 0.2, 0.4, 0.4, 0.4])
        self.assertEqual(
            [row["q_basis"] for row in trace],
            ["symmetric_no_vote_prior"] * 2 + ["history_calibrator"] * 4,
        )
        self.assertEqual([call[0] for call in calibrators.calls[:2]], ["p1", "p2"])
        self.assertTrue(all(len(vote_ids) == 1 for _, vote_ids in calibrators.calls[:2]))
        self.assertTrue(all(vote_ids for _, vote_ids in calibrators.calls))
        for row in trace:
            self.assertEqual(row["q"], row["q_before"])
            if row["phase"] == "allocation":
                self.assertAlmostEqual(
                    row["score"], row["q"] * (1.0 - row["q"]) / row["estimated_action_cost"],
                )

    def test_zero_initialization_fails_before_candidate_scoring(self):
        from unittest.mock import patch

        for method in ("uncertainty", "fixed_cascade", "update_risk"):
            with self.subTest(method=method):
                config = self.root / f"zero_{method}.json"
                config_value = self.config(method)
                config_value["initial_votes_per_pair"] = 0
                write_json(config, config_value)
                with patch("budgeted_pref.allocation._load_calibrator") as load_calibrator:
                    with self.assertRaisesRegex(ValueError, "initial_votes_per_pair must be positive"):
                        run_allocation(config, self.root / f"zero_{method}")
                    load_calibrator.return_value.predict.assert_not_called()
                self.assertFalse(
                    (self.root / f"zero_{method}/allocation_trace.jsonl").exists(),
                )

    def test_uncalibrated_allocation_fails_unless_explicit_smoke_test(self):
        config_value = self.config("uncertainty")
        del config_value["allow_uncalibrated_for_smoke_test"]
        config = self.root / "bad.json"
        write_json(config, config_value)
        with self.assertRaisesRegex(ValueError, "calibrator_path"):
            run_allocation(config, self.root / "bad")

    def test_required_controller_and_sensitivity_measurements_fail_closed(self):
        config_value = self.config("uncertainty")
        del config_value["controller_cost_per_second"]
        write_json(self.root / "missing_controller.json", config_value)
        with self.assertRaisesRegex(ValueError, "not free"):
            run_allocation(self.root / "missing_controller.json", self.root / "missing_controller")
        config_value = self.config("update_risk")
        del config_value["sensitivity_summary_path"]
        write_json(self.root / "missing_sensitivity.json", config_value)
        with self.assertRaisesRegex(ValueError, "sensitivity_summary_path"):
            run_allocation(self.root / "missing_sensitivity.json", self.root / "missing_sensitivity")

    def test_budget_cannot_be_exceeded_with_fractional_cost(self):
        config_value = self.config("uncertainty")
        config_value["budget"] = 4.5
        config = self.root / "fractional.json"
        write_json(config, config_value)
        summary = run_allocation(config, self.root / "fractional")
        self.assertEqual(summary["spent"], 4.0)
        self.assertEqual(summary["remaining_budget"], 0.5)

    def test_selection_cost_is_charged_to_the_same_budget(self):
        config_value = self.config("uncertainty")
        config_value["budget"] = 4.5
        config_value["initial_votes_per_pair"] = 1
        config_value["selection_cost_per_action"] = 0.5
        config = self.root / "selection.json"
        write_json(config, config_value)
        summary = run_allocation(config, self.root / "selection")
        self.assertEqual(summary["spent"], 4.5)
        self.assertEqual(summary["revealed_vote_count"], 3)
        self.assertEqual(summary["cost_ledger"]["components"]["selection"], 1.5)
        self.assertEqual(summary["cost_ledger"]["components"]["revealed_judging_votes"], 3.0)
        trace = list(read_jsonl(self.root / "selection/allocation_trace.jsonl"))
        self.assertTrue(all(row["selection_cost"] == 0.5 for row in trace))

    def test_uniform_hard_ties_are_reproducible_and_direction_balanced(self):
        tied_votes = self.root / "tied_votes.jsonl"
        write_jsonl(tied_votes, [
            make_vote(pair, index, "A" if index % 2 == 0 else "B")
            for pair in ("p1", "p2") for index in range(8)
        ])
        config_value = self.config("uniform_hard")
        config_value["votes_path"] = str(tied_votes)
        config = self.root / "ties.json"
        write_json(config, config_value)
        first = run_allocation(config, self.root / "ties_first")
        second = run_allocation(config, self.root / "ties_second")
        labels = list(read_jsonl(self.root / "ties_first/labels.jsonl"))
        repeated = list(read_jsonl(self.root / "ties_second/labels.jsonl"))
        self.assertEqual(labels, repeated)
        self.assertTrue(all(row["training_label"] in (0, 1) for row in labels))
        self.assertEqual({row["training_label"] for row in labels}, {0, 1})
        audit = list(read_jsonl(self.root / "ties_first/tie_audit.jsonl"))
        self.assertEqual(len(audit), 2)
        self.assertEqual(first["tie_audit"]["assigned_A"], first["tie_audit"]["assigned_B"])

    def test_initialization_budget_is_preflighted_for_every_pair(self):
        config_value = self.config("uniform_soft")
        config_value["budget"] = 3.9
        config = self.root / "insufficient.json"
        write_json(config, config_value)
        with self.assertRaisesRegex(ValueError, "no pair was partially initialized"):
            run_allocation(config, self.root / "insufficient")
        self.assertFalse((self.root / "insufficient/labels.jsonl").exists())

    def test_nonpositive_score_stop_policy_is_not_update_risk_only(self):
        zero = self.root / "zero_sensitivity.jsonl"
        write_jsonl(zero, [{"pair_id": pair, "sensitivity": 0.0} for pair in ("p1", "p2")])
        config_value = self.config("update_risk")
        config_value["sensitivities_path"] = str(zero)
        zero_summary = read_json(self.gradient_summary)
        zero_summary["records_sha256"] = sha256_file(zero)
        zero_summary_path = self.root / "zero_sensitivity_summary.json"
        write_json(zero_summary_path, zero_summary)
        config_value["sensitivity_summary_path"] = str(zero_summary_path)
        config = self.root / "continue.json"
        write_json(config, config_value)
        continued = run_allocation(config, self.root / "continue")
        self.assertEqual(continued["spent"], 8.0)
        config_value["nonpositive_score_action"] = "stop"
        write_json(config, config_value)
        stopped = run_allocation(config, self.root / "stop")
        self.assertEqual(stopped["spent"], 4.0)

    def test_incomplete_unbalanced_or_invalid_panels_are_rejected(self):
        rows = [row for row in read_jsonl(self.votes) if row["vote_id"] != "p1:cheap:1"]
        write_jsonl(self.root / "unbalanced.jsonl", rows)
        config_value = self.config("uniform_soft")
        config_value["votes_path"] = str(self.root / "unbalanced.jsonl")
        write_json(self.root / "unbalanced.json", config_value)
        with self.assertRaisesRegex(ValueError, "complete, valid"):
            run_allocation(self.root / "unbalanced.json", self.root / "unbalanced")
        rows = list(read_jsonl(self.votes))
        rows[0]["raw_response"] = "no parseable verdict"
        write_jsonl(self.root / "invalid.jsonl", rows)
        config_value["votes_path"] = str(self.root / "invalid.jsonl")
        write_json(self.root / "invalid.json", config_value)
        with self.assertRaisesRegex(ValueError, "Invalid vote"):
            run_allocation(self.root / "invalid.json", self.root / "invalid")

    def test_collection_manifest_allows_accounted_invalid_attempts_only_when_ready(self):
        config_value = self.config("update_risk")
        manifest_path = self.root / "collection_manifest.json"
        config_value["collection_manifest_path"] = str(manifest_path)
        write_json(self.root / "manifest.json", config_value)
        manifest = {
            "status": "completed", "valid_panel_ready": False,
            "planned_distinct_vote_count": 16, "raw_attempt_count": 18,
            "valid_vote_count": 16, "invalid_attempt_count": 2,
            "measured_valid_generation_gpu_hours": 2.0,
            "measured_invalid_generation_gpu_hours": 0.5,
            "measured_generation_gpu_hours": 2.5,
            "measured_model_load_gpu_hours": 1.0, "measured_total_gpu_hours": 3.5,
            "outputs": {"valid_votes": {"sha256": sha256_file(self.votes)}},
        }
        write_json(manifest_path, manifest)
        with self.assertRaisesRegex(ValueError, "complete valid panel"):
            run_allocation(self.root / "manifest.json", self.root / "not_ready")
        manifest["valid_panel_ready"] = True
        write_json(manifest_path, manifest)
        summary = run_allocation(self.root / "manifest.json", self.root / "ready")
        replay = summary["cost_ledger"]["offline_replay"]
        self.assertEqual(replay["full_vote_bank_collection_cost"], 3.5)
        self.assertEqual(replay["full_vote_bank_invalid_generation_cost"], 0.5)
        manifest["outputs"]["valid_votes"]["sha256"] = "unused"
        write_json(manifest_path, manifest)
        with self.assertRaisesRegex(ValueError, "hash does not match"):
            run_allocation(self.root / "manifest.json", self.root / "bad_hash")


if __name__ == "__main__":
    unittest.main()
