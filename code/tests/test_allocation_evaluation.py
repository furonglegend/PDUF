import io
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from budgeted_pref.allocation_evaluation import (
    IMPROVEMENT2_SELECTION_RULE, IMPROVEMENT_SELECTION_RULE,
    evaluate_development_allocations, generated_allocation_run_id,
)
from budgeted_pref.io_utils import read_json, read_jsonl, sha256_file, write_json, write_jsonl


class AllocationEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.human_labels = (
            self.root / "artifacts/prepared/g1/helpsteer3_development512/historical_human_labels.jsonl"
        )
        self.configs_path = self.root / "artifacts/g1/allocations/development512/generated_configs.json"
        self.report_path = self.root / "artifacts/g1/allocations/development512/offline_allocation_validation.json"
        self._build_fixture()

    def tearDown(self):
        self.tmp.cleanup()

    def _build_fixture(self):
        write_jsonl(self.human_labels, [
            {"pair_id": f"p{index}", "human_label": index % 2} for index in range(4)
        ])
        self.manifest_runs = []
        self.report_runs = []
        for budget in ("0.5B0", "1B0"):
            for method in ("uniform_soft", "uncertainty", "update_risk"):
                self._add_run(budget, method)
        self._add_run("0.5B0", "uncertainty", oracle=True)
        self._write_report()

    def _add_run(
        self, budget, method, oracle=False, cost_model_sha256=None,
        cost_model_scope=None, budget_fingerprint=None, diagnostic=False,
        probabilities=None, experiment_id=None,
    ):
        cost_mode = "oracle_next_vote" if oracle else "non_oracle_calibrated"
        weight_mode = "equal"
        variant_id = f"{cost_mode}__{weight_mode}"
        lineage = {
            "budget_id": budget, "variant_id": variant_id, "method": method,
            "cost_model_sha256": cost_model_sha256,
            "cost_model_scope": cost_model_scope, "budget_fingerprint": budget_fingerprint,
        }
        if experiment_id is not None:
            lineage["experiment_id"] = experiment_id
        run_id = generated_allocation_run_id(lineage)
        lineage_root = self.root / (experiment_id or "legacy")
        output_dir = lineage_root / "runs" / budget / variant_id / method
        config_path = lineage_root / "configs" / budget / variant_id / f"{method}.json"
        role = "offline_diagnostic_only" if oracle or diagnostic else "primary_development_screening"
        config = {
            "run_id": run_id, "method": method, "budget_id": budget,
            "budget": 0.5 if budget == "0.5B0" else 1.0,
            "cost_mode": cost_mode, "information_weight_mode": weight_mode,
            "screening_role": role,
        }
        if experiment_id is not None:
            config["experiment_id"] = experiment_id
        if experiment_id == "development512_improvement2":
            config["random_seed"] = 13
        if cost_model_sha256 is not None:
            config["cost_model_sha256"] = cost_model_sha256
        if cost_model_scope is not None:
            config["cost_model_scope"] = cost_model_scope
        if budget_fingerprint is not None:
            config["budget_fingerprint"] = budget_fingerprint
        write_json(config_path, config)
        if probabilities is None:
            probabilities = {
                "uniform_soft": [0.5, 0.5, 0.5, 0.5],
                "uncertainty": [0.2, 0.8, 0.3, 0.7],
                "update_risk": [0.1, 0.9, 0.2, 0.8],
            }[method]
        if oracle:
            probabilities = [0.9, 0.1, 0.9, 0.1]
        labels_path = output_dir / "labels.jsonl"
        write_jsonl(labels_path, [
            {"pair_id": f"p{index}", "method": method, "training_label": probability}
            for index, probability in enumerate(probabilities)
        ])
        summary_path = output_dir / "allocation_summary.json"
        write_json(summary_path, {
            "method": method, "status": "completed_offline_replay",
            "pair_count": 4, "budget": config["budget"], "spent": config["budget"] / 2,
            "cost_mode": cost_mode, "information_weight_mode": weight_mode,
            "revealed_vote_count": 8,
            "allocation_actions_by_judge": {"cheap": 4, "strong": 4},
            "cost_ledger": {"run_id": run_id},
            "config_path": str(config_path.resolve()), "votes_sha256": "vote-hash",
        })
        audit_path = output_dir / "action_audit.json"
        write_json(audit_path, {
            "status": "passed", "execution_mode": "offline_replay", "method": method,
            "input_hashes": {
                "config": sha256_file(config_path), "summary": sha256_file(summary_path),
            },
        })
        manifest_run = {
            "method": method, "budget_id": budget, "variant_id": variant_id,
            "cost_mode": cost_mode, "information_weight_mode": weight_mode,
            "screening_role": role, "status": "pending_allocation_not_run",
            "config_path": str(config_path), "output_dir": str(output_dir),
        }
        if experiment_id is not None:
            manifest_run["experiment_id"] = experiment_id
        report_run = {
            "run_id": run_id, "method": method, "budget_id": budget,
            "variant_id": variant_id, "cost_mode": cost_mode,
            "information_weight_mode": weight_mode, "screening_role": role,
            "execution_mode": "offline_replay", "status": "completed_offline_replay",
            "validation_status": "passed", "action_audit": "passed",
            "spent": config["budget"] / 2, "revealed_vote_count": 8,
            "config_path": str(config_path), "output_dir": str(output_dir),
            "labels_sha256": sha256_file(labels_path),
            "summary_sha256": sha256_file(summary_path),
            "action_audit_sha256": sha256_file(audit_path),
        }
        if cost_model_sha256 is not None:
            manifest_run["cost_model_sha256"] = cost_model_sha256
            report_run["cost_model_sha256"] = cost_model_sha256
        for field, value in (
            ("cost_model_scope", cost_model_scope),
            ("budget_fingerprint", budget_fingerprint),
        ):
            if value is not None:
                manifest_run[field] = value
                report_run[field] = value
        self.manifest_runs.append(manifest_run)
        self.report_runs.append(report_run)

    def _write_report(self, shortlist_status="validated", experiment_id=None):
        manifest = {"status": "prepared_offline_replay", "runs": self.manifest_runs}
        if experiment_id is not None:
            manifest.update({
                "experiment_id": experiment_id,
                "selection_rule": (
                    IMPROVEMENT2_SELECTION_RULE
                    if experiment_id == "development512_improvement2"
                    else IMPROVEMENT_SELECTION_RULE
                ),
            })
        write_json(self.configs_path, manifest)
        write_json(self.report_path, {
            "status": (
                "completed_offline_action_validated" if shortlist_status == "validated"
                else "completed_offline_action_not_validated"
            ),
            "execution_mode": "offline_replay", "online_execution": False,
            "shortlist_validation_status": shortlist_status, "runs": self.report_runs,
        })

    def _evaluate(self):
        return evaluate_development_allocations(
            self.report_path, self.configs_path, self.human_labels,
        )

    def test_primary_metrics_paired_intervals_baseline_and_oracle_separation(self):
        output = self.root / "evaluation.json"
        result = evaluate_development_allocations(
            self.report_path, self.configs_path, self.human_labels, output,
        )
        self.assertEqual(result["status"], "complete_shortlist_evaluation")
        self.assertEqual(result["shortlist_evaluation_status"], "complete")
        self.assertEqual(result["split"], "development")
        self.assertFalse(result["model_quality_evidence"])
        self.assertFalse(result["online_savings_evidence"])
        self.assertEqual(len(result["primary_groups"]), 2)
        self.assertEqual(len(result["oracle_diagnostic_groups"]), 1)
        self.assertTrue(all(
            group["cost_mode"] == "non_oracle_calibrated" for group in result["primary_groups"]
        ))
        group = result["primary_groups"][0]
        methods = {row["method"]: row for row in group["methods"]}
        self.assertAlmostEqual(methods["update_risk"]["mean_brier"], 0.025)
        self.assertAlmostEqual(methods["update_risk"]["std_brier"], 0.015)
        self.assertEqual(methods["update_risk"]["strong_action_count"], 4)
        self.assertEqual(methods["update_risk"]["revealed_vote_count"], 8)
        comparisons = {
            row["method"]: row for row in group["uniform_soft_comparisons"]
        }
        self.assertEqual(set(comparisons), set(methods))
        update = comparisons["update_risk"]
        self.assertEqual(update["difference_definition"], "method-reference")
        self.assertEqual(update["negative_difference_favors"], "method")
        self.assertEqual(update["resample_count"], 2000)
        self.assertEqual(update["seed"], 13)
        self.assertEqual(update["confidence_level"], 0.95)
        self.assertLess(update["ci_upper"], 0.0)
        best = group["update_risk_vs_best_non_update_risk_baseline"]
        self.assertEqual(best["reference"], "uncertainty")
        self.assertAlmostEqual(best["observed_mean_difference"], -0.04)
        self.assertLess(best["ci_upper"], 0.0)
        update_average = next(
            row for row in result["initial_budget_averages"]
            if row["method"] == "update_risk" and row["cost_mode"] == "non_oracle_calibrated"
        )
        self.assertTrue(update_average["initial_budget_set_complete"])
        self.assertAlmostEqual(update_average["mean_brier_across_initial_budgets"], 0.025)
        self.assertEqual(result["selection_rule"]["primary_endpoint"], "brier_score")
        self.assertIn("never_used_for_selection", result["selection_rule"]["log_loss_role"])
        self.assertEqual(read_json(output), result)

    def test_incomplete_shortlist_is_explicit_and_does_not_apply_selection(self):
        removed = self.report_runs.pop(5)
        self.assertEqual(removed["method"], "update_risk")
        self._write_report(shortlist_status="incomplete")
        result = self._evaluate()
        self.assertEqual(result["status"], "incomplete_shortlist_evaluation")
        self.assertEqual(result["shortlist_evaluation_status"], "incomplete")
        self.assertEqual(result["selection_execution_status"], "not_applicable_incomplete_shortlist")
        self.assertEqual(result["missing_primary_run_ids"], [removed["run_id"]])
        update_average = next(
            row for row in result["initial_budget_averages"]
            if row["method"] == "update_risk" and row["cost_mode"] == "non_oracle_calibrated"
        )
        self.assertFalse(update_average["initial_budget_set_complete"])
        self.assertIsNone(update_average["mean_brier_across_initial_budgets"])

    def test_online_pending_and_failed_rows_are_not_offline_evidence(self):
        self.report_runs[0].update({
            "execution_mode": "online", "status": "completed_online",
        })
        self.report_runs[1]["status"] = "failed_realized_budget_overrun"
        self.report_runs[2]["validation_status"] = "failed"
        self._write_report(shortlist_status="failed")
        result = self._evaluate()
        self.assertEqual(result["status"], "incomplete_shortlist_evaluation")
        self.assertNotIn(
            self.report_runs[0]["run_id"], result["completed_primary_run_ids"],
        )
        self.assertGreaterEqual(len(result["excluded_runs"]), 3)
        report = read_json(self.report_path)
        report["execution_mode"] = "online"
        write_json(self.report_path, report)
        with self.assertRaisesRegex(ValueError, "requires an offline_replay"):
            self._evaluate()

    def test_hash_identity_duplicate_invalid_and_missing_pairs_fail_closed(self):
        cases = (
            "labels_hash", "duplicate_pair", "invalid_probability", "missing_pair",
            "config_run_id", "summary_identity", "duplicate_human_pair",
        )
        for case in cases:
            with self.subTest(case=case):
                self._build_fixture()
                if case == "duplicate_human_pair":
                    rows = list(read_jsonl(self.human_labels))
                    write_jsonl(self.human_labels, rows + [rows[0]])
                    pattern = "Historical human labels require unique"
                else:
                    report_run = self.report_runs[0]
                    labels_path = Path(report_run["output_dir"]) / "labels.jsonl"
                    rows = list(read_jsonl(labels_path))
                    if case == "labels_hash":
                        rows[0]["training_label"] = 0.25
                        pattern = "labels hash mismatch"
                    elif case == "duplicate_pair":
                        rows.append(rows[0])
                        pattern = "unique pair_id"
                    elif case == "invalid_probability":
                        rows[0]["training_label"] = 1.2
                        pattern = "Invalid allocation training_label"
                    elif case == "missing_pair":
                        rows.pop()
                        pattern = "do not exactly match"
                    if case in {"labels_hash", "duplicate_pair", "invalid_probability", "missing_pair"}:
                        write_jsonl(labels_path, rows)
                    if case in {"duplicate_pair", "invalid_probability", "missing_pair"}:
                        report_run["labels_sha256"] = sha256_file(labels_path)
                    if case == "config_run_id":
                        config_path = Path(report_run["config_path"])
                        config = read_json(config_path)
                        config["run_id"] = "different-run"
                        write_json(config_path, config)
                        pattern = "config run_id mismatch"
                    if case == "summary_identity":
                        summary_path = Path(report_run["output_dir"]) / "allocation_summary.json"
                        summary = read_json(summary_path)
                        summary["method"] = "different-method"
                        write_json(summary_path, summary)
                        report_run["summary_sha256"] = sha256_file(summary_path)
                        pattern = "summary identity mismatch"
                    self._write_report()
                with self.assertRaisesRegex(ValueError, pattern):
                    self._evaluate()

    def test_cost_model_lineage_is_required_in_config_and_report(self):
        self.manifest_runs = []
        self.report_runs = []
        cost_model_sha256 = "c" * 64
        self._add_run(
            "0.5B0", "uncertainty", cost_model_sha256=cost_model_sha256,
        )
        self._write_report()
        result = self._evaluate()
        self.assertTrue(result["completed_primary_run_ids"][0].endswith("-costmodel-cccccccccccccccc"))

        self.report_runs[0]["cost_model_sha256"] = "d" * 64
        self._write_report()
        with self.assertRaisesRegex(ValueError, "cost_model_sha256 mismatch"):
            self._evaluate()

    def test_scope_and_budget_fingerprint_share_run_id_and_evaluation_validation(self):
        self.manifest_runs = []
        self.report_runs = []
        self._add_run(
            "0.5B0", "uncertainty", cost_model_sha256="c" * 64,
            cost_model_scope="offline_batch_amortized", budget_fingerprint="a" * 64,
        )
        self._write_report()
        result = self._evaluate()
        self.assertTrue(result["completed_primary_run_ids"][0].endswith(
            "-scope-offline_batch_amortized-b0fp-aaaaaaaaaaaaaaaa",
        ))
        self.report_runs[0]["cost_model_scope"] = "online_single_request_unamortized"
        self._write_report()
        with self.assertRaisesRegex(ValueError, "cost_model_scope mismatch"):
            self._evaluate()
        self.report_runs[0]["cost_model_scope"] = "offline_batch_amortized"
        config_path = Path(self.manifest_runs[0]["config_path"])
        config = read_json(config_path)
        config["budget_fingerprint"] = "b" * 64
        write_json(config_path, config)
        self._write_report()
        with self.assertRaisesRegex(ValueError, "budget_fingerprint mismatch"):
            self._evaluate()

    def _build_improvement_fixture(self):
        self.manifest_runs = []
        self.report_runs = []
        experiment_id = "development512_improvement1"
        allocation_dir = self.root / "artifacts/g1/allocations" / experiment_id
        self.configs_path = allocation_dir / "generated_configs.json"
        self.report_path = allocation_dir / "offline_allocation_validation.json"
        probabilities = {
            "strong_posterior_update_risk": [0.6, 0.9, 0.1, 0.9],
            "random_strong_cap2": [0.45, 0.55, 0.45, 0.55],
            "random_strong_vote": [0.5, 0.5, 0.5, 0.5],
            "strong_static_update_risk": [0.0, 1.0, 0.0, 1.0],
        }
        for budget in ("0.5B0", "1B0"):
            for method, values in probabilities.items():
                self._add_run(
                    budget, method, diagnostic=method == "strong_static_update_risk",
                    probabilities=values, experiment_id=experiment_id,
                )
        self._write_report(experiment_id=experiment_id)

    def _replace_probabilities(
        self, budget, method, probabilities, experiment_id="development512_improvement1",
    ):
        report_run = next(
            run for run in self.report_runs
            if run["budget_id"] == budget and run["method"] == method
        )
        labels_path = Path(report_run["output_dir"]) / "labels.jsonl"
        write_jsonl(labels_path, [
            {"pair_id": f"p{index}", "method": method, "training_label": probability}
            for index, probability in enumerate(probabilities)
        ])
        report_run["labels_sha256"] = sha256_file(labels_path)
        self._write_report(experiment_id=experiment_id)

    def test_improvement_selection_excludes_static_and_reports_all_bootstraps(self):
        self._build_improvement_fixture()
        result = self._evaluate()
        self.assertEqual(result["status"], "complete_shortlist_evaluation")
        self.assertEqual(len(result["completed_primary_run_ids"]), 6)
        self.assertEqual(len(result["completed_diagnostic_run_ids"]), 2)
        self.assertEqual(len(result["diagnostic_groups"]), 2)
        self.assertTrue(all(
            [row["method"] for row in group["methods"]] == ["strong_static_update_risk"]
            for group in result["diagnostic_groups"]
        ))
        self.assertEqual(len(result["candidate_random_comparisons"]), 4)
        self.assertEqual(len(result["posterior_cap2_head_to_head"]), 2)
        comparisons = result["candidate_random_comparisons"] + result["posterior_cap2_head_to_head"]
        self.assertTrue(any(row["ci_crosses_zero"] for row in comparisons))
        self.assertTrue(all(not row["statistical_superiority_claimed"] for row in comparisons))
        averages = {row["method"]: row for row in result["initial_budget_averages"]}
        self.assertEqual(set(averages), {
            "strong_posterior_update_risk", "random_strong_cap2", "random_strong_vote",
        })
        self.assertNotIn("strong_static_update_risk", averages)
        self.assertAlmostEqual(
            averages["strong_posterior_update_risk"]["mean_brier_across_initial_budgets"], 0.0975,
        )
        selection = result["point_estimate_selection"]
        self.assertEqual(selection["status"], "completed")
        self.assertEqual(selection["selected_method"], "strong_posterior_update_risk")
        self.assertTrue(all(row["eligible"] for row in selection["candidates"]))
        self.assertFalse(selection["statistical_superiority_claimed"])

    def test_improvement_selection_enforces_each_budget_and_random_fallback(self):
        self._build_improvement_fixture()
        self._replace_probabilities(
            "1B0", "strong_posterior_update_risk", [0.6, 0.4, 0.6, 0.4],
        )
        result = self._evaluate()
        candidates = {
            row["method"]: row for row in result["point_estimate_selection"]["candidates"]
        }
        self.assertLess(
            candidates["strong_posterior_update_risk"]["mean_brier_across_initial_budgets"],
            result["point_estimate_selection"]["reference"]["mean_brier_across_initial_budgets"],
        )
        self.assertFalse(candidates["strong_posterior_update_risk"]["eligible"])
        self.assertEqual(result["point_estimate_selection"]["selected_method"], "random_strong_cap2")

        self._replace_probabilities("0.5B0", "random_strong_vote", [0.0, 1.0, 0.0, 1.0])
        self._replace_probabilities("1B0", "random_strong_vote", [0.0, 1.0, 0.0, 1.0])
        result = self._evaluate()
        self.assertEqual(result["point_estimate_selection"]["selected_method"], "random_strong_vote")
        self.assertTrue(result["point_estimate_selection"]["fallback_to_reference"])

    def test_improvement_command_line_uses_independent_default_output(self):
        self._build_improvement_fixture()
        script = Path(__file__).parents[1] / "scripts/evaluate_development_allocations.py"
        argv = [
            "evaluate_development_allocations.py", "--root", str(self.root),
            "--experiment-id", "development512_improvement1",
        ]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            runpy.run_path(str(script), run_name="__main__")
        output = (
            self.root / "artifacts/g1/allocations/development512_improvement1"
            / "allocation_label_evaluation.json"
        )
        result = read_json(output)
        self.assertEqual(result["experiment_id"], "development512_improvement1")
        self.assertEqual(len(result["completed_primary_run_ids"]), 6)

    def _build_improvement2_fixture(self):
        self.manifest_runs = []
        self.report_runs = []
        experiment_id = "development512_improvement2"
        allocation_dir = self.root / "artifacts/g1/allocations" / experiment_id
        self.configs_path = allocation_dir / "generated_configs.json"
        self.report_path = allocation_dir / "offline_allocation_validation.json"
        probabilities = {
            "posterior_first_random_second_cap2": [0.4, 0.6, 0.4, 0.6],
            "random_strong_cap2": [0.45, 0.55, 0.45, 0.55],
            "random_strong_vote": [0.5, 0.5, 0.5, 0.5],
        }
        for budget in ("0.5B0", "1B0"):
            for method, values in probabilities.items():
                self._add_run(
                    budget, method, probabilities=values, experiment_id=experiment_id,
                )
        self._write_report(experiment_id=experiment_id)

    def test_improvement2_selection_and_four_diagnostic_bootstraps(self):
        self._build_improvement2_fixture()
        result = self._evaluate()
        self.assertEqual(result["status"], "complete_shortlist_evaluation")
        self.assertEqual(result["selection_rule"], IMPROVEMENT2_SELECTION_RULE)
        self.assertEqual(len(result["completed_primary_run_ids"]), 6)
        self.assertEqual(result["completed_diagnostic_run_ids"], [])
        self.assertEqual(result["diagnostic_groups"], [])
        self.assertEqual(len(result["hybrid_cap2_comparisons"]), 2)
        self.assertEqual(len(result["hybrid_random_comparisons"]), 2)
        comparisons = result["hybrid_cap2_comparisons"] + result["hybrid_random_comparisons"]
        self.assertEqual({row["budget_id"] for row in comparisons}, {"0.5B0", "1B0"})
        self.assertTrue(all(
            row["method"] == "posterior_first_random_second_cap2" for row in comparisons
        ))
        self.assertEqual(
            {row["reference"] for row in result["hybrid_cap2_comparisons"]},
            {"random_strong_cap2"},
        )
        self.assertEqual(
            {row["reference"] for row in result["hybrid_random_comparisons"]},
            {"random_strong_vote"},
        )
        self.assertTrue(all(row["resample_count"] == 2000 for row in comparisons))
        self.assertTrue(all(row["confidence_level"] == 0.95 for row in comparisons))
        self.assertTrue(all(not row["statistical_superiority_claimed"] for row in comparisons))
        averages = {row["method"]: row for row in result["initial_budget_averages"]}
        self.assertEqual(set(averages), {
            "posterior_first_random_second_cap2", "random_strong_cap2", "random_strong_vote",
        })
        selection = result["point_estimate_selection"]
        self.assertEqual(selection["status"], "completed")
        self.assertEqual(selection["selected_method"], "posterior_first_random_second_cap2")
        self.assertFalse(selection["fallback_to_reference"])
        self.assertTrue(selection["candidate"]["eligible"])
        self.assertTrue(selection["candidate"]["no_budget_point_estimate_above_reference"])
        self.assertTrue(selection["candidate"]["strictly_below_reference_on_average"])
        self.assertFalse(selection["statistical_superiority_claimed"])
        self.assertNotIn("candidate_random_comparisons", result)
        self.assertNotIn("posterior_cap2_head_to_head", result)

        script = Path(__file__).parents[1] / "scripts/evaluate_development_allocations.py"
        argv = [
            "evaluate_development_allocations.py", "--root", str(self.root),
            "--experiment-id", "development512_improvement2",
        ]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            runpy.run_path(str(script), run_name="__main__")
        output = (
            self.root / "artifacts/g1/allocations/development512_improvement2"
            / "allocation_label_evaluation.json"
        )
        self.assertEqual(read_json(output)["point_estimate_selection"], selection)

    def test_improvement2_enforces_each_budget_and_strict_average(self):
        experiment_id = "development512_improvement2"
        self._build_improvement2_fixture()
        self._replace_probabilities(
            "0.5B0", "posterior_first_random_second_cap2", [0.0, 1.0, 0.0, 1.0],
            experiment_id=experiment_id,
        )
        self._replace_probabilities(
            "1B0", "posterior_first_random_second_cap2", [0.6, 0.4, 0.6, 0.4],
            experiment_id=experiment_id,
        )
        result = self._evaluate()
        selection = result["point_estimate_selection"]
        self.assertLess(selection["candidate"]["average_brier_difference_vs_reference"], 0.0)
        self.assertFalse(selection["candidate"]["no_budget_point_estimate_above_reference"])
        self.assertFalse(selection["candidate"]["eligible"])
        self.assertEqual(selection["selected_method"], "random_strong_cap2")
        self.assertTrue(selection["fallback_to_reference"])

        self._build_improvement2_fixture()
        for budget in ("0.5B0", "1B0"):
            self._replace_probabilities(
                budget, "posterior_first_random_second_cap2", [0.45, 0.55, 0.45, 0.55],
                experiment_id=experiment_id,
            )
        result = self._evaluate()
        selection = result["point_estimate_selection"]
        self.assertEqual(selection["candidate"]["average_brier_difference_vs_reference"], 0.0)
        self.assertTrue(selection["candidate"]["no_budget_point_estimate_above_reference"])
        self.assertFalse(selection["candidate"]["strictly_below_reference_on_average"])
        self.assertFalse(selection["candidate"]["eligible"])
        self.assertEqual(selection["selected_method"], "random_strong_cap2")

    def test_improvement2_evaluation_rejects_non13_seed_with_unchanged_run_id(self):
        experiment_id = "development512_improvement2"
        for method in (
            "posterior_first_random_second_cap2", "random_strong_cap2", "random_strong_vote",
        ):
            with self.subTest(method=method):
                self._build_improvement2_fixture()
                report_run = next(
                    run for run in self.report_runs
                    if run["budget_id"] == "0.5B0" and run["method"] == method
                )
                config_path = Path(report_run["config_path"])
                config = read_json(config_path)
                self.assertEqual(config["run_id"], report_run["run_id"])
                config["random_seed"] = 12
                write_json(config_path, config)
                self.assertEqual(config["run_id"], report_run["run_id"])
                with self.assertRaisesRegex(ValueError, "evaluation requires random_seed=13"):
                    self._evaluate()

    def test_improvement2_missing_reference_or_comparisons_cannot_complete_or_select(self):
        experiment_id = "development512_improvement2"
        for missing_method in ("random_strong_vote", "random_strong_cap2"):
            with self.subTest(missing_method=missing_method):
                self._build_improvement2_fixture()
                self.manifest_runs = [
                    run for run in self.manifest_runs if run["method"] != missing_method
                ]
                self.report_runs = [
                    run for run in self.report_runs if run["method"] != missing_method
                ]
                self._write_report(experiment_id=experiment_id)
                result = self._evaluate()
                self.assertEqual(len(result["completed_primary_run_ids"]), 4)
                self.assertEqual(len(result["expected_primary_run_ids"]), 4)
                self.assertEqual(result["status"], "incomplete_shortlist_evaluation")
                self.assertEqual(result["selection_execution_status"], "not_applicable_incomplete_shortlist")
                self.assertFalse(result["method_set_validation"]["complete"])
                self.assertFalse(result["comparison_coverage_validation"]["complete"])
                self.assertEqual(
                    result["comparison_coverage_validation"]["available_comparison_count"], 2,
                )
                self.assertTrue(all(
                    row["missing_methods"] == [missing_method]
                    for row in result["method_set_validation"]["budgets"]
                ))
                selection = result["point_estimate_selection"]
                self.assertEqual(
                    selection["status"], "not_applicable_incomplete_primary_or_missing_reference",
                )
                self.assertIsNone(selection["selected_method"])

    def test_improvement2_extra_method_cannot_complete_or_select(self):
        experiment_id = "development512_improvement2"
        self._build_improvement2_fixture()
        for budget in ("0.5B0", "1B0"):
            self._add_run(
                budget, "uncertainty", probabilities=[0.2, 0.8, 0.3, 0.7],
                experiment_id=experiment_id,
            )
        self._write_report(experiment_id=experiment_id)
        result = self._evaluate()
        self.assertEqual(len(result["completed_primary_run_ids"]), 8)
        self.assertEqual(result["status"], "incomplete_shortlist_evaluation")
        self.assertFalse(result["method_set_validation"]["complete"])
        self.assertTrue(result["comparison_coverage_validation"]["complete"])
        self.assertTrue(all(
            row["unexpected_methods"] == ["uncertainty"]
            for row in result["method_set_validation"]["budgets"]
        ))
        self.assertIsNone(result["point_estimate_selection"]["selected_method"])

    def test_command_line_writes_machine_readable_default_output(self):
        script = Path(__file__).parents[1] / "scripts/evaluate_development_allocations.py"
        argv = ["evaluate_development_allocations.py", "--root", str(self.root)]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            runpy.run_path(str(script), run_name="__main__")
        output = self.root / "artifacts/g1/allocations/development512/allocation_label_evaluation.json"
        result = read_json(output)
        self.assertEqual(result["status"], "complete_shortlist_evaluation")
        self.assertEqual(len(result["completed_primary_run_ids"]), 6)
        self.assertEqual(result["execution_mode"], "offline_replay")


if __name__ == "__main__":
    unittest.main()
