import json
import tempfile
import unittest
from pathlib import Path

from budgeted_pref.calibration import evaluate_calibrator_file, fit_calibrator_file, load_calibrators
from budgeted_pref.cost_ledger import build_run_ledger
from budgeted_pref.g1 import (
    _compare_ledger_identity, predicted_local_risk, run_g1_analysis,
    spearman_correlation, top_decile_metrics, true_soft_label_gradient_error,
)
from budgeted_pref.io_utils import read_json, read_jsonl, sha256_file, write_json, write_jsonl


def write_panel(votes_path, labels_path, labels):
    votes = []
    for pair_index, (pair_id, label) in enumerate(sorted(labels.items())):
        preferred = "A" if label else "B"
        for judge in ("cheap", "strong"):
            correct_count = 5 if judge == "cheap" else 7
            for sample_index in range(8):
                order = "AB" if sample_index % 2 == 0 else "BA"
                correct = (sample_index + pair_index) % 8 < correct_count
                canonical = preferred if correct else ("B" if preferred == "A" else "A")
                displayed = canonical if order == "AB" else ("B" if canonical == "A" else "A")
                votes.append({
                    "vote_id": f"{pair_id}:{judge}:{sample_index}",
                    "pair_id": pair_id, "judge_id": judge,
                    "sample_index": sample_index, "order": order,
                    "displayed_choice": displayed, "canonical_choice": canonical,
                    "raw_response": json.dumps({"answer": displayed}),
                    "cost": 0.1 if judge == "cheap" else 0.2, "cost_unit": "gpu_hour",
                })
    write_jsonl(votes_path, votes)
    write_jsonl(labels_path, [
        {"pair_id": pair_id, "human_label": label} for pair_id, label in sorted(labels.items())
    ])


def add_run_identity(ledger, **overrides):
    metadata = {
        "pair_ids": [f"e{i}" for i in range(10)],
        "model": "test-model", "seed": 13, "budget": 10.0,
        "training_tokens": 1000, "epoch_pair_order_sha256": ["epoch-hash"],
        "candidate_pair_ids_sha256": "candidate-hash",
    }
    metadata.update(overrides)
    ledger["run_metadata"] = metadata
    return ledger


def add_allocation_only_identity(ledger, **overrides):
    metadata = {
        "pairs_sha256": "pairs-hash", "model": "test-model", "seed": 13,
        "budget": 10.0, "online_budget_scope": "allocation-only-scope",
        "judges": {
            "cheap": {"model": "cheap-model", "revision": "a" * 40, "tensor_parallel_size": 1},
            "strong": {"model": "strong-model", "revision": "b" * 40, "tensor_parallel_size": 2},
        },
        "calibrator_sha256": "calibrator-hash", "cost_model_sha256": "cost-model-hash",
        "information_weight_mode": "equal", "initial_votes_per_pair": 0,
        "nonpositive_score_action": "continue", "judge_residency_policy": "keep_loaded",
    }
    metadata.update(overrides)
    ledger["run_metadata"] = metadata
    ledger["comparison_manifest"] = {
        "allocation_only": True, "end_to_end_total_savings_claim": False,
    }
    return ledger


class G1MetricTests(unittest.TestCase):
    def test_gradient_error_and_predicted_risk_formulas(self):
        self.assertAlmostEqual(true_soft_label_gradient_error(0.25, 1, 2.0), 2.25)
        self.assertAlmostEqual(predicted_local_risk(0.25, 2.0), 0.75)
        self.assertAlmostEqual(true_soft_label_gradient_error(0.25, 0, 2.0), 0.25)

    def test_top_decile_capture_overlap_and_spearman(self):
        pairs = [f"p{index}" for index in range(10)]
        errors = {pair: float(index) for index, pair in enumerate(pairs)}
        aligned = top_decile_metrics(errors, errors)
        self.assertEqual(aligned["top_decile_count"], 1)
        self.assertEqual(aligned["selected_pair_ids"], ["p9"])
        self.assertAlmostEqual(aligned["top_decile_total_error_capture_rate"], 0.2)
        self.assertEqual(aligned["top_decile_overlap_rate"], 1.0)
        self.assertAlmostEqual(aligned["spearman_correlation"], 1.0)
        inverse = {pair: -value for pair, value in errors.items()}
        reversed_metrics = top_decile_metrics(inverse, errors)
        self.assertEqual(reversed_metrics["top_decile_overlap_rate"], 0.0)
        self.assertAlmostEqual(reversed_metrics["spearman_correlation"], -1.0)
        self.assertIsNone(spearman_correlation({pair: 1.0 for pair in pairs}, errors))

    def test_allocation_only_identity_omits_training_and_each_tamper_fails(self):
        uniform = add_allocation_only_identity(build_run_ledger(
            "u", "uniform_soft", "gpu_hour", execution_mode="online",
            controller_seconds=1.0, controller_cost_per_second=0.05,
            components={"revealed_judging_votes": 10.0},
        ))
        method = add_allocation_only_identity(build_run_ledger(
            "m", "update_risk", "gpu_hour", execution_mode="online",
            controller_seconds=1.0, controller_cost_per_second=0.05,
            components={"revealed_judging_votes": 4.0, "gradient_sensitivity": 1.0},
            sensitivity_mode="exact",
        ))
        matched = _compare_ledger_identity(uniform, method)
        self.assertEqual(matched["status"], "matched")
        self.assertEqual(matched["comparison_mode"], "allocation_only")
        self.assertFalse(any(key.startswith("training_") for key in matched["compared_fields"]))
        changed_judges = json.loads(json.dumps(method["run_metadata"]["judges"]))
        changed_judges["strong"]["revision"] = "c" * 40
        cases = (
            ("budget_scope", "online_budget_scope", "different-scope"),
            ("judge_config_and_revision", "judges", changed_judges),
            ("calibrator", "calibrator_sha256", "tampered-calibrator"),
            ("cost_model", "cost_model_sha256", "tampered-cost-model"),
            ("weight_mode", "information_weight_mode", "calibrated_logistic_slope_relative_to_cheap"),
            ("initialization", "initial_votes_per_pair", 1),
            ("stopping_rule", "nonpositive_score_action", "stop"),
            ("residency_policy", "judge_residency_policy", "unload_after_action"),
        )
        for dimension, field, changed in cases:
            with self.subTest(dimension=dimension):
                original = json.loads(json.dumps(method["run_metadata"][field]))
                method["run_metadata"][field] = changed
                checked = _compare_ledger_identity(uniform, method)
                self.assertEqual(checked["status"], "mismatch")
                self.assertIn(dimension, checked["mismatched_identity_dimensions"])
                method["run_metadata"][field] = original
        uniform["comparison_manifest"]["allocation_only"] = False
        uniform["run_metadata"]["training_tokens"] = ""
        method["comparison_manifest"]["allocation_only"] = False
        method["run_metadata"]["training_tokens"] = ""
        end_to_end = _compare_ledger_identity(uniform, method)
        self.assertEqual(end_to_end["status"], "insufficient_metadata")
        self.assertIn("training_tokens", end_to_end["missing_identity_dimensions"])


class G1IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        train_votes, train_labels = self.root / "train_votes.jsonl", self.root / "train_labels.jsonl"
        self.votes, self.labels = self.root / "eval_votes.jsonl", self.root / "eval_labels.jsonl"
        write_panel(train_votes, train_labels, {f"t{i}": i % 2 for i in range(6)})
        write_panel(self.votes, self.labels, {f"e{i}": i % 2 for i in range(10)})
        self.legacy = self.root / "legacy_calibrator.json"
        self.history = self.root / "history_calibrator.json"
        fit_calibrator_file(train_votes, train_labels, self.legacy, method="logistic", min_pairs=2)
        fit_calibrator_file(train_votes, train_labels, self.history, method="history_logistic", min_pairs=2)
        self.legacy_eval = self.root / "legacy_evaluation.json"
        self.history_eval = self.root / "history_evaluation.json"
        evaluate_calibrator_file(self.legacy, self.votes, self.labels, self.legacy_eval)
        evaluate_calibrator_file(self.history, self.votes, self.labels, self.history_eval)
        self.sensitivity = self.root / "sensitivity.jsonl"
        write_jsonl(self.sensitivity, [
            {
                "pair_id": f"e{i}", "mode": "projected", "exact_norm": 0.5 + i * 0.2,
                "sensitivity": 0.1 + i * 0.05,
                "dpo_logit": (i - 4.5) * 0.3, "projection": [1.0 + i, 1.0],
                "projection_dim": 2, "projection_seed": 17,
            }
            for i in range(10)
        ])
        self.pairs = self.root / "pairs.jsonl"
        write_jsonl(self.pairs, [{"pair_id": f"e{i}"} for i in range(10)])
        self.sensitivity_summary = self.root / "sensitivity_summary.json"
        write_json(self.sensitivity_summary, {
            "status": "completed", "mode": "projected", "pair_count": 10,
            "records_sha256": sha256_file(self.sensitivity), "pairs_sha256": sha256_file(self.pairs),
            "projection_dim": 2, "projection_seed": 17, "cost_unit": "gpu_hour",
            "sft_adapter_sha256": "adapter-hash", "base_model_revision": "model-revision",
        })
        self.config_path = self.root / "g1.json"
        self.config = {
            "split": "development", "output_dir": str(self.root / "g1_output"), "bins": 5,
            "calibration": {
                "votes_path": str(self.votes), "labels_path": str(self.labels),
                "methods": [
                    {"name": "identity_raw", "type": "identity"},
                    {"name": "per_judge_logistic", "type": "per_judge",
                     "calibrator_path": str(self.legacy), "evaluation_path": str(self.legacy_eval)},
                    {"name": "history_logistic", "type": "history",
                     "calibrator_path": str(self.history), "evaluation_path": str(self.history_eval)},
                ],
            },
            "proxy": {
                "calibration_method": "history_logistic", "sensitivities_path": str(self.sensitivity),
                "sensitivity_summary_path": str(self.sensitivity_summary), "pairs_path": str(self.pairs),
            },
            "make_figures": False,
        }
        write_json(self.config_path, self.config)

    def tearDown(self):
        self.tmp.cleanup()

    def test_common_pair_intersection_static_cost_and_pending_gate(self):
        history_evaluation = read_json(self.history_eval)
        history_evaluation["evaluation_pair_ids"].remove("e9")
        history_evaluation["evaluation_pair_count"] = 9
        write_json(self.history_eval, history_evaluation)
        result = run_g1_analysis(self.config_path)
        calibration = result["calibration"]
        self.assertEqual(calibration["common_pair_count"], 9)
        self.assertNotIn("e9", calibration["common_pair_ids"])
        methods = {row["name"]: row for row in calibration["methods"]}
        self.assertEqual(methods["identity_raw"]["input_pair_count"], 10)
        self.assertEqual(methods["history_logistic"]["input_pair_count"], 9)
        self.assertEqual(methods["history_logistic"]["excluded_pair_ids"], [])
        self.assertEqual(methods["identity_raw"]["excluded_pair_ids"], ["e9"])
        self.assertEqual(calibration["comparison_state"]["state_id"], "full_n16")
        self.assertTrue(calibration["comparison_state"]["same_vote_ids_for_every_method"])
        self.assertEqual(
            set(calibration["method_common_input_vote_ids_sha256"].values()),
            {calibration["common_full_n16_vote_ids_sha256"]},
        )
        for method in methods.values():
            self.assertEqual(method["evaluation_state_id"], "full_n16")
            self.assertEqual(method["judge_vote_counts"], {"cheap": 8, "strong": 8})
            self.assertEqual(
                method["common_input_vote_ids_sha256"],
                calibration["common_full_n16_vote_ids_sha256"],
            )
        self.assertTrue(all(
            len(vote_ids) == 16 and len(set(vote_ids)) == 16
            for vote_ids in calibration["common_full_n16_vote_ids_by_pair"].values()
        ))
        history_model = load_calibrators(self.history)
        all_votes = list(read_jsonl(self.votes))
        for row in methods["history_logistic"]["predictions"]:
            pair_votes = [vote for vote in all_votes if vote["pair_id"] == row["pair_id"]]
            self.assertAlmostEqual(row["q"], history_model.predict(row["pair_id"], pair_votes))
        self.assertEqual(result["proxy"]["pair_count"], 9)
        self.assertEqual(result["proxy"]["pair_intersection"]["extra_sensitivity_pair_ids"], ["e9"])
        self.assertEqual(set(result["proxy"]["methods"]), {
            "uncertainty", "sensitivity_only", "sharp_adapted", "w_sharp_adapted",
            "active_dpo_strong_vote_adapted", "update_risk", "projected_static_update_risk",
        })
        active = result["proxy"]["methods"]["active_dpo_strong_vote_adapted"]
        self.assertEqual(active["status"], "not_applicable_static_initialization")
        self.assertEqual(active["required_evaluation"], "dynamic_per_vote_replay")
        for field in ("score_by_pair", "top_decile_total_error_capture_rate", "spearman_correlation"):
            self.assertNotIn(field, active)
        proxy_pairs = {row["pair_id"]: row for row in result["proxy"]["pairs"]}
        for pair_id, row in proxy_pairs.items():
            self.assertEqual(row["exact_sensitivity"], row["exact_norm"])
            self.assertNotEqual(row["projected_sensitivity"], row["exact_norm"])
            exact_score = result["proxy"]["methods"]["update_risk"]["score_by_pair"][pair_id]
            deployment_score = result["proxy"]["methods"]["projected_static_update_risk"]["score_by_pair"][pair_id]
            self.assertAlmostEqual(exact_score, predicted_local_risk(row["q"], row["exact_norm"]))
            self.assertAlmostEqual(deployment_score, predicted_local_risk(row["q"], row["projected_sensitivity"]))
            self.assertAlmostEqual(row["true_soft_label_gradient_error"], (row["y"] - row["q"]) ** 2 * row["exact_norm"] ** 2)
        self.assertIn("projected-gradient", result["proxy"]["projected_static_update_risk_definition"])
        self.assertIn("not the projected static score input", result["proxy"]["exact_norm_scope"])
        frontier = result["cost"]["static_frontier"]["frontier"]
        identity_costs = {
            row["state_id"]: row["mean_revealed_vote_gpu_hours"]
            for row in frontier if row["calibration_method"] == "identity_raw"
        }
        self.assertAlmostEqual(identity_costs["cheap_only_n2"], 0.2)
        self.assertAlmostEqual(identity_costs["strong_only_n2"], 0.4)
        self.assertAlmostEqual(identity_costs["mixed_n2"], 0.3)
        legacy_states = [row for row in frontier if row["calibration_method"] == "per_judge_logistic"]
        self.assertEqual([row["state_id"] for row in legacy_states], ["full_n16"])
        self.assertAlmostEqual(legacy_states[0]["mean_revealed_vote_gpu_hours"], 2.4)
        history_states = [row for row in frontier if row["calibration_method"] == "history_logistic"]
        self.assertEqual(len(history_states), 9)
        self.assertEqual(result["cost"]["status"], "pending")
        self.assertEqual(result["cost"]["online_cost_gate"]["status"], "pending")
        self.assertEqual(result["status"], "completed_with_cost_gate_pending")
        self.assertEqual(result["acceptance_status"], "pending")
        self.assertEqual(result["cost"]["acceptance_status"], "pending")
        self.assertEqual(result["figures"]["files"], [])
        self.assertFalse(list((self.root / "g1_output").glob("figures/*.png")))
        self.assertEqual(read_json(self.root / "g1_output/g1_evidence.json"), result)

    def test_missing_sensitivity_pair_fails_closed(self):
        rows = [row for row in read_jsonl(self.sensitivity) if row["pair_id"] != "e3"]
        write_jsonl(self.sensitivity, rows)
        summary = read_json(self.sensitivity_summary)
        summary["records_sha256"] = sha256_file(self.sensitivity)
        summary["pair_count"] = len(rows)
        write_json(self.sensitivity_summary, summary)
        with self.assertRaisesRegex(ValueError, "missing common pairs.*e3"):
            run_g1_analysis(self.config_path, self.root / "missing_output")
        self.assertFalse((self.root / "missing_output/g1_evidence.json").exists())

    def test_online_cost_gate_ratios_and_complete_data_figures(self):
        uniform = add_run_identity(build_run_ledger(
            "u", "uniform_soft", "gpu_hour", execution_mode="online",
            controller_seconds=10.0, controller_cost_per_second=0.05,
            components={
                "revealed_judging_votes": 10.0, "selection": 0.4,
                "invalid_generation": 0.2, "model_loading": 0.3,
                "final_judging": 2.0, "dpo_training": 5.0,
                "training_model_loading": 1.0,
            },
        ))
        update = add_run_identity(build_run_ledger(
            "r", "update_risk", "gpu_hour", execution_mode="online",
            controller_seconds=10.0, controller_cost_per_second=0.05,
            components={
                "revealed_judging_votes": 4.0, "gradient_sensitivity": 2.0,
                "logit_sensitivity": 0.0, "selection": 0.2,
                "invalid_generation": 0.1, "model_loading": 0.2,
                "final_judging": 2.0, "dpo_training": 5.0,
                "training_model_loading": 1.0,
            },
            sensitivity_mode="exact",
        ))
        uniform_path, update_path = self.root / "uniform_ledger.json", self.root / "update_ledger.json"
        write_json(uniform_path, uniform)
        write_json(update_path, update)
        self.config["online_cost_gate"] = {
            "uniform_ledger_path": str(uniform_path),
            "method_ledger_paths": {"update_risk": str(update_path)},
            "check_sources": False,
        }
        self.config["make_figures"] = True
        write_json(self.config_path, self.config)
        result = run_g1_analysis(self.config_path, self.root / "online_output")
        gate = result["cost"]["online_cost_gate"]
        self.assertEqual(gate["status"], "completed")
        self.assertEqual(gate["cost_gate_status"], "passed")
        measured = gate["methods"][0]
        self.assertEqual(measured["identity_check"]["status"], "matched")
        self.assertAlmostEqual(measured["judging_savings_vs_uniform_gpu_hours"], 6.0)
        self.assertAlmostEqual(measured["judging_savings_ratio_vs_uniform"], 0.6)
        self.assertAlmostEqual(measured["controller_plus_gradient_to_judging_savings_ratio"], 2.5 / 6.0)
        self.assertAlmostEqual(measured["uniform_allocation_cost"], 11.4)
        self.assertAlmostEqual(measured["method_allocation_cost"], 7.0)
        self.assertAlmostEqual(measured["uniform_total_cost"], 19.4)
        self.assertAlmostEqual(measured["method_total_cost"], 15.0)
        self.assertAlmostEqual(measured["net_allocation_savings"], 4.4)
        self.assertAlmostEqual(measured["net_total_savings"], 4.4)
        self.assertEqual(measured["net_savings_status"], "positive_net_savings")
        self.assertEqual(measured["cost_gate_status"], "passed")
        for component in (
            "controller", "selection", "model_loading", "logit_sensitivity",
            "gradient_sensitivity", "invalid_generation",
        ):
            self.assertIn(component, measured["method_allocation_components"])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["figures"]["files"]), 3)
        self.assertTrue(all(Path(path).is_file() for path in result["figures"]["files"]))

    def test_allocation_only_online_cost_gate_passes_without_training_identity(self):
        uniform = add_allocation_only_identity(build_run_ledger(
            "u", "uniform_soft", "gpu_hour", execution_mode="online",
            controller_seconds=1.0, controller_cost_per_second=0.05,
            components={"revealed_judging_votes": 10.0},
        ))
        method = add_allocation_only_identity(build_run_ledger(
            "m", "update_risk", "gpu_hour", execution_mode="online",
            controller_seconds=1.0, controller_cost_per_second=0.05,
            components={"revealed_judging_votes": 4.0, "gradient_sensitivity": 1.0},
            sensitivity_mode="exact",
        ))
        for field in ("training_tokens", "epoch_pair_order_sha256", "candidate_pair_ids_sha256"):
            self.assertNotIn(field, uniform["run_metadata"])
            self.assertNotIn(field, method["run_metadata"])
        uniform_path, method_path = self.root / "uniform_allocation.json", self.root / "method_allocation.json"
        write_json(uniform_path, uniform)
        write_json(method_path, method)
        self.config["online_cost_gate"] = {
            "uniform_ledger_path": str(uniform_path),
            "method_ledger_paths": {"update_risk": str(method_path)},
            "check_sources": False,
        }
        write_json(self.config_path, self.config)
        result = run_g1_analysis(self.config_path, self.root / "allocation_only_output")
        gate = result["cost"]["online_cost_gate"]
        self.assertEqual(gate["cost_gate_status"], "passed")
        identity = gate["methods"][0]["identity_check"]
        self.assertEqual(identity["status"], "matched")
        self.assertEqual(identity["comparison_mode"], "allocation_only")

    def test_nonpositive_net_total_savings_never_passes_cost_gate(self):
        uniform = add_run_identity(build_run_ledger(
            "u", "uniform_soft", "gpu_hour", execution_mode="online",
            controller_seconds=10.0, controller_cost_per_second=0.05,
            components={"revealed_judging_votes": 10.0},
        ))
        sharp = add_run_identity(build_run_ledger(
            "r", "w_sharp_adapted", "gpu_hour", execution_mode="online",
            controller_seconds=10.0, controller_cost_per_second=0.05,
            components={
                "revealed_judging_votes": 10.0, "logit_sensitivity": 2.0,
                "selection": 0.5, "model_loading": 0.25,
                "invalid_generation": 0.25,
            },
            sensitivity_mode="logit",
        ))
        uniform_path, sharp_path = self.root / "uniform_no_net.json", self.root / "sharp_no_net.json"
        write_json(uniform_path, uniform)
        write_json(sharp_path, sharp)
        self.config["online_cost_gate"] = {
            "uniform_ledger_path": str(uniform_path),
            "method_ledger_paths": {"w_sharp_adapted": str(sharp_path)},
            "check_sources": False,
        }
        self.config["make_figures"] = True
        write_json(self.config_path, self.config)
        result = run_g1_analysis(self.config_path, self.root / "no_net_output")
        gate = result["cost"]["online_cost_gate"]
        measured = gate["methods"][0]
        self.assertEqual(gate["status"], "no_net_savings")
        self.assertEqual(gate["cost_gate_status"], "no_net_savings")
        self.assertEqual(measured["cost_gate_status"], "no_net_savings")
        self.assertEqual(measured["net_savings_status"], "no_net_savings")
        self.assertEqual(measured["identity_check"]["status"], "matched")
        self.assertAlmostEqual(measured["judging_savings_vs_uniform_gpu_hours"], 0.0)
        self.assertAlmostEqual(measured["net_allocation_savings"], -3.0)
        self.assertAlmostEqual(measured["net_total_savings"], -3.0)
        self.assertIsNone(measured["controller_plus_gradient_to_judging_savings_ratio"])
        self.assertEqual(result["status"], "completed_with_cost_gate_failed")
        self.assertEqual(result["acceptance_status"], "failed")
        self.assertEqual(result["cost"]["acceptance_status"], "failed")
        self.assertEqual(len(result["figures"]["files"]), 3)
        self.assertTrue(all(Path(path).is_file() for path in result["figures"]["files"]))

    def test_positive_savings_with_missing_identity_does_not_pass(self):
        uniform = build_run_ledger(
            "u", "uniform_soft", "gpu_hour", execution_mode="online",
            controller_seconds=10.0, controller_cost_per_second=0.05,
            components={"revealed_judging_votes": 10.0},
        )
        update = build_run_ledger(
            "r", "update_risk", "gpu_hour", execution_mode="online",
            controller_seconds=10.0, controller_cost_per_second=0.05,
            components={"revealed_judging_votes": 4.0, "gradient_sensitivity": 2.0},
            sensitivity_mode="exact",
        )
        uniform_path, update_path = self.root / "uniform_no_identity.json", self.root / "update_no_identity.json"
        write_json(uniform_path, uniform)
        write_json(update_path, update)
        self.config["online_cost_gate"] = {
            "uniform_ledger_path": str(uniform_path),
            "method_ledger_paths": {"update_risk": str(update_path)},
            "check_sources": False,
        }
        write_json(self.config_path, self.config)
        result = run_g1_analysis(self.config_path, self.root / "no_identity_output")
        gate = result["cost"]["online_cost_gate"]
        measured = gate["methods"][0]
        self.assertGreater(measured["net_total_savings"], 0.0)
        self.assertEqual(measured["identity_check"]["status"], "insufficient_metadata")
        self.assertEqual(
            measured["identity_check"]["missing_identity_dimensions"],
            [
                "pair", "model", "seed", "budget", "training_tokens",
                "training_epoch_order", "training_candidate_manifest",
            ],
        )
        self.assertEqual(gate["status"], "identity_check_insufficient")
        self.assertEqual(measured["cost_gate_status"], "identity_check_insufficient")
        self.assertNotEqual(gate["cost_gate_status"], "passed")

    def test_sensitivity_summary_tampering_fails_closed(self):
        summary = read_json(self.sensitivity_summary)
        summary["records_sha256"] = "0" * 64
        write_json(self.sensitivity_summary, summary)
        with self.assertRaisesRegex(ValueError, "records do not match"):
            run_g1_analysis(self.config_path, self.root / "bad_sensitivity_output")
        self.assertFalse((self.root / "bad_sensitivity_output/g1_evidence.json").exists())

    def test_total_cost_training_mismatch_never_passes(self):
        uniform = add_run_identity(build_run_ledger(
            "u", "uniform_soft", "gpu_hour", execution_mode="online",
            controller_seconds=1.0, controller_cost_per_second=0.05,
            components={"revealed_judging_votes": 10.0, "dpo_training": 2.0},
        ))
        update = add_run_identity(build_run_ledger(
            "r", "update_risk", "gpu_hour", execution_mode="online",
            controller_seconds=1.0, controller_cost_per_second=0.05,
            components={"revealed_judging_votes": 4.0, "dpo_training": 2.0, "gradient_sensitivity": 1.0},
            sensitivity_mode="exact",
        ), training_tokens=999)
        uniform_path, update_path = self.root / "uniform_training.json", self.root / "update_training.json"
        write_json(uniform_path, uniform)
        write_json(update_path, update)
        self.config["online_cost_gate"] = {
            "uniform_ledger_path": str(uniform_path),
            "method_ledger_paths": {"update_risk": str(update_path)}, "check_sources": False,
        }
        write_json(self.config_path, self.config)
        result = run_g1_analysis(self.config_path, self.root / "training_mismatch_output")
        measured = result["cost"]["online_cost_gate"]["methods"][0]
        self.assertEqual(measured["identity_check"]["status"], "mismatch")
        self.assertIn("training_tokens", measured["identity_check"]["mismatched_identity_dimensions"])
        self.assertEqual(measured["cost_gate_status"], "identity_mismatch")

    def test_method_ledger_key_mismatch_fails_closed(self):
        uniform = add_run_identity(build_run_ledger(
            "u", "uniform_soft", "gpu_hour", execution_mode="online",
            controller_seconds=1.0, controller_cost_per_second=0.05,
            components={"revealed_judging_votes": 10.0},
        ))
        update = add_run_identity(build_run_ledger(
            "r", "sensitivity_only", "gpu_hour", execution_mode="online",
            controller_seconds=1.0, controller_cost_per_second=0.05,
            components={"revealed_judging_votes": 4.0, "gradient_sensitivity": 1.0},
            sensitivity_mode="projected",
        ))
        uniform_path, update_path = self.root / "uniform_key.json", self.root / "update_key.json"
        write_json(uniform_path, uniform)
        write_json(update_path, update)
        self.config["online_cost_gate"] = {
            "uniform_ledger_path": str(uniform_path),
            "method_ledger_paths": {"update_risk": str(update_path)}, "check_sources": False,
        }
        write_json(self.config_path, self.config)
        with self.assertRaisesRegex(ValueError, "ledger key update_risk.*sensitivity_only"):
            run_g1_analysis(self.config_path, self.root / "bad_method_key_output")

    def test_gpu_hour_units_fail_closed(self):
        votes = list(read_jsonl(self.votes))
        votes[0]["cost_unit"] = "cpu_hour"
        write_jsonl(self.votes, votes)
        with self.assertRaisesRegex(ValueError, "every vote.*gpu_hour"):
            run_g1_analysis(self.config_path, self.root / "bad_vote_unit_output")
        write_panel(self.votes, self.labels, {f"e{i}": i % 2 for i in range(10)})

        uniform = build_run_ledger(
            "u", "uniform_soft", "gpu_hour", execution_mode="online",
            controller_seconds=10.0, controller_cost_per_second=0.05,
            components={"revealed_judging_votes": 10.0},
        )
        update = build_run_ledger(
            "r", "update_risk", "cpu_hour", execution_mode="online",
            controller_seconds=10.0, controller_cost_per_second=0.05,
            components={"revealed_judging_votes": 4.0, "gradient_sensitivity": 2.0},
            sensitivity_mode="exact",
        )
        uniform_path, update_path = self.root / "uniform_ledger.json", self.root / "bad_unit_ledger.json"
        write_json(uniform_path, uniform)
        write_json(update_path, update)
        self.config["online_cost_gate"] = {
            "uniform_ledger_path": str(uniform_path),
            "method_ledger_paths": {"update_risk": str(update_path)},
            "check_sources": False,
        }
        write_json(self.config_path, self.config)
        with self.assertRaisesRegex(ValueError, "update_risk cost ledger requires cost_unit=gpu_hour"):
            run_g1_analysis(self.config_path, self.root / "bad_ledger_unit_output")

    def test_zero_total_error_skips_only_proxy_capture_figure(self):
        rows = list(read_jsonl(self.sensitivity))
        for row in rows:
            row["exact_norm"] = 0.0
        write_jsonl(self.sensitivity, rows)
        summary = read_json(self.sensitivity_summary)
        summary["records_sha256"] = sha256_file(self.sensitivity)
        write_json(self.sensitivity_summary, summary)
        uniform = build_run_ledger(
            "u", "uniform_soft", "gpu_hour", execution_mode="online",
            controller_seconds=10.0, controller_cost_per_second=0.05,
            components={"revealed_judging_votes": 10.0},
        )
        update = build_run_ledger(
            "r", "update_risk", "gpu_hour", execution_mode="online",
            controller_seconds=10.0, controller_cost_per_second=0.05,
            components={"revealed_judging_votes": 4.0, "gradient_sensitivity": 2.0},
            sensitivity_mode="exact",
        )
        uniform_path, update_path = self.root / "uniform_ledger.json", self.root / "update_ledger.json"
        write_json(uniform_path, uniform)
        write_json(update_path, update)
        self.config["online_cost_gate"] = {
            "uniform_ledger_path": str(uniform_path),
            "method_ledger_paths": {"update_risk": str(update_path)},
            "check_sources": False,
        }
        self.config["make_figures"] = True
        write_json(self.config_path, self.config)
        result = run_g1_analysis(self.config_path, self.root / "zero_error_output")
        self.assertTrue(all(
            row["top_decile_total_error_capture_rate"] is None
            for row in result["proxy"]["methods"].values() if row["status"] == "completed"
        ))
        self.assertEqual([Path(path).name for path in result["figures"]["files"]], [
            "g1_calibration.png", "g1_static_frontier.png",
        ])
        self.assertFalse((self.root / "zero_error_output/figures/g1_proxy_capture.png").exists())


if __name__ == "__main__":
    unittest.main()
