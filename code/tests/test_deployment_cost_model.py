import copy
import json
import tempfile
import unittest
from pathlib import Path

from budgeted_pref.allocation import run_allocation
from budgeted_pref.deployment_cost_model import (
    INFORMATION_WEIGHT_MODE,
    fit_deployment_cost_model,
    load_deployment_cost_model,
)
from budgeted_pref.io_utils import read_json, read_jsonl, sha256_file, write_json, write_jsonl


def make_vote(pair, judge, index, choice, cost=1.0, input_tokens=10):
    order = "AB" if index % 2 == 0 else "BA"
    displayed = choice if order == "AB" else ("B" if choice == "A" else "A")
    return {
        "vote_id": f"{pair}:{judge}:{index}", "pair_id": pair, "judge_id": judge,
        "sample_index": index, "order": order, "displayed_choice": displayed,
        "canonical_choice": choice, "raw_response": json.dumps({"answer": displayed}),
        "input_tokens": input_tokens, "output_tokens": 2,
        "cost": cost, "cost_unit": "gpu_hour",
    }


def write_pairs(path, pair_ids):
    write_jsonl(path, [
        {
            "pair_id": pair, "prompt": [{"role": "user", "content": pair}],
            "response_a": "a", "response_b": "b",
        }
        for pair in pair_ids
    ])


class DeploymentCostModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.pairs = self.root / "pairs.jsonl"
        self.votes = self.root / "votes.jsonl"
        self.calibration_votes = self.root / "calibration_votes.jsonl"
        self.cost_model = self.root / "cost_model.json"
        write_pairs(self.pairs, ("p1", "p2"))
        write_jsonl(self.votes, [
            make_vote(pair, judge, index, "A" if pair == "p1" or index % 2 == 0 else "B")
            for pair in ("p1", "p2") for judge in ("cheap", "strong")
            for index in range(8)
        ])
        write_jsonl(self.calibration_votes, [
            make_vote(f"c{index}", judge, sample, "A")
            for index in range(40) for judge in ("cheap", "strong")
            for sample in range(2)
        ])
        fit_deployment_cost_model(self.calibration_votes, self.cost_model)

    def tearDown(self):
        self.tmp.cleanup()

    def config(self, budget=6.0, initial=2):
        return {
            "method": "uncertainty", "budget": budget, "cost_unit": "gpu_hour",
            "pairs_path": str(self.pairs), "votes_path": str(self.votes),
            "cost_model_path": str(self.cost_model),
            "default_judge": "cheap",
            "judges": {
                "cheap": {"information_weight": 1.0},
                "strong": {"information_weight": 1.0},
            },
            "initial_votes_per_pair": initial,
            "allow_uncalibrated_for_smoke_test": True,
            "controller_cost_per_second": 0.01,
        }

    def run_config(self, name, value):
        path = self.root / f"{name}.json"
        write_json(path, value)
        return run_allocation(path, self.root / name)

    def test_frozen_model_uses_only_judge_and_input_tokens(self):
        model = load_deployment_cost_model(self.cost_model)
        estimate, bound = model.estimate_and_bound("cheap", 10)
        self.assertAlmostEqual(estimate, 1.0)
        self.assertAlmostEqual(bound, 1.0)
        self.assertEqual(model.payload["fit_split"], "calibration")
        self.assertFalse(model.payload["development_tuning_allowed"])
        self.assertEqual(model.payload["calibration_votes_sha256"], sha256_file(self.calibration_votes))
        self.assertEqual(model.payload["cost_bound_scope"], "single_action_marginal_only_not_full_run")
        self.assertFalse(model.payload["full_run_coverage_claimed"])
        with self.assertRaisesRegex(ValueError, "input_tokens"):
            model.estimate_and_bound("cheap", None)

    def test_calibration_logistic_slopes_freeze_relative_information_weights(self):
        votes_path = self.root / "calibration_votes.jsonl"
        labels_path = self.root / "labels.jsonl"
        pair_ids = tuple(f"c{index}" for index in range(40))
        labels = {pair: int(pair_index >= 20) for pair_index, pair in enumerate(pair_ids)}
        rows = []
        for pair_index, pair in enumerate(pair_ids):
            for judge in ("cheap", "strong"):
                choices = ["B", "B"] if pair_index < 20 else ["A", "A"]
                if judge == "strong" and pair_index % 4 == 0:
                    choices = [choices[0], "A" if choices[0] == "B" else "B"]
                for index, choice in enumerate(choices):
                    input_tokens = 10 + pair_index
                    unit_cost = 0.05 if judge == "cheap" else 0.1
                    rows.append(make_vote(
                        pair, judge, index, choice,
                        cost=0.5 + unit_cost * input_tokens,
                        input_tokens=input_tokens,
                    ))
        write_jsonl(votes_path, rows)
        write_jsonl(labels_path, [
            {"pair_id": pair, "human_label": labels[pair]} for pair in pair_ids
        ])
        payload = fit_deployment_cost_model(votes_path, self.cost_model, labels_path)
        information = payload["information_weights"]
        self.assertEqual(information["mode"], INFORMATION_WEIGHT_MODE)
        self.assertEqual(information["reference_judge"], "cheap")
        self.assertEqual(information["labels_sha256"], sha256_file(labels_path))
        self.assertTrue(information["frozen_before_development"])
        self.assertAlmostEqual(information["weights"]["cheap"], 1.0)
        self.assertNotAlmostEqual(information["weights"]["strong"], 1.0)
        loaded = load_deployment_cost_model(self.cost_model)
        self.assertEqual(
            loaded.calibrated_information_weights({"cheap", "strong"}),
            information["weights"],
        )
        calibrated = self.config(budget=20.0)
        calibrated["information_weight_mode"] = INFORMATION_WEIGHT_MODE
        calibrated["judges"] = {
            "cheap": {"information_weight": 99.0},
            "strong": {"information_weight": 88.0},
        }
        summary = self.run_config("frozen_weights", calibrated)
        self.assertEqual(summary["judge_information_weights"], information["weights"])
        equal = self.config(budget=20.0)
        equal["judges"] = {
            "cheap": {"information_weight": 2.0},
            "strong": {"information_weight": 3.0},
        }
        equal_summary = self.run_config("equal_weights", equal)
        self.assertEqual(equal_summary["information_weight_mode"], "equal")
        self.assertEqual(equal_summary["judge_information_weights"], {"cheap": 2.0, "strong": 3.0})

    def test_exact_conformal_order_statistic_and_empirical_coverage(self):
        path = self.root / "ordered80.jsonl"
        pair_ids = [f"ordered-{index:02d}" for index in range(80)]
        write_jsonl(path, [
            make_vote(pair, "cheap", 0, "A", input_tokens=0) for pair in pair_ids
        ])
        initial = fit_deployment_cost_model(path, self.root / "ordered80_initial.json")
        calibration_pairs = initial["judges"]["cheap"]["conformal"]["calibration_pair_ids"]
        self.assertEqual(len(calibration_pairs), 40)
        write_jsonl(path, [
            make_vote(
                pair, "cheap", 0, "A",
                cost=1.0 + calibration_pairs.index(pair) if pair in calibration_pairs else 1.0,
                input_tokens=0,
            )
            for pair in pair_ids
        ])
        payload = fit_deployment_cost_model(path, self.root / "ordered80.json")
        model = payload["judges"]["cheap"]
        conformal = model["conformal"]
        self.assertAlmostEqual(model["intercept"], 1.0)
        self.assertAlmostEqual(model["input_token_slope"], 0.0)
        self.assertEqual(conformal["calibration_size"], 40)
        self.assertEqual(conformal["quantile_index"], 39)
        self.assertAlmostEqual(model["cost_bound_padding"], 38.0)
        self.assertAlmostEqual(conformal["calibration_empirical_coverage"], 39 / 40)

    def test_small_panel_fails_closed_and_legacy_padding_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "k=2 exceeds n=1"):
            fit_deployment_cost_model(self.votes, self.root / "too_small.json")
        payload = read_json(self.cost_model)
        del payload["cost_bound_rule"]
        write_json(self.cost_model, payload)
        with self.assertRaisesRegex(ValueError, "grouped split-conformal"):
            load_deployment_cost_model(self.cost_model)

    def test_input_order_does_not_change_split_or_selected_attempt(self):
        first = read_json(self.cost_model)
        rows = list(read_jsonl(self.calibration_votes))
        write_jsonl(self.calibration_votes, reversed(rows))
        second = fit_deployment_cost_model(self.calibration_votes, self.root / "reordered.json")
        self.assertEqual(first["judges"], second["judges"])
        conformal = second["judges"]["cheap"]["conformal"]
        self.assertEqual(conformal["fit_pair_count"], 20)
        self.assertEqual(conformal["calibration_pair_count"], 20)
        self.assertEqual(len(conformal["selected_attempts"]), 20)
        self.assertEqual(
            {row["pair_id"] for row in conformal["selected_attempts"]},
            set(conformal["calibration_pair_ids"]),
        )
        self.assertTrue(conformal["fit_pair_ids_sha256"])
        self.assertTrue(conformal["calibration_pair_ids_sha256"])
        self.assertTrue(conformal["selected_attempts_sha256"])
        self.assertIsNone(
            set(conformal["fit_pair_ids"]).intersection(conformal["calibration_pair_ids"]) or None,
        )

    def test_hidden_realized_cost_does_not_change_candidates_or_scores(self):
        first = self.run_config("original", self.config(budget=6.5))
        original_trace = list(read_jsonl(self.root / "original/allocation_trace.jsonl"))
        changed_votes = self.root / "changed_votes.jsonl"
        rows = list(read_jsonl(self.votes))
        for row in rows:
            if row["sample_index"] >= 2:
                row["cost"] = 1.2
        write_jsonl(changed_votes, rows)
        changed = self.config(budget=6.5)
        changed["votes_path"] = str(changed_votes)
        second = self.run_config("changed", changed)
        changed_trace = list(read_jsonl(self.root / "changed/allocation_trace.jsonl"))
        projection = lambda row: (
            row["phase"], row["pair_id"], row["judge_id"], row["vote_id"],
            row["score"], row["cost_estimate"], row["cost_bound"],
        )
        self.assertEqual([projection(row) for row in original_trace], [projection(row) for row in changed_trace])
        self.assertNotEqual(first["spent"], second["spent"])
        self.assertTrue(all(abs(row["cost_estimate"] - 1.0) < 1e-12 for row in changed_trace))
        self.assertEqual(second["allocation_actions_by_judge"], {"cheap": 2, "strong": 0})

    def test_realized_overrun_preserves_trace_and_fails_closed(self):
        payload = read_json(self.cost_model)
        payload["judges"]["cheap"].update({
            "intercept": 1.0, "input_token_slope": 0.0, "cost_bound_padding": 0.0,
        })
        write_json(self.cost_model, payload)
        rows = [row for row in read_jsonl(self.votes) if row["judge_id"] == "cheap"]
        for row in rows:
            row["cost"] = 3.0
        write_jsonl(self.votes, rows)
        config = self.config(budget=2.5, initial=1)
        config["judges"] = {"cheap": {"information_weight": 1.0}}
        with self.assertRaisesRegex(RuntimeError, "failure trace and summary were preserved"):
            self.run_config("overrun", config)
        summary = read_json(self.root / "overrun/allocation_summary.json")
        trace = list(read_jsonl(self.root / "overrun/allocation_trace.jsonl"))
        revealed = list(read_jsonl(self.root / "overrun/revealed_votes.jsonl"))
        self.assertEqual(summary["status"], "failed_realized_budget_overrun")
        self.assertEqual(len(trace), 1)
        self.assertEqual(len(revealed), 1)
        self.assertEqual(trace[0]["cost_estimate"], 1.0)
        self.assertEqual(trace[0]["action_cost_bound"], 1.0)
        self.assertEqual(trace[0]["realized_vote_cost"], 3.0)
        self.assertEqual(summary["spent"], 3.0)
        self.assertGreater(summary["realized_budget_overrun"], 0.0)
        self.assertEqual(trace[0]["cost_model_sha256"], sha256_file(self.cost_model))

    def test_oracle_mode_is_explicit_offline_diagnostic(self):
        config = self.config(budget=4.0, initial=1)
        config["cost_mode"] = "oracle_next_vote"
        summary = self.run_config("oracle", config)
        self.assertEqual(summary["screening_role"], "offline_diagnostic_only")
        self.assertEqual(summary["cost_mode"], "oracle_next_vote")
        trace = list(read_jsonl(self.root / "oracle/allocation_trace.jsonl"))
        self.assertTrue(all(row["cost_estimate"] == row["realized_vote_cost"] for row in trace))
        default_config = self.config()
        del default_config["cost_model_path"]
        with self.assertRaisesRegex(ValueError, "cost_model_path"):
            self.run_config("missing_model", default_config)


if __name__ == "__main__":
    unittest.main()
