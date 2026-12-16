import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from budgeted_pref.active_dpo import load_normalized_projections
from budgeted_pref.allocation import run_allocation
from budgeted_pref.cost_ledger import ACTIVE_DPO_METHOD
from budgeted_pref.deployment_cost_model import fit_deployment_cost_model
from budgeted_pref.io_utils import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from budgeted_pref.matrix import build_matrix
from budgeted_pref.results import load_run_records


def make_vote(pair, judge, index, cost=1.0):
    order = "AB" if index % 2 == 0 else "BA"
    choice = "A" if pair == "p1" or index % 2 == 0 else "B"
    displayed = choice if order == "AB" else ("B" if choice == "A" else "A")
    return {
        "vote_id": f"{pair}:{judge}:{index}", "pair_id": pair, "judge_id": judge,
        "sample_index": index, "order": order, "displayed_choice": displayed,
        "canonical_choice": choice, "raw_response": json.dumps({"answer": displayed}),
        "input_tokens": 10, "output_tokens": 2, "cost": cost, "cost_unit": "gpu_hour",
    }


class ActiveDPOAdaptedTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.pairs = self.root / "pairs.jsonl"
        self.votes = self.root / "votes.jsonl"
        self.projections = self.root / "projections.jsonl"
        self.sensitivity_summary = self.root / "sensitivity_summary.json"
        self.write_inputs(("p1", "p2"), {"p1": [3.0, 0.0], "p2": [0.0, 1.0]})

    def tearDown(self):
        self.tmp.cleanup()

    def write_inputs(self, pair_ids, vectors):
        write_jsonl(self.pairs, [
            {"pair_id": pair, "prompt": [{"role": "user", "content": pair}],
             "response_a": "a", "response_b": "b"}
            for pair in pair_ids
        ])
        write_jsonl(self.votes, [
            make_vote(pair, judge, index, cost=2.0 if pair == "p2" and judge == "strong" else 1.0)
            for pair in pair_ids for judge in ("cheap", "strong") for index in range(8)
        ])
        write_jsonl(self.projections, [
            {"pair_id": pair, "mode": "projected", "projection": vectors[pair],
             "projection_dim": len(vectors[pair]), "projection_seed": 17}
            for pair in pair_ids
        ])
        write_json(self.sensitivity_summary, {
            "status": "completed", "mode": "projected", "cost_unit": "gpu_hour",
            "pairs_sha256": sha256_file(self.pairs), "records_sha256": sha256_file(self.projections),
            "projection_dim": 2, "projection_seed": 17,
            "measured_model_load_gpu_hours": 0.03,
            "measured_logit_gpu_hours": 0.0, "measured_gradient_gpu_hours": 0.02,
        })

    def config(self, budget=7.0):
        cost_model = self.root / "cost_model.json"
        calibration = self.root / "calibration_votes.jsonl"
        replay = list(read_jsonl(self.votes))
        costs = {
            judge: [row["cost"] for row in replay if row["judge_id"] == judge]
            for judge in ("cheap", "strong")
        }
        write_jsonl(calibration, [
            make_vote(
                f"c{index}", judge, 0,
                cost=costs[judge][index % len(costs[judge])],
            )
            for index in range(40) for judge in ("cheap", "strong")
        ])
        fit_deployment_cost_model(calibration, cost_model)
        return {
            "method": ACTIVE_DPO_METHOD, "budget": budget, "cost_unit": "gpu_hour",
            "cost_model_path": str(cost_model),
            "pairs_path": str(self.pairs), "votes_path": str(self.votes),
            "sensitivities_path": str(self.projections),
            "sensitivity_summary_path": str(self.sensitivity_summary),
            "projection_dim": 2, "projection_seed": 17, "active_dpo_lambda": 0.25,
            "strong_judge": "strong", "default_judge": "cheap",
            "judges": {"cheap": {"information_weight": 1.0}, "strong": {"information_weight": 1.0}},
            "initial_votes_per_pair": 2, "allow_uncalibrated_for_smoke_test": True,
            "controller_cost_per_second": 0.01, "selection_cost_per_action": 0.0,
        }

    def run_config(self, name, value):
        path = self.root / f"{name}.json"
        write_json(path, value)
        return run_allocation(path, self.root / name)

    def test_normalized_fixed_phi_rank_one_updates_and_costs(self):
        loaded = load_normalized_projections(self.projections, {"p1", "p2"}, 2, 17)
        np.testing.assert_allclose(loaded["p1"], [1.0, 0.0])
        np.testing.assert_allclose(loaded["p2"], [0.0, 1.0])
        # Budget 8 leaves room for both conservative strong-vote bounds.
        summary = self.run_config("orthogonal", self.config(budget=8.0))
        trace = list(read_jsonl(self.root / "orthogonal/allocation_trace.jsonl"))
        initial = [row for row in trace if row["phase"] == "initial"]
        allocation = [row for row in trace if row["phase"] == "allocation"]
        self.assertEqual(len(initial), 4)
        self.assertTrue(all(row["judge_id"] == "cheap" for row in initial))
        # Both initial scores are 2.0. Pair ID breaks the tie toward p2 even
        # though its strong vote costs twice as much: acquisition is not divided by cost.
        self.assertEqual([row["pair_id"] for row in allocation], ["p2", "p1"])
        self.assertTrue(all(row["judge_id"] == "strong" for row in allocation))
        self.assertEqual([row["score"] for row in allocation], [2.0, 2.0])
        self.assertEqual([row["v_update_count"] for row in allocation], [1, 2])
        self.assertTrue(all(row["active_dpo_lambda"] == 0.25 for row in allocation))
        self.assertEqual(summary["spent"], 7.0)
        self.assertLessEqual(summary["spent"], summary["budget"])
        metadata = summary["active_dpo_adapted"]
        self.assertFalse(metadata["official_activedpo_pair_selection"])
        self.assertEqual(metadata["v_update_count"], 2)
        self.assertIn("fixed for this round", metadata["phi"])
        self.assertIn("no action-cost division", metadata["acquisition"])
        ledger = summary["cost_ledger"]
        self.assertEqual(ledger["sensitivity_mode"], "projected")
        self.assertEqual(ledger["components"]["gradient_sensitivity"], 0.02)
        measurement = ledger["controller_measurement"]
        self.assertTrue(measurement["v_update_included_in_controller"])
        self.assertEqual(measurement["v_update_seconds"], metadata["v_update_seconds"])
        self.assertAlmostEqual(measurement["v_update_cost"], measurement["v_update_seconds"] * 0.01)
        self.assertLessEqual(measurement["v_update_cost"], measurement["cost"])

    def test_same_pair_can_be_selected_repeatedly_with_exact_scores(self):
        self.write_inputs(("solo",), {"solo": [2.0, 0.0]})
        summary = self.run_config("repeat", self.config(budget=5.0))
        allocation = [
            row for row in read_jsonl(self.root / "repeat/allocation_trace.jsonl")
            if row["phase"] == "allocation"
        ]
        self.assertEqual([row["pair_id"] for row in allocation], ["solo"] * 3)
        for row, previous_updates in zip(allocation, range(3)):
            self.assertAlmostEqual(row["score"], 1.0 / math.sqrt(0.25 + previous_updates))
        self.assertEqual(summary["active_dpo_adapted"]["v_update_count"], 3)
        self.assertEqual(summary["spent"], 5.0)

    def test_budget_allows_only_complete_affordable_strong_votes(self):
        self.write_inputs(("solo",), {"solo": [2.0, 0.0]})
        summary = self.run_config("partial_budget", self.config(budget=3.5))
        allocation = [
            row for row in read_jsonl(self.root / "partial_budget/allocation_trace.jsonl")
            if row["phase"] == "allocation"
        ]
        self.assertEqual(len(allocation), 1)
        self.assertEqual(allocation[0]["judge_id"], "strong")
        self.assertEqual(summary["spent"], 3.0)
        self.assertEqual(summary["remaining_budget"], 0.5)
        self.assertLessEqual(summary["spent"], summary["budget"])

    def test_projection_loader_rejects_exact_inconsistent_or_incomplete_rows(self):
        original = list(read_jsonl(self.projections))
        cases = {}
        exact = copy.deepcopy(original)
        for row in exact:
            row["mode"] = "exact"
        cases["exact_only"] = exact
        dimension = copy.deepcopy(original)
        dimension[0].update({"projection": [3.0, 0.0, 0.0], "projection_dim": 3})
        cases["dimension"] = dimension
        seed = copy.deepcopy(original)
        seed[1]["projection_seed"] = 18
        cases["seed"] = seed
        cases["missing_pair"] = copy.deepcopy(original[:-1])
        duplicate = copy.deepcopy(original)
        duplicate.append(copy.deepcopy(duplicate[0]))
        cases["duplicate_pair"] = duplicate
        zero = copy.deepcopy(original)
        zero[0]["projection"] = [0.0, 0.0]
        cases["zero_norm"] = zero
        for name, rows in cases.items():
            with self.subTest(case=name):
                path = self.root / f"bad_{name}.jsonl"
                write_jsonl(path, rows)
                with self.assertRaises(ValueError):
                    load_normalized_projections(path, {"p1", "p2"}, 2, 17)

    def test_allocation_rejects_invalid_lambda_default_strong_and_exact_summary(self):
        cases = []
        missing = self.config()
        del missing["active_dpo_lambda"]
        cases.append(("missing_lambda", missing))
        for name, value in (("zero_lambda", 0.0), ("negative_lambda", -1.0), ("boolean_lambda", True)):
            config = self.config()
            config["active_dpo_lambda"] = value
            cases.append((name, config))
        default_strong = self.config()
        default_strong["strong_judge"] = "cheap"
        cases.append(("default_strong", default_strong))
        for name, config in cases:
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    self.run_config(name, config)
        exact_summary = read_json(self.sensitivity_summary)
        exact_summary["mode"] = "exact"
        write_json(self.sensitivity_summary, exact_summary)
        with self.assertRaisesRegex(ValueError, "mode is incompatible"):
            self.run_config("exact_summary", self.config())

    def test_active_matrix_is_pending_and_lambda_is_result_identity(self):
        config = {
            "candidate_pool_id": "pool", "tasks": ["h"], "models": ["m"],
            "budgets": [{"id": "b", "value": 1.0, "unit": "gpu_hour"}], "seeds": [13],
            "methods": [ACTIVE_DPO_METHOD], "active_dpo_lambda": 0.25,
            "training_token_budget": 100,
        }
        path = self.root / "active_matrix_config.json"
        write_json(path, config)
        rows = build_matrix(path, self.root / "active_matrix")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["method"], ACTIVE_DPO_METHOD)
        self.assertEqual(rows[0]["status"], "pending")
        self.assertEqual(rows[0]["active_dpo_lambda"], 0.25)
        matrix_path = self.root / "active_matrix/experiment_matrix.jsonl"
        write_jsonl(self.root / "tampered_result.jsonl", [{
            "run_id": rows[0]["run_id"], "status": "pending", "active_dpo_lambda": 0.5,
        }])
        with self.assertRaisesRegex(ValueError, "changed planned field active_dpo_lambda"):
            load_run_records(self.root / "tampered_result.jsonl", matrix_path)
        del config["active_dpo_lambda"]
        write_json(path, config)
        with self.assertRaisesRegex(ValueError, "active_dpo_lambda"):
            build_matrix(path, self.root / "missing_lambda_matrix")


if __name__ == "__main__":
    unittest.main()
