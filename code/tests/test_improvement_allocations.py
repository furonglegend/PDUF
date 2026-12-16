import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from budgeted_pref import (
    POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD,
    RANDOM_STRONG_CAP2_METHOD, RANDOM_STRONG_VOTE_METHOD,
    STRONG_POSTERIOR_UPDATE_RISK_METHOD, STRONG_STATIC_UPDATE_RISK_METHOD,
)
from budgeted_pref.allocation import run_allocation
from budgeted_pref.allocation_action_audit import audit_offline_actions
from budgeted_pref.deployment_cost_model import fit_deployment_cost_model
from budgeted_pref.io_utils import read_json, read_jsonl, write_json, write_jsonl
from test_random_strong_vote import independent_priority, make_vote


class ImprovementAllocationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.pairs = self.root / "pairs.jsonl"
        self.votes = self.root / "votes.jsonl"
        self.pair_ids = ("p1", "p2", "p3")
        write_jsonl(self.pairs, [
            {
                "pair_id": pair, "prompt": [{"role": "user", "content": pair}],
                "response_a": "a", "response_b": "b",
            }
            for pair in self.pair_ids
        ])
        write_jsonl(self.votes, [
            make_vote(pair, judge, index)
            for pair in self.pair_ids for judge in ("cheap", "strong") for index in range(8)
        ])
        replay = list(read_jsonl(self.votes))
        calibration = self.root / "calibration_votes.jsonl"
        costs = {
            judge: [row["cost"] for row in replay if row["judge_id"] == judge]
            for judge in ("cheap", "strong")
        }
        write_jsonl(calibration, [
            make_vote(
                f"c{index}", judge, 0, cost=costs[judge][index % len(costs[judge])],
            )
            for index in range(40) for judge in ("cheap", "strong")
        ])
        self.cost_model = self.root / "cost_model.json"
        fit_deployment_cost_model(calibration, self.cost_model)
        self.sensitivities = self.root / "sensitivities.jsonl"
        self.sensitivity_values = {"p1": 0.5, "p2": 0.75, "p3": 1.25}
        write_jsonl(self.sensitivities, [
            {
                "pair_id": pair, "sensitivity": sensitivity, "mode": "exact",
                "exact_norm": sensitivity,
            }
            for pair, sensitivity in self.sensitivity_values.items()
        ])
        self.sensitivity_summary = self.root / "sensitivity_summary.json"
        from budgeted_pref.io_utils import sha256_file
        write_json(self.sensitivity_summary, {
            "status": "completed", "mode": "exact",
            "pairs_sha256": sha256_file(self.pairs),
            "records_sha256": sha256_file(self.sensitivities),
            "cost_unit": "gpu_hour",
            "measured_model_load_gpu_hours": 0.0,
            "measured_logit_gpu_hours": 0.0,
            "measured_gradient_gpu_hours": 0.01,
        })

    def tearDown(self):
        self.tmp.cleanup()

    def config(self, method, budget=100.0):
        return {
            "method": method, "budget": budget,
            "cost_unit": "gpu_hour", "cost_model_path": str(self.cost_model),
            "pairs_path": str(self.pairs), "votes_path": str(self.votes),
            "default_judge": "cheap", "strong_judge": "strong", "random_seed": 13,
            "judges": {
                "cheap": {"information_weight": 1.0},
                "strong": {"information_weight": 1.0},
            },
            "initial_votes_per_pair": 2, "selection_cost_per_action": 0.25,
            "allow_uncalibrated_for_smoke_test": True,
            "controller_cost_per_second": 0.01,
            "sensitivities_path": str(self.sensitivities),
            "sensitivity_summary_path": str(self.sensitivity_summary),
            "screening_role": (
                "offline_diagnostic_only" if method == STRONG_STATIC_UPDATE_RISK_METHOD
                else "primary_development_screening"
            ),
        }

    def run_case(self, name, method, value=None):
        config_path = self.root / f"{name}.json"
        write_json(config_path, self.config(method) if value is None else value)
        output = self.root / name
        summary = run_allocation(config_path, output)
        return config_path, output / "allocation_summary.json", output / "allocation_trace.jsonl", summary

    def allocation_rows(self, trace_path):
        return [row for row in read_jsonl(trace_path) if row["phase"] == "allocation"]

    def test_posterior_and_static_formulas_are_strong_only_and_audited(self):
        for method in (STRONG_POSTERIOR_UPDATE_RISK_METHOD, STRONG_STATIC_UPDATE_RISK_METHOD):
            with self.subTest(method=method):
                config, summary_path, trace_path, summary = self.run_case(method, method)
                trace = list(read_jsonl(trace_path))
                initial = [row for row in trace if row["phase"] == "initial"]
                allocation = [row for row in trace if row["phase"] == "allocation"]
                self.assertEqual(len(initial), 6)
                self.assertTrue(all(row["judge_id"] == "cheap" for row in initial))
                self.assertTrue(allocation)
                self.assertTrue(all(row["judge_id"] == "strong" for row in allocation))
                self.assertEqual(summary["screening_role"], read_json(config)["screening_role"])
                for row in allocation:
                    q = row["q_before"]
                    sensitivity = self.sensitivity_values[row["pair_id"]]
                    static_absolute = sensitivity ** 2 * q * (1.0 - q)
                    n = row["beta_a"] + row["beta_b"]
                    expected_absolute = (
                        static_absolute / (n + 1.0) ** 2
                        if method == STRONG_POSTERIOR_UPDATE_RISK_METHOD else static_absolute
                    )
                    self.assertAlmostEqual(row["expected_absolute_reduction"], expected_absolute)
                    self.assertAlmostEqual(
                        row["reduction_per_cost"],
                        expected_absolute / row["estimated_action_cost"],
                    )
                    self.assertAlmostEqual(row["score"], row["reduction_per_cost"])
                    self.assertEqual(row["judge_information_weight"], 1.0)
                    self.assertIsNone(row["random_seed"])
                audit = audit_offline_actions(config, summary_path, trace_path)
                self.assertEqual(audit["status"], "passed")

    def test_cap2_reuses_random_order_and_stops_after_two_per_pair(self):
        *_, random_trace, _ = self.run_case("random", RANDOM_STRONG_VOTE_METHOD)
        cap_config_path, cap_summary_path, cap_trace, cap_summary = self.run_case(
            "cap2", RANDOM_STRONG_CAP2_METHOD,
        )
        random_rows = self.allocation_rows(random_trace)
        cap_rows = self.allocation_rows(cap_trace)
        counts = Counter()
        expected = []
        for row in random_rows:
            if counts[row["pair_id"]] < 2:
                expected.append((row["pair_id"], row["vote_id"], row["order"], row["random_score"]))
                counts[row["pair_id"]] += 1
        actual = [
            (row["pair_id"], row["vote_id"], row["order"], row["random_score"])
            for row in cap_rows
        ]
        self.assertEqual(actual, expected)
        self.assertEqual(counts, Counter({pair: 2 for pair in self.pair_ids}))
        self.assertEqual(len(cap_rows), 6)
        for row in cap_rows:
            self.assertEqual(
                row["random_score"], independent_priority(13, row["pair_id"], row["vote_id"]),
            )
        self.assertEqual(
            cap_summary["random_strong_cap2_adapted"]["max_allocation_strong_votes_per_pair"], 2,
        )
        self.assertEqual(
            audit_offline_actions(cap_config_path, cap_summary_path, cap_trace)["status"], "passed",
        )

    def test_cap2_ignores_nonpositive_stop_and_rejects_third_vote_in_audit(self):
        continued = self.config(RANDOM_STRONG_CAP2_METHOD)
        stopped = self.config(RANDOM_STRONG_CAP2_METHOD)
        stopped["nonpositive_score_action"] = "stop"
        with patch("budgeted_pref.allocation.random_strong_vote_priority", return_value=0.0):
            *_, continued_trace, _ = self.run_case(
                "cap2_continue", RANDOM_STRONG_CAP2_METHOD, continued,
            )
            config_path, summary_path, stopped_trace, _ = self.run_case(
                "cap2_stop", RANDOM_STRONG_CAP2_METHOD, stopped,
            )
        continued_rows = list(read_jsonl(continued_trace))
        stopped_rows = list(read_jsonl(stopped_trace))
        self.assertEqual(continued_rows, stopped_rows)
        self.assertEqual(len(self.allocation_rows(stopped_trace)), 6)
        with patch("budgeted_pref.allocation_action_audit._random_priority", return_value=0.0):
            self.assertEqual(audit_offline_actions(config_path, summary_path, stopped_trace)["status"], "passed")

            # At the last step, redirect the action to a pair that already has
            # two strong votes. Its real third vote is valid, but cap-ineligible.
            tampered = stopped_rows[:-1]
            counts = Counter(
                row["pair_id"] for row in tampered if row["phase"] == "allocation"
            )
            target_pair = next(pair for pair in self.pair_ids if counts[pair] == 2)
            reselected = dict(stopped_rows[-1])
            reselected.update({
                "pair_id": target_pair, "vote_id": f"{target_pair}:strong:2", "order": "AB",
            })
            tampered.append(reselected)
            tampered_path = self.root / "cap2_tampered.jsonl"
            write_jsonl(tampered_path, tampered)
            with self.assertRaisesRegex(ValueError, "field pair_id"):
                audit_offline_actions(config_path, summary_path, tampered_path)

    def test_hybrid_finishes_all_first_votes_before_hashed_second_votes(self):
        config_path, summary_path, trace_path, summary = self.run_case(
            "hybrid", POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD,
        )
        rows = self.allocation_rows(trace_path)
        self.assertEqual(len(rows), 6)
        self.assertEqual(Counter(row["pair_id"] for row in rows), Counter({pair: 2 for pair in self.pair_ids}))
        first, second = rows[:3], rows[3:]
        self.assertEqual({row["pair_id"] for row in first}, set(self.pair_ids))
        self.assertTrue(all(row["vote_id"].endswith(":strong:0") for row in first))
        for row in first:
            expected_absolute = (
                self.sensitivity_values[row["pair_id"]] ** 2
                * row["q_before"] * (1.0 - row["q_before"])
                / (row["beta_a"] + row["beta_b"] + 1.0) ** 2
            )
            self.assertAlmostEqual(row["expected_absolute_reduction"], expected_absolute)
            self.assertAlmostEqual(row["score"], expected_absolute / row["estimated_action_cost"])
            self.assertIsNone(row["random_score"])
            self.assertEqual(row["random_seed"], 13)

        expected_second_pairs = sorted(
            self.pair_ids,
            key=lambda pair: (independent_priority(13, pair, f"{pair}:strong:1"), pair),
            reverse=True,
        )
        self.assertEqual([row["pair_id"] for row in second], expected_second_pairs)
        for row in second:
            self.assertEqual(row["vote_id"], f"{row['pair_id']}:strong:1")
            self.assertEqual(row["order"], "BA")
            self.assertEqual(row["random_seed"], 13)
            self.assertEqual(
                row["random_score"], independent_priority(13, row["pair_id"], row["vote_id"]),
            )
            self.assertEqual(row["score"], row["random_score"])
            self.assertIsNone(row["expected_absolute_reduction"])
            self.assertIsNone(row["reduction_per_cost"])
        metadata = summary["posterior_first_random_second_cap2_adapted"]
        self.assertEqual(metadata["max_allocation_strong_votes_per_pair"], 2)
        self.assertEqual(metadata["random_seed"], 13)
        self.assertIsNone(summary["random_strong_vote_adapted"])
        self.assertIsNone(summary["random_strong_cap2_adapted"])
        self.assertIsNone(summary["strong_update_risk_proxy"])
        self.assertEqual(audit_offline_actions(config_path, summary_path, trace_path)["status"], "passed")

        tampered = list(read_jsonl(trace_path))
        target_pair = tampered[-2]["pair_id"]
        tampered[-1].update({
            "pair_id": target_pair, "vote_id": f"{target_pair}:strong:2", "order": "AB",
        })
        tampered_path = self.root / "hybrid_third_vote.jsonl"
        write_jsonl(tampered_path, tampered)
        with self.assertRaisesRegex(ValueError, "hybrid_action|field pair_id"):
            audit_offline_actions(config_path, summary_path, tampered_path)

    def test_hybrid_enters_second_stage_only_when_remaining_first_vote_is_unaffordable(self):
        votes = list(read_jsonl(self.votes))
        expensive_first = next(
            row for row in votes if row["vote_id"] == "p1:strong:0"
        )
        expensive_first["input_tokens"] = 20
        write_jsonl(self.votes, votes)
        *_, high_trace, _ = self.run_case(
            "hybrid_high_budget", POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD,
        )
        high_rows = self.allocation_rows(high_trace)
        self.assertEqual([row["pair_id"] for row in high_rows[:3]], ["p3", "p2", "p1"])
        second = max(
            (row for row in high_rows[3:] if row["pair_id"] in {"p2", "p3"}),
            key=lambda row: (row["random_score"], row["pair_id"]),
        )
        remaining_after_two = second["action_cost_bound"]
        budget = high_rows[1]["cumulative_cost"] + remaining_after_two
        self.assertGreater(
            high_rows[1]["cumulative_cost"] + high_rows[2]["action_cost_bound"], budget,
        )
        constrained = self.config(POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD, budget=budget)
        config_path, summary_path, trace_path, _ = self.run_case(
            "hybrid_budget_boundary", POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD, constrained,
        )
        rows = self.allocation_rows(trace_path)
        self.assertEqual(len(rows), 3)
        self.assertEqual(
            [(row["pair_id"], row["vote_id"]) for row in rows[:2]],
            [(row["pair_id"], row["vote_id"]) for row in high_rows[:2]],
        )
        self.assertEqual((rows[2]["pair_id"], rows[2]["vote_id"]), (second["pair_id"], second["vote_id"]))
        self.assertIsNotNone(rows[2]["random_score"])
        self.assertEqual(audit_offline_actions(config_path, summary_path, trace_path)["status"], "passed")

    def test_hybrid_zero_risk_still_runs_both_stages_under_stop_policy(self):
        continued = self.config(POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD)
        stopped = self.config(POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD)
        stopped["nonpositive_score_action"] = "stop"
        with patch("budgeted_pref.allocation.risk_reduction_per_cost", return_value=(0.0, 0.0)):
            *_, continued_trace, _ = self.run_case(
                "hybrid_continue", POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD, continued,
            )
            config_path, summary_path, stopped_trace, _ = self.run_case(
                "hybrid_stop", POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD, stopped,
            )
        self.assertEqual(list(read_jsonl(continued_trace)), list(read_jsonl(stopped_trace)))
        self.assertEqual(len(self.allocation_rows(stopped_trace)), 6)
        with patch("budgeted_pref.allocation_action_audit.risk_reduction_per_cost", return_value=(0.0, 0.0)):
            self.assertEqual(audit_offline_actions(config_path, summary_path, stopped_trace)["status"], "passed")

    def test_improvement2_rejects_non13_seed_in_allocator_and_action_audit(self):
        for method in (
            POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD,
            RANDOM_STRONG_CAP2_METHOD,
            RANDOM_STRONG_VOTE_METHOD,
        ):
            with self.subTest(method=method, entry="allocator"):
                config = self.config(method)
                config["experiment_id"] = "development512_improvement2"
                config["random_seed"] = 12
                config_path = self.root / f"non13_{method}.json"
                write_json(config_path, config)
                with self.assertRaisesRegex(ValueError, "requires random_seed=13"):
                    run_allocation(config_path, self.root / f"non13_{method}")

        config = self.config(POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD)
        config["experiment_id"] = "development512_improvement2"
        config_path, summary_path, trace_path, _ = self.run_case(
            "improvement2_seed13", POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD, config,
        )
        self.assertEqual(audit_offline_actions(config_path, summary_path, trace_path)["status"], "passed")
        tampered = read_json(config_path)
        tampered["random_seed"] = 12
        write_json(config_path, tampered)
        with self.assertRaisesRegex(ValueError, "action audit requires random_seed=13"):
            audit_offline_actions(config_path, summary_path, trace_path)


if __name__ == "__main__":
    unittest.main()
