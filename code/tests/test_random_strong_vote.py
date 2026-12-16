import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from budgeted_pref import RANDOM_STRONG_VOTE_METHOD
from budgeted_pref.allocation import run_allocation
from budgeted_pref.allocation_action_audit import audit_offline_actions
from budgeted_pref.deployment_cost_model import fit_deployment_cost_model
from budgeted_pref.io_utils import read_json, read_jsonl, write_json, write_jsonl


def make_vote(pair, judge, index, cost=None):
    order = "AB" if index % 2 == 0 else "BA"
    choice = "A" if pair == "p1" or index % 2 == 0 else "B"
    displayed = choice if order == "AB" else ("B" if choice == "A" else "A")
    return {
        "vote_id": f"{pair}:{judge}:{index}", "pair_id": pair, "judge_id": judge,
        "sample_index": index, "order": order, "displayed_choice": displayed,
        "canonical_choice": choice, "raw_response": json.dumps({"answer": displayed}),
        "input_tokens": 10, "output_tokens": 2,
        "cost": cost if cost is not None else (
            1.0 + (int(pair[1:]) - 1) if judge == "strong" else 1.0
        ),
        "cost_unit": "gpu_hour",
    }


def independent_priority(seed, pair_id, vote_id):
    payload = f"sha256_random_strong_vote_v1\0{seed}\0{pair_id}\0{vote_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") / float(1 << 64)


class RandomStrongVoteTests(unittest.TestCase):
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

    def tearDown(self):
        self.tmp.cleanup()

    def config(self, seed=17):
        cost_model = self.root / "cost_model.json"
        calibration = self.root / "calibration_votes.jsonl"
        replay = list(read_jsonl(self.votes))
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
        fit_deployment_cost_model(calibration, cost_model)
        return {
            "method": RANDOM_STRONG_VOTE_METHOD, "budget": 20.0,
            "cost_unit": "gpu_hour", "cost_model_path": str(cost_model),
            "pairs_path": str(self.pairs),
            "votes_path": str(self.votes), "default_judge": "cheap",
            "strong_judge": "strong", "random_seed": seed,
            "judges": {
                "cheap": {"information_weight": 1.0},
                "strong": {"information_weight": 1.0},
            },
            "initial_votes_per_pair": 2, "selection_cost_per_action": 0.25,
            "allow_uncalibrated_for_smoke_test": True,
            "controller_cost_per_second": 0.01,
        }

    def run_case(self, name, seed=17, value=None):
        config_path = self.root / f"{name}.json"
        write_json(config_path, self.config(seed) if value is None else value)
        output = self.root / name
        summary = run_allocation(config_path, output)
        return config_path, output / "allocation_summary.json", output / "allocation_trace.jsonl", summary

    def allocation_rows(self, trace_path):
        return [row for row in read_jsonl(trace_path) if row["phase"] == "allocation"]

    def test_success_uses_stable_random_scores_and_adapted_summary(self):
        _, _, trace_path, summary = self.run_case("success")
        allocation = self.allocation_rows(trace_path)
        self.assertTrue(allocation)
        for row in allocation:
            expected = independent_priority(17, row["pair_id"], row["vote_id"])
            self.assertAlmostEqual(row["random_score"], expected)
            self.assertAlmostEqual(row["score"], expected)
            self.assertEqual(row["random_seed"], 17)
            self.assertEqual(row["sensitivity_basis"], "not_used")
            self.assertIsNone(row["sensitivity_value"])
            self.assertAlmostEqual(row["cost"], row["vote_cost"] + 0.25)
        metadata = summary["random_strong_vote_adapted"]
        self.assertEqual(metadata["baseline"], "adapted random strong-vote baseline")
        self.assertEqual(metadata["random_seed"], 17)
        self.assertFalse(metadata["uses_labels_or_sensitivities"])
        self.assertFalse(metadata["cost_optimized"])
        self.assertFalse(metadata["nonpositive_score_action_applies"])
        self.assertEqual(summary["cost_ledger"]["sensitivity_mode"], "none")
        self.assertLessEqual(summary["spent"], summary["budget"])

    def test_allocation_never_uses_cheap_and_preserves_ab_ba_order(self):
        _, _, trace_path, _ = self.run_case("strong_only")
        trace = list(read_jsonl(trace_path))
        initial = [row for row in trace if row["phase"] == "initial"]
        allocation = [row for row in trace if row["phase"] == "allocation"]
        self.assertEqual(len(initial), 6)
        self.assertTrue(all(row["judge_id"] == "cheap" for row in initial))
        self.assertTrue(all(row["judge_id"] == "strong" for row in allocation))
        for pair in self.pair_ids:
            orders = [row["order"] for row in allocation if row["pair_id"] == pair]
            self.assertEqual(orders, ["AB" if index % 2 == 0 else "BA" for index in range(len(orders))])

    def test_different_seeds_change_action_order(self):
        *_, first_trace, _ = self.run_case("seed_one", seed=1)
        *_, second_trace, _ = self.run_case("seed_two", seed=2)
        first = [(row["pair_id"], row["vote_id"]) for row in self.allocation_rows(first_trace)]
        second = [(row["pair_id"], row["vote_id"]) for row in self.allocation_rows(second_trace)]
        self.assertNotEqual(first, second)

    def test_same_seed_replays_identical_trace(self):
        *_, first_trace, _ = self.run_case("replay_one", seed=23)
        *_, second_trace, _ = self.run_case("replay_two", seed=23)
        self.assertEqual(list(read_jsonl(first_trace)), list(read_jsonl(second_trace)))

    def test_nonpositive_stop_policy_does_not_affect_random_baseline(self):
        continued = self.config(31)
        stopped = self.config(31)
        stopped["nonpositive_score_action"] = "stop"
        with patch("budgeted_pref.allocation.random_strong_vote_priority", return_value=0.0):
            *_, continued_trace, _ = self.run_case("zero_continue", value=continued)
            *_, stopped_trace, stopped_summary = self.run_case("zero_stop", value=stopped)
        self.assertEqual(list(read_jsonl(continued_trace)), list(read_jsonl(stopped_trace)))
        self.assertGreater(stopped_summary["revealed_vote_count"], 6)
        self.assertFalse(stopped_summary["random_strong_vote_adapted"]["nonpositive_score_action_applies"])

    def test_action_audit_recomputes_and_tampering_fails_closed(self):
        config, summary_path, trace_path, _ = self.run_case("audited", seed=41)
        report = audit_offline_actions(config, summary_path, trace_path)
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["method"], RANDOM_STRONG_VOTE_METHOD)
        self.assertGreater(report["allocation_action_count"], 0)
        original = list(read_jsonl(trace_path))
        target = next(index for index, row in enumerate(original) if row["phase"] == "allocation")
        modifications = {
            "random_score": lambda row: row.update(random_score=row["random_score"] + 0.01),
            "random_seed": lambda row: row.update(random_seed=row["random_seed"] + 1),
            "score": lambda row: row.update(score=row["score"] + 0.01),
            "vote_cost": lambda row: row.update(vote_cost=row["vote_cost"] + 0.1),
            "vote_id": lambda row: row.update(vote_id="not-a-real-vote"),
        }
        for field, modify in modifications.items():
            with self.subTest(field=field):
                tampered = copy.deepcopy(original)
                modify(tampered[target])
                path = self.root / f"random_tampered_{field}.jsonl"
                write_jsonl(path, tampered)
                with self.assertRaisesRegex(ValueError, "Offline action audit failed"):
                    audit_offline_actions(config, summary_path, path)
        summary = read_json(summary_path)
        summary["random_strong_vote_adapted"]["random_seed"] += 1
        write_json(summary_path, summary)
        with self.assertRaisesRegex(ValueError, "random_seed"):
            audit_offline_actions(config, summary_path, trace_path)

    def test_explicit_seed_and_nondefault_strong_judge_are_required(self):
        cases = []
        missing = self.config()
        del missing["random_seed"]
        cases.append(("missing_seed", missing))
        boolean = self.config(True)
        cases.append(("boolean_seed", boolean))
        default_strong = self.config()
        default_strong["strong_judge"] = "cheap"
        cases.append(("default_strong", default_strong))
        for name, value in cases:
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    self.run_case(name, value=value)


if __name__ == "__main__":
    unittest.main()
