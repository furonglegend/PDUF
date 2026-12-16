import json
import tempfile
import unittest
from pathlib import Path

from budgeted_pref.calibration import evaluate_calibrator_file, fit_calibrator_file, load_calibrators
from budgeted_pref.history_calibration import build_history_states, build_history_training_states
from budgeted_pref.io_utils import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from budgeted_pref.votes import load_votes


def write_panel(votes_path, labels_path, labels, depth=8):
    votes = []
    for pair_id, label in sorted(labels.items()):
        preferred = "A" if label else "B"
        for judge in ("cheap", "strong"):
            for sample_index in range(depth):
                order = "AB" if sample_index % 2 == 0 else "BA"
                correct = judge == "strong" or sample_index in {0, 2, 3, 4, 6, 7}
                canonical = preferred if correct else ("B" if preferred == "A" else "A")
                displayed = canonical if order == "AB" else ("B" if canonical == "A" else "A")
                votes.append({
                    "vote_id": f"{pair_id}:{judge}:{sample_index}",
                    "pair_id": pair_id, "judge_id": judge,
                    "sample_index": sample_index, "order": order,
                    "displayed_choice": displayed, "canonical_choice": canonical,
                    "raw_response": json.dumps({"answer": displayed}),
                    "cost": 0.1, "cost_unit": "gpu_hour",
                })
    write_jsonl(votes_path, votes)
    write_jsonl(labels_path, [
        {"pair_id": pair_id, "human_label": label} for pair_id, label in sorted(labels.items())
    ])


class HistoryAwareCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.train_votes = self.root / "train_votes.jsonl"
        self.train_labels = self.root / "train_labels.jsonl"
        self.eval_votes = self.root / "eval_votes.jsonl"
        self.eval_labels = self.root / "eval_labels.jsonl"
        self.calibrator_path = self.root / "history_calibrator.json"
        write_panel(self.train_votes, self.train_labels, {
            "t0": 0, "t1": 0, "t2": 0, "t3": 1, "t4": 1, "t5": 1,
        })
        write_panel(self.eval_votes, self.eval_labels, {"e0": 0, "e1": 0, "e2": 1, "e3": 1})
        self.fitted = fit_calibrator_file(
            self.train_votes, self.train_labels, self.calibrator_path,
            method="history_logistic", min_pairs=2,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def states(self, pair_id="t1"):
        votes = load_votes(self.train_votes)
        return {state["state_id"]: state for state in build_history_states(votes, pair_id)}

    def test_joint_histories_change_q_and_encode_missing_judges(self):
        self.assertEqual(self.fitted["schema_version"], 2)
        self.assertEqual(self.fitted["calibrator_type"], "history_aware_joint_logistic")
        self.assertEqual(self.fitted["training_pair_ids"], ["t0", "t1", "t2", "t3", "t4", "t5"])
        self.assertEqual(self.fitted["training_state_count"], 480)
        self.assertEqual(len(self.fitted["joint_model"]["covered_states"]), 80)
        construction = self.fitted["history_construction"]
        self.assertEqual(construction["training_state_count"], 80)
        self.assertEqual(construction["training_states_per_pair"], 80)
        self.assertEqual(len(construction["training_states"]), 80)
        self.assertFalse(construction["training_ab_ba_balanced"])
        self.assertEqual(construction["evaluation_state_count"], 9)
        self.assertEqual(len(construction["states"]), 9)
        self.assertTrue(construction["ab_ba_balanced"])
        self.assertEqual(construction["training_coverage_counts"], "cheap_and_strong_each_0_through_8_excluding_0_0")
        self.assertEqual(
            construction["pair_weighting"],
            "each_pair_total_sample_weight_equals_one",
        )
        self.assertEqual(len(self.fitted["history_construction_sha256"]), 64)
        self.assertEqual(len(self.fitted["training_states_sha256"]), 64)

        calibrators = load_calibrators(self.calibrator_path)
        self.assertIsNotNone(calibrators.joint_model)
        states = self.states()
        q_cheap_2 = calibrators.predict("t1", states["cheap_only_n2"]["votes"])
        q_cheap_4 = calibrators.predict("t1", states["cheap_only_n4"]["votes"])
        q_cheap_8 = calibrators.predict("t1", states["cheap_only_n8"]["votes"])
        q_strong_2 = calibrators.predict("t1", states["strong_only_n2"]["votes"])
        q_mixed_2 = calibrators.predict("t1", states["mixed_n2"]["votes"])
        self.assertNotAlmostEqual(q_cheap_2, q_cheap_4)
        # The 4/8-vote cheap histories have the same A fraction; only count features differ.
        self.assertNotAlmostEqual(q_cheap_4, q_cheap_8)
        self.assertNotAlmostEqual(q_strong_2, q_mixed_2)
        # t1 has human_label=0; the more reliable strong history lowers q.
        self.assertLess(q_strong_2, q_cheap_2)

        state, features = calibrators.joint_model.state_and_features("t1", states["cheap_only_n2"]["votes"])
        names = calibrators.joint_model.feature_names
        self.assertEqual(state["state_id"], "joint_c2_s0")
        self.assertEqual(features[names.index("cheap:present")], 1.0)
        self.assertEqual(features[names.index("cheap:missing")], 0.0)
        self.assertEqual(features[names.index("strong:present")], 0.0)
        self.assertEqual(features[names.index("strong:missing")], 1.0)
        self.assertEqual(features[names.index("strong:vote_count_over_8")], 0.0)

    def test_training_covers_all_reachable_states_with_real_unique_vote_ids(self):
        votes = [vote for vote in load_votes(self.train_votes) if vote["pair_id"] == "t1"]
        states = build_history_training_states(votes, "t1")
        expected = {
            (cheap, strong)
            for cheap in range(9)
            for strong in range(9)
            if cheap + strong > 0
        }
        keys = [
            (state["judge_vote_counts"]["cheap"], state["judge_vote_counts"]["strong"])
            for state in states
        ]
        self.assertEqual(len(states), 80)
        self.assertEqual(len(set(keys)), 80)
        self.assertEqual(set(keys), expected)

        source_vote_ids = {vote["vote_id"] for vote in votes}
        calibrators = load_calibrators(self.calibrator_path)
        for state in states:
            vote_ids = [vote["vote_id"] for vote in state["votes"]]
            self.assertEqual(len(vote_ids), len(set(vote_ids)))
            self.assertTrue(set(vote_ids) <= source_vote_ids)
            self.assertEqual(len(vote_ids), state["vote_count"])
            for judge, orders in state["selection"].items():
                for order, count in orders.items():
                    available = sorted(
                        [
                            vote for vote in votes
                            if vote["judge_id"] == judge and vote["order"] == order
                        ],
                        key=lambda vote: (vote["sample_index"], vote["vote_id"]),
                    )
                    selected = [
                        vote for vote in state["votes"]
                        if vote["judge_id"] == judge and vote["order"] == order
                    ]
                    self.assertEqual(selected, available[:count])
            self.assertTrue(0.0 <= calibrators.predict("t1", state["votes"]) <= 1.0)

        by_counts = {
            (state["judge_vote_counts"]["cheap"], state["judge_vote_counts"]["strong"]): state
            for state in states
        }
        for key in ((2, 1), (3, 0), (8, 7)):
            with self.subTest(reachable_boundary=key):
                state, _ = calibrators.joint_model.state_and_features("t1", by_counts[key]["votes"])
                self.assertEqual(
                    (state["judge_vote_counts"]["cheap"], state["judge_vote_counts"]["strong"]),
                    key,
                )

    def test_fixed_g1_evaluation_states_remain_nine_balanced_prefixes(self):
        states = build_history_states(load_votes(self.train_votes), "t1")
        expected = [
            ("cheap_only_n2", (2, 0)), ("cheap_only_n4", (4, 0)), ("cheap_only_n8", (8, 0)),
            ("strong_only_n2", (0, 2)), ("strong_only_n4", (0, 4)), ("strong_only_n8", (0, 8)),
            ("mixed_n2", (1, 1)), ("mixed_n4", (2, 2)), ("mixed_n8", (4, 4)),
        ]
        self.assertEqual(
            [
                (
                    state["state_id"],
                    (state["judge_vote_counts"]["cheap"], state["judge_vote_counts"]["strong"]),
                )
                for state in states
            ],
            expected,
        )
        for state in states:
            orders = [vote["order"] for vote in state["votes"]]
            self.assertEqual(orders.count("AB"), orders.count("BA"))

    def test_uncovered_deployment_history_fails_closed(self):
        calibrators = load_calibrators(self.calibrator_path)
        votes = [vote for vote in load_votes(self.train_votes) if vote["pair_id"] == "t1"]
        cheap = [vote for vote in votes if vote["judge_id"] == "cheap"]
        cheap_nine = cheap + cheap[:1]
        self.assertEqual(calibrators.predict("t1", []), 0.5)
        with self.assertRaisesRegex(ValueError, "not covered"):
            calibrators.joint_model.predict("t1", [])
        with self.assertRaisesRegex(ValueError, "not covered"):
            calibrators.predict("t1", cheap_nine)

        # Existing nine-state artifacts remain readable and retain their exact limits.
        legacy = read_json(self.calibrator_path)
        legacy["joint_model"]["covered_states"] = legacy["history_construction"]["states"]
        legacy_path = self.root / "legacy_nine_state_calibrator.json"
        write_json(legacy_path, legacy)
        legacy_calibrators = load_calibrators(legacy_path)
        self.assertEqual(len(legacy_calibrators.joint_model.coverage), 9)
        legacy_calibrators.predict("t1", self.states()["cheap_only_n2"]["votes"])
        with self.assertRaisesRegex(ValueError, "not covered"):
            legacy_calibrators.predict("t1", cheap[:3])
        legacy_evaluation = self.root / "legacy_nine_state_evaluation.json"
        with self.assertRaisesRegex(ValueError, "exact 80-state training coverage"):
            evaluate_calibrator_file(
                legacy_path, self.eval_votes, self.eval_labels, legacy_evaluation,
            )
        self.assertFalse(legacy_evaluation.exists())

    def test_disjoint_evaluation_has_overall_and_stratified_metrics_and_hashes(self):
        output = self.root / "evaluation.json"
        evaluated = evaluate_calibrator_file(
            self.calibrator_path, self.eval_votes, self.eval_labels, output, bins=5,
        )
        self.assertEqual(evaluated["schema_version"], 2)
        self.assertEqual(evaluated["training_pair_count"], 6)
        self.assertEqual(evaluated["evaluation_pair_count"], 4)
        self.assertEqual(evaluated["evaluation_state_count"], 36)
        self.assertTrue(evaluated["pair_ids_disjoint"])
        self.assertEqual(evaluated["pair_overlap_count"], 0)
        self.assertEqual(evaluated["calibrator_sha256"], sha256_file(self.calibrator_path))
        self.assertEqual(evaluated["fit_votes_sha256"], sha256_file(self.train_votes))
        self.assertEqual(evaluated["fit_labels_sha256"], sha256_file(self.train_labels))
        self.assertEqual(evaluated["evaluation_votes_sha256"], sha256_file(self.eval_votes))
        self.assertEqual(evaluated["evaluation_labels_sha256"], sha256_file(self.eval_labels))
        self.assertEqual(len(evaluated["evaluation_history_states_sha256"]), 64)
        metrics = evaluated["evaluation_metrics"]
        self.assertEqual(set(metrics), {"overall", "by_judge_combination", "by_vote_count"})
        self.assertEqual(metrics["overall"]["count"], 36)
        self.assertEqual(set(metrics["by_judge_combination"]), {"cheap", "strong", "cheap+strong"})
        self.assertTrue(all(report["count"] == 12 for report in metrics["by_judge_combination"].values()))
        self.assertEqual(set(metrics["by_vote_count"]), {"2", "4", "8"})
        self.assertTrue(all(report["count"] == 12 for report in metrics["by_vote_count"].values()))
        self.assertEqual(read_json(output), evaluated)

        overlap_labels = self.root / "overlap_labels.jsonl"
        write_jsonl(overlap_labels, [{"pair_id": "t0", "human_label": 0}, {"pair_id": "e2", "human_label": 1}])
        with self.assertRaisesRegex(ValueError, "disjoint.*overlap"):
            evaluate_calibrator_file(
                self.calibrator_path, self.eval_votes, overlap_labels, self.root / "overlap.json",
            )

    def test_full_coverage_evaluation_stratifies_and_bootstraps_by_pair(self):
        evaluated = evaluate_calibrator_file(
            self.calibrator_path, self.eval_votes, self.eval_labels,
            self.root / "full_coverage_evaluation.json", bins=5,
        )
        full = evaluated["full_coverage_evaluation"]
        self.assertEqual(full["pair_count"], 4)
        self.assertEqual(full["state_count"], 80)
        self.assertEqual(full["evaluation_observation_count"], 320)
        self.assertEqual(full["independence_unit"], "pair_id")
        self.assertIn("not independent samples", full["dependence_warning"])
        self.assertEqual(len(full["state_audit_sha256"]), 64)
        self.assertEqual(full["metrics"]["overall"]["history"]["count"], 320)
        self.assertEqual(full["metrics"]["overall"]["identity"]["count"], 320)

        expected_keys = {
            f"cheap={cheap},strong={strong}"
            for cheap in range(9)
            for strong in range(9)
            if cheap + strong > 0
        }
        strata = full["metrics"]["by_judge_vote_counts"]
        self.assertEqual(set(strata), expected_keys)
        for key in ("cheap=2,strong=1", "cheap=3,strong=0", "cheap=8,strong=7"):
            self.assertEqual(strata[key]["pair_count"], 4)
            self.assertEqual(strata[key]["history"]["count"], 4)
            self.assertEqual(strata[key]["identity"]["count"], 4)
        worst = sorted(
            strata.values(), key=lambda row: (-row["history"]["brier"], row["state_id"]),
        )[0]
        self.assertEqual(full["metrics"]["worst_state"], worst)

        bootstrap = full["paired_bootstrap"]
        self.assertEqual(bootstrap["method"], "pair_level_percentile_bootstrap")
        self.assertEqual(bootstrap["independence_unit"], "pair_id")
        self.assertEqual(bootstrap["pair_count"], 4)
        self.assertEqual(bootstrap["state_count_per_pair"], 80)
        self.assertEqual(bootstrap["resample_count"], 2000)
        self.assertEqual(bootstrap["confidence_level"], 0.95)
        self.assertLessEqual(bootstrap["ci_lower"], bootstrap["ci_upper"])
        pair_rows = bootstrap["pair_differences"]
        self.assertEqual([row["pair_id"] for row in pair_rows], ["e0", "e1", "e2", "e3"])

        labels = {row["pair_id"]: row["human_label"] for row in read_jsonl(self.eval_labels)}
        votes = load_votes(self.eval_votes)
        model = load_calibrators(self.calibrator_path).joint_model
        expected_differences = []
        for pair_id in sorted(labels):
            states = build_history_training_states(votes, pair_id)
            history_brier = []
            identity_brier = []
            for state in states:
                target = labels[pair_id]
                history_q = model.predict(pair_id, state["votes"])
                identity_q = sum(
                    vote["canonical_choice"] == "A" for vote in state["votes"]
                ) / len(state["votes"])
                history_brier.append((history_q - target) ** 2)
                identity_brier.append((identity_q - target) ** 2)
            expected_differences.append(
                sum(history_brier) / 80 - sum(identity_brier) / 80
            )
        for row, expected in zip(pair_rows, expected_differences):
            self.assertAlmostEqual(row["brier_difference_history_minus_identity"], expected)
        self.assertAlmostEqual(bootstrap["observed_mean_difference"], sum(expected_differences) / 4)
        self.assertAlmostEqual(
            full["metrics"]["overall"]["mean_brier_difference_history_minus_identity"],
            bootstrap["observed_mean_difference"],
        )

        repeated = evaluate_calibrator_file(
            self.calibrator_path, self.eval_votes, self.eval_labels,
            self.root / "full_coverage_evaluation_repeated.json", bins=5,
        )
        self.assertEqual(repeated["full_coverage_evaluation"], full)

        incomplete_votes = list(read_jsonl(self.eval_votes))
        incomplete_votes.pop()
        incomplete_path = self.root / "incomplete_eval_votes.jsonl"
        write_jsonl(incomplete_path, incomplete_votes)
        incomplete_output = self.root / "incomplete_full_coverage_evaluation.json"
        with self.assertRaisesRegex(ValueError, "complete|8 votes"):
            evaluate_calibrator_file(
                self.calibrator_path, incomplete_path, self.eval_labels, incomplete_output,
            )
        self.assertFalse(incomplete_output.exists())

    def test_state_hash_is_reproducible_and_sensitive_to_vote_changes(self):
        second_path = self.root / "second_calibrator.json"
        second = fit_calibrator_file(
            self.train_votes, self.train_labels, second_path,
            method="history_logistic", min_pairs=2,
        )
        self.assertEqual(second["training_states_sha256"], self.fitted["training_states_sha256"])
        self.assertEqual(second["history_construction_sha256"], self.fitted["history_construction_sha256"])
        self.assertEqual(second["joint_model"]["weights"], self.fitted["joint_model"]["weights"])

        changed_votes = list(read_jsonl(self.train_votes))
        vote = changed_votes[0]
        vote["canonical_choice"] = "B" if vote["canonical_choice"] == "A" else "A"
        vote["displayed_choice"] = vote["canonical_choice"] if vote["order"] == "AB" else (
            "B" if vote["canonical_choice"] == "A" else "A"
        )
        vote["raw_response"] = json.dumps({"answer": vote["displayed_choice"]})
        write_jsonl(self.train_votes, changed_votes)
        changed = fit_calibrator_file(
            self.train_votes, self.train_labels, self.root / "changed_calibrator.json",
            method="history_logistic", min_pairs=2,
        )
        self.assertNotEqual(changed["votes_sha256"], self.fitted["votes_sha256"])
        self.assertNotEqual(changed["training_states_sha256"], self.fitted["training_states_sha256"])

    def test_insufficient_panel_is_not_augmented_and_evaluation_subset_does_not_limit_coverage(self):
        small_votes = self.root / "small_votes.jsonl"
        small_labels = self.root / "small_labels.jsonl"
        write_panel(small_votes, small_labels, {"s0": 0, "s1": 1}, depth=2)
        for vote_counts in ((2, 4, 8), (2,)):
            with self.subTest(history_vote_counts=vote_counts):
                output = self.root / f"missing_states_{len(vote_counts)}.json"
                with self.assertRaisesRegex(ValueError, "at least 8 votes.*not fabricated"):
                    fit_calibrator_file(
                        small_votes, small_labels, output,
                        method="history_logistic", min_pairs=2, history_vote_counts=vote_counts,
                    )
                self.assertFalse(output.exists())

        limited_path = self.root / "limited_calibrator.json"
        limited = fit_calibrator_file(
            self.train_votes, self.train_labels, limited_path,
            method="history_logistic", min_pairs=2, history_vote_counts=[2],
        )
        self.assertEqual(limited["history_construction"]["vote_counts"], [2])
        self.assertEqual(limited["history_construction"]["evaluation_state_count"], 3)
        self.assertEqual(limited["training_state_count"], 480)
        self.assertEqual(len(limited["joint_model"]["covered_states"]), 80)
        votes = load_votes(self.train_votes)
        loaded = load_calibrators(limited_path)
        full_votes = [vote for vote in votes if vote["pair_id"] == "t1"]
        loaded.predict("t1", full_votes)
        evaluated = evaluate_calibrator_file(
            limited_path, self.eval_votes, self.eval_labels, self.root / "limited_evaluation.json",
        )
        self.assertEqual(evaluated["evaluation_state_count"], 12)


if __name__ == "__main__":
    unittest.main()
