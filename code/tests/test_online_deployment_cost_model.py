import copy
import tempfile
import unittest
from pathlib import Path

from budgeted_pref.deployment_cost_model import ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE
from budgeted_pref.io_utils import read_json, read_jsonl, write_json, write_jsonl
from online_cost_fixtures import fit_fixture, make_online_cost_fixture, refresh_online_cost_manifest


class OnlineDeploymentCostModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fixture = make_online_cost_fixture(self.root)
        self.config = read_json(self.fixture["config_path"])
        self.snapshot = read_json(self.fixture["snapshot_path"])
        self.manifest = read_json(self.fixture["manifest_path"])
        self.raw_rows = list(read_jsonl(self.fixture["raw_votes_path"]))
        self.valid_rows = list(read_jsonl(self.fixture["valid_votes_path"]))

    def tearDown(self):
        self.tmp.cleanup()

    def reset_collection(self):
        write_json(self.fixture["config_path"], self.config)
        write_json(self.fixture["snapshot_path"], self.snapshot)
        write_json(self.fixture["manifest_path"], self.manifest)
        write_jsonl(self.fixture["raw_votes_path"], self.raw_rows)
        write_jsonl(self.fixture["valid_votes_path"], self.valid_rows)

    def test_all_raw_attempts_fit_cost_but_not_information_weights(self):
        original = fit_fixture(self.fixture, self.root / "original.json")
        self.assertEqual(original["schema_version"], 3)
        self.assertEqual(original["measurement_scope"], ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE)
        self.assertEqual(original["batch_size"], 1)
        self.assertTrue(original["cost_fit_includes_invalid_attempts"])
        self.assertEqual(original["raw_attempt_count"], 161)
        self.assertEqual(original["valid_attempt_count"], 160)
        self.assertEqual(original["invalid_attempt_count"], 1)
        self.assertEqual(original["information_pair_count"], 1024)
        self.assertEqual(original["attempts_by_judge"]["cheap"], {
            "attempt_count": 81, "valid_attempt_count": 80,
            "invalid_attempt_count": 1, "distinct_vote_count": 80,
        })
        self.assertAlmostEqual(original["information_weights"]["weights"]["cheap"], 1.0)
        self.assertNotAlmostEqual(original["information_weights"]["weights"]["strong"], 1.0)
        original_information = copy.deepcopy(original["information_weights"])
        original_cheap = original["judges"]["cheap"]

        changed_rows = copy.deepcopy(self.raw_rows)
        invalid = next(row for row in changed_rows if not row["valid"])
        invalid["cost"] *= 1.75
        invalid["batch_elapsed_seconds"] *= 1.75
        invalid["latency_seconds"] *= 1.75
        write_jsonl(self.fixture["raw_votes_path"], changed_rows)
        refresh_online_cost_manifest(self.fixture)
        changed = fit_fixture(self.fixture, self.root / "changed.json")

        invalid_pair = invalid["pair_id"]
        self.assertIn(invalid_pair, original_cheap["conformal"]["fit_pair_ids"])
        self.assertNotEqual(changed["judges"]["cheap"]["intercept"], original_cheap["intercept"])
        self.assertNotEqual(changed["judges"]["cheap"], original_cheap)
        self.assertEqual(changed["information_weights"], original_information)
        self.assertTrue(changed["information_weight_input_separated_from_cost"])

    def test_raw_row_order_and_retry_grouping_are_deterministic(self):
        original = fit_fixture(self.fixture, self.root / "ordered.json")
        write_jsonl(self.fixture["raw_votes_path"], reversed(self.raw_rows))
        refresh_online_cost_manifest(self.fixture)
        reordered = fit_fixture(self.fixture, self.root / "reordered.json")
        self.assertEqual(original["judges"], reordered["judges"])
        for judge in ("cheap", "strong"):
            conformal = original["judges"][judge]["conformal"]
            selected = conformal["selected_attempts"]
            self.assertEqual(len(selected), 20)
            self.assertEqual(len({row["pair_id"] for row in selected}), 20)
            self.assertTrue(all(
                row["pair_id"] in conformal["calibration_pair_ids"] for row in selected
            ))
        retry = next(row for row in self.raw_rows if not row["valid"])
        self.assertIn(
            retry["pair_id"], original["judges"]["cheap"]["conformal"]["fit_pair_ids"],
        )

    def test_collection_and_raw_attempt_mutations_fail_closed(self):
        cases = (
            "batch_size", "raw_hash", "signature", "snapshot", "valid_subset",
            "model_identity", "gpu_count", "cost_formula",
        )
        for case in cases:
            with self.subTest(case=case):
                self.reset_collection()
                refresh_manifest = False
                if case == "valid_subset":
                    valid_rows = copy.deepcopy(self.valid_rows)
                    valid_rows[0]["cost"] += 1.0
                    write_jsonl(self.fixture["valid_votes_path"], valid_rows)
                    refresh_online_cost_manifest(self.fixture)
                    pattern = "terminal valid subset"
                elif case == "batch_size":
                    config = copy.deepcopy(self.config)
                    config["batch_size"] = 2
                    write_json(self.fixture["config_path"], config)
                    pattern = "batch_size == 1"
                else:
                    rows = copy.deepcopy(self.raw_rows)
                    row = rows[0]
                    if case == "raw_hash":
                        row["cost"] += 1.0
                        pattern = "output hash mismatch"
                    elif case == "signature":
                        row["collection_signature"] = "0" * 64
                        refresh_manifest = True
                        pattern = "collection_signature"
                    elif case == "snapshot":
                        snapshot = copy.deepcopy(self.snapshot)
                        snapshot["seed"] += 1
                        write_json(self.fixture["snapshot_path"], snapshot)
                        pattern = "snapshot content"
                    elif case == "model_identity":
                        row["model"] = "different-model"
                        refresh_manifest = True
                        pattern = "identity mismatch"
                    elif case == "gpu_count":
                        row["gpu_count"] += 1
                        refresh_manifest = True
                        pattern = "identity mismatch"
                    elif case == "cost_formula":
                        row["cost"] *= 2.0
                        refresh_manifest = True
                        pattern = "cost does not equal"
                    write_jsonl(self.fixture["raw_votes_path"], rows)
                    if refresh_manifest:
                        refresh_online_cost_manifest(self.fixture)
                with self.assertRaisesRegex(ValueError, pattern):
                    fit_fixture(self.fixture, self.root / f"{case}.json")

    def test_information_weights_require_the_complete_1024_pair_panel(self):
        rows = list(read_jsonl(self.fixture["information_votes_path"]))
        removed_pair = rows[0]["pair_id"]
        write_jsonl(
            self.fixture["information_votes_path"],
            [row for row in rows if row["pair_id"] != removed_pair],
        )
        with self.assertRaisesRegex(ValueError, "complete calibration1024"):
            fit_fixture(self.fixture)


if __name__ == "__main__":
    unittest.main()
