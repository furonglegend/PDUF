from __future__ import annotations

import unittest

from budgeted_pref.cost_ledger import collection_costs
from budgeted_pref.io_utils import read_json, read_jsonl, sha256_file, write_json
from budgeted_pref.test512_confirmation import _paths as confirmation_paths
from budgeted_pref.test512_confirmation import _validate_collection
from budgeted_pref.test512_finalization import _archive_path, finalize_test512_repair
from budgeted_pref.test512_repair import merge_test512_repair, prepare_test512_repair
from tests.test_test512_repair import REQUEST, Test512RepairTests


class Test512FinalizationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = Test512RepairTests()
        self.fixture.setUp()
        self.root = self.fixture.root
        self.paths = self.fixture.paths
        original = read_json(self.paths["manifest"])
        generation = original["measured_total_gpu_hours"] - 0.1
        original.update({
            "measured_invalid_generation_gpu_hours": generation - original["measured_valid_generation_gpu_hours"],
            "measured_model_load_gpu_hours": 0.1,
            "measured_generation_gpu_hours": generation,
        })
        write_json(self.paths["manifest"], original)

    def tearDown(self):
        self.fixture.tearDown()

    def merge(self):
        prepare_test512_repair(self.root, REQUEST)
        self.fixture.run_repair()
        return merge_test512_repair(self.paths["policy"])

    def test_finalization_reconciles_costs_archives_prior_manifest_and_is_idempotent(self):
        initial = self.merge()
        initial_bytes = self.paths["final_manifest"].read_bytes()
        votes_sha256 = sha256_file(self.paths["final_votes"])
        protected_hashes = self.fixture.protected_hashes()
        final = finalize_test512_repair(self.paths["policy"])
        costs = collection_costs(final)
        self.assertAlmostEqual(costs["valid_generation"] + costs["invalid_generation"] + costs["model_loading"], costs["total"])
        self.assertEqual(final["measured_invalid_generation_gpu_hours"], read_json(self.paths["manifest"])["measured_invalid_generation_gpu_hours"])
        metadata = final["cost_finalization"]
        archive = _archive_path(self.paths, metadata["pre_finalization_manifest_sha256"])
        self.assertEqual(archive.read_bytes(), initial_bytes)
        self.assertNotEqual(initial, final)
        self.assertEqual(sha256_file(self.paths["final_votes"]), votes_sha256)
        self.assertEqual(self.fixture.protected_hashes(), protected_hashes)
        self.assertEqual(finalize_test512_repair(self.paths["policy"]), final)
        paths = confirmation_paths(self.root)
        pairs = list(read_jsonl(paths["test_pairs"]))
        evidence, _ = _validate_collection(paths, pairs)
        self.assertEqual(evidence["valid_vote_count"], 8192)

    def test_partial_derived_costs_fail_closed(self):
        self.merge()
        manifest = read_json(self.paths["final_manifest"])
        manifest["measured_invalid_generation_gpu_hours"] = 0.0
        write_json(self.paths["final_manifest"], manifest)
        with self.assertRaisesRegex(ValueError, "partial or unrecognized"):
            finalize_test512_repair(self.paths["policy"])

    def test_different_existing_archive_is_never_overwritten(self):
        self.merge()
        manifest_bytes = self.paths["final_manifest"].read_bytes()
        archive = _archive_path(self.paths, sha256_file(self.paths["final_manifest"]))
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(b"{}\n")
        with self.assertRaisesRegex(FileExistsError, "different archived"):
            finalize_test512_repair(self.paths["policy"])
        self.assertEqual(archive.read_bytes(), b"{}\n")
        self.assertEqual(self.paths["final_manifest"].read_bytes(), manifest_bytes)

    def test_final_vote_mutation_is_rejected_before_cost_finalization(self):
        self.merge()
        manifest_bytes = self.paths["final_manifest"].read_bytes()
        with self.paths["final_votes"].open("ab") as handle:
            handle.write(b"\n")
        with self.assertRaisesRegex(ValueError, "final vote bytes"):
            finalize_test512_repair(self.paths["policy"])
        self.assertEqual(self.paths["final_manifest"].read_bytes(), manifest_bytes)


if __name__ == "__main__":
    unittest.main()
