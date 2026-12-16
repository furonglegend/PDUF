import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from budgeted_pref.io_utils import read_json, sha256_file
from budgeted_pref.soft_dpo import build_training_evidence, write_training_pair_manifests


class SoftDPOTrainingEvidenceTests(unittest.TestCase):
    def test_candidate_and_actual_epoch_order_hashes_are_distinct_and_auditable(self):
        candidates = ["p0", "p1", "p2"]
        orders = [["p2", "p0", "p1"], ["p1", "p2", "p0"]]
        evidence = build_training_evidence(candidates, orders, [12, 15])

        def pair_hash(pair_ids):
            payload = json.dumps(pair_ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            return hashlib.sha256(payload).hexdigest()

        self.assertEqual(evidence["candidate_pair_ids_sha256"], pair_hash(candidates))
        self.assertEqual(evidence["epoch_pair_order_sha256"], [pair_hash(order) for order in orders])
        self.assertEqual(evidence["training_response_tokens_per_epoch"], [12, 15])
        self.assertNotEqual(evidence["candidate_pair_ids_sha256"], evidence["epoch_pair_order_sha256"][0])
        self.assertNotEqual(evidence["epoch_pair_order_sha256"][0], evidence["epoch_pair_order_sha256"][1])
        self.assertNotEqual(
            evidence["candidate_pair_ids_sha256"],
            hashlib.sha256(b'{"pair_id":"p0","training_label":1}\n').hexdigest(),
        )

    def test_training_evidence_rejects_incomplete_epochs_and_token_mismatch(self):
        with self.assertRaisesRegex(ValueError, "complete candidate manifest"):
            build_training_evidence(["p0", "p1"], [["p0"]], [4])
        with self.assertRaisesRegex(ValueError, "lengths differ"):
            build_training_evidence(["p0"], [["p0"]], [4, 5])

    def test_pair_manifests_persist_actual_ids_orders_tokens_and_file_hashes(self):
        def pair_hash(pair_ids):
            payload = json.dumps(pair_ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            return hashlib.sha256(payload).hexdigest()

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            identity = {
                "run_id": "synthetic-run", "task": "h", "model": "m",
                "budget_id": "b", "seed": 13, "method": "uniform_soft",
            }
            references = write_training_pair_manifests(
                root, ["p0", "p1"], [["p1", "p0"], ["p0", "p1"]], [12, 15],
                run_identity=identity,
            )
            candidate = read_json(references["candidate_pair_manifest"]["path"])
            epochs = read_json(references["epoch_pair_order_manifest"]["path"])
            self.assertEqual(candidate["candidate_pair_ids"], ["p0", "p1"])
            self.assertEqual(candidate["run_id"], "synthetic-run")
            self.assertEqual(candidate["candidate_pair_ids_sha256"], pair_hash(["p0", "p1"]))
            self.assertEqual([row["pair_ids"] for row in epochs["epochs"]], [["p1", "p0"], ["p0", "p1"]])
            self.assertEqual(epochs["training_response_tokens_per_epoch"], [12, 15])
            for reference in references.values():
                self.assertEqual(reference["sha256"], sha256_file(reference["path"]))


if __name__ == "__main__":
    unittest.main()
