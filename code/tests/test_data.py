import json
import tempfile
import unittest
from pathlib import Path

from budgeted_pref.data import audit_pairs, canonicalize_pair, split_legacy_conversation
from budgeted_pref.io_utils import write_jsonl


class DataTests(unittest.TestCase):
    def test_legacy_pair_and_prompt_mismatch(self):
        row = {"chosen": "Human: question\n\nAssistant: yes", "rejected": "Human: question\n\nAssistant: no"}
        pair = canonicalize_pair(row)
        self.assertEqual(pair["response_a"], "yes")
        self.assertEqual(pair["response_b"], "no")
        bad = dict(row, rejected="Human: other\n\nAssistant: no")
        with self.assertRaisesRegex(ValueError, "prompts differ"):
            canonicalize_pair(bad)

    def test_legacy_parser_rejects_unmarked_prefix(self):
        with self.assertRaises(ValueError):
            split_legacy_conversation("preamble Human: question")

    def test_structured_messages(self):
        prompt = [{"role": "user", "content": "question"}]
        pair = canonicalize_pair({"pair_id": "x", "prompt": prompt, "response_a": "a", "response_b": "b"})
        self.assertEqual(pair["pair_id"], "x")

    def test_audit_writes_hashed_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.jsonl"
            write_jsonl(source, [{"pair_id": "p", "chosen": "Human: q\n\nAssistant: a", "rejected": "Human: q\n\nAssistant: b", "group_id": "g", "split": "train"}])
            report = audit_pairs(source, root / "out", {"revision": "abc"})
            self.assertEqual(report["status"], "passed")
            manifest = json.loads((root / "out/manifest.json").read_text())
            self.assertEqual(len(manifest["sha256"]), 64)
            self.assertTrue((root / "out/pairs.jsonl").exists())

    def test_group_split_leakage_blocks_canonical_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.jsonl"
            rows = []
            for split in ("train", "test"):
                rows.append({"pair_id": split, "chosen": "Human: q\n\nAssistant: a", "rejected": "Human: q\n\nAssistant: b", "group_id": "same", "split": split})
            write_jsonl(source, rows)
            report = audit_pairs(source, root / "out")
            self.assertEqual(report["status"], "failed")
            self.assertFalse((root / "out/pairs.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
