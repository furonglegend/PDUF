import gzip
import json
import tempfile
import unittest
from pathlib import Path

from budgeted_pref.io_utils import read_json, read_jsonl, write_json, write_jsonl
from budgeted_pref.prepare import deterministic_slices, generic_pair, group_split, helpsteer3_pair, prepare_data, read_fixed_rows, write_engineering_smoke_labels


def legacy_row(index):
    return {
        "chosen": f"Human: question {index}\n\nAssistant: chosen {index}",
        "rejected": f"Human: question {index}\n\nAssistant: rejected {index}",
        "post_id": f"post-{index}",
    }


def helpsteer_row(index, preference=1, domain="general"):
    return {
        "context": [{"role": "user", "content": f"shared context {index // 2}"}],
        "response1": f"first {index}", "response2": f"second {index}",
        "overall_preference": preference, "domain": domain,
    }


class PrepareTests(unittest.TestCase):
    def test_jsonl_gzip_and_parquet_readers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [legacy_row(0), legacy_row(1)]
            with gzip.open(root / "rows.jsonl.gz", "wt", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")
            self.assertEqual(len(list(read_fixed_rows(root / "rows.jsonl.gz"))), 2)
            # The managed CPU environment has pandas but no parquet engine.
            # Mock only the engine boundary; exercise our row conversion logic.
            from unittest.mock import patch
            import pandas as pd
            with patch("pandas.read_parquet", return_value=pd.DataFrame(rows)):
                self.assertEqual(len(list(read_fixed_rows(root / "rows.parquet"))), 2)

    def test_released_synthetic_schema(self):
        pair = generic_pair({
            "id": "help-pref-000000",
            "prompt": [{"role": "user", "content": "question"}],
            "chosen": [{"role": "assistant", "content": "chosen answer"}],
            "rejected": [{"role": "assistant", "content": "rejected answer"}],
        }, "synthetic_helpfulness", 0)
        self.assertEqual(pair["prompt"], [{"role": "user", "content": "question"}])
        self.assertEqual((pair["response_a"], pair["response_b"]), ("chosen answer", "rejected answer"))
        empty = {
            "prompt": [{"role": "user", "content": "question"}],
            "chosen": [{"role": "assistant", "content": "chosen answer"}],
            "rejected": [{"role": "assistant", "content": "  "}],
        }
        self.assertIsNone(generic_pair(empty, "synthetic_helpfulness", 1))

    def test_helpsteer_direction_and_filters(self):
        pair = helpsteer3_pair(helpsteer_row(0, preference=1))
        self.assertEqual(pair["human_label"], 0)
        self.assertEqual(pair["response_a"], "first 0")
        self.assertEqual(pair["response_b"], "second 0")
        self.assertIsNone(helpsteer3_pair(helpsteer_row(0, preference=0)))
        self.assertIsNone(helpsteer3_pair(helpsteer_row(0, domain="code")))

    def test_group_split_has_no_leakage(self):
        pairs = [helpsteer3_pair(helpsteer_row(i)) for i in range(20)]
        splits = group_split(pairs, 13, {"calibration": 0.6, "development": 0.2, "test": 0.2})
        group_sets = [{p["group_id"] for p in values} for values in splits.values()]
        self.assertEqual(sum(map(len, splits.values())), 20)
        self.assertEqual(set.intersection(*group_sets), set())
        repeated = group_split(pairs, 13, {"calibration": 0.6, "development": 0.2, "test": 0.2})
        self.assertEqual({k: [p["pair_id"] for p in v] for k, v in splits.items()}, {k: [p["pair_id"] for p in v] for k, v in repeated.items()})

    def test_prepare_outputs_and_disjoint_deterministic_slices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            with gzip.open(root / "data/synthetic.jsonl.gz", "wt", encoding="utf-8") as handle:
                for i in range(10):
                    handle.write(json.dumps(legacy_row(i)) + "\n")
            config = {
                "root_dir": str(root), "output_dir": "prepared", "seed": 13,
                "sources": [{"name": "synthetic_helpfulness", "path_glob": "data/*.jsonl.gz", "revision": "fixed-test-revision"}],
                "slices": {"source": "synthetic_helpfulness", "sizes": {"smoke32": 2, "development1024": 4}},
            }
            write_json(root / "config.json", config)
            manifest = prepare_data(root / "config.json")
            self.assertEqual(manifest["sources"]["synthetic_helpfulness"]["prepared_pairs"], 10)
            self.assertEqual(manifest["sources"]["synthetic_helpfulness"]["revision"], "fixed-test-revision")
            smoke = list(read_jsonl(root / "prepared/slices/smoke32/canonical_pairs.jsonl"))
            development = list(read_jsonl(root / "prepared/slices/development1024/canonical_pairs.jsonl"))
            self.assertEqual((len(smoke), len(development)), (2, 4))
            self.assertTrue({p["pair_id"] for p in smoke}.isdisjoint({p["pair_id"] for p in development}))
            pt = list(read_jsonl(root / "prepared/slices/smoke32/pt-synthetic_helpfulness.jsonl"))
            sft = list(read_jsonl(root / "prepared/slices/smoke32/sft-synthetic_helpfulness.jsonl"))
            self.assertEqual(len(pt), len(sft))
            self.assertTrue(pt[0]["chosen"].endswith(smoke[0]["response_a"]))
            self.assertEqual(sft[0]["messages"][-1]["content"], smoke[0]["response_a"])

    def test_engineering_smoke_labels_are_explicit_and_not_votes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pairs = [{
                "pair_id": f"p{i}", "source": "synthetic_helpfulness",
                "prompt": [{"role": "user", "content": str(i)}],
                "response_a": "chosen", "response_b": "rejected",
            } for i in range(2)]
            write_jsonl(root / "pairs.jsonl", pairs)
            config = {
                "engineering_only": True, "expected_pair_count": 2,
                "pairs_path": str(root / "pairs.jsonl"), "output_dir": str(root / "smoke"),
            }
            write_json(root / "smoke.json", config)
            manifest = write_engineering_smoke_labels(root / "smoke.json")
            labels = list(read_jsonl(root / "smoke/labels.jsonl"))
            self.assertEqual(manifest["pair_count"], 2)
            self.assertTrue(all(row["training_label"] == 1 and row["engineering_only"] for row in labels))
            soft_labels = list(read_jsonl(root / "smoke/soft_labels.jsonl"))
            self.assertEqual([row["training_label"] for row in soft_labels], [0.5, 0.75])
            self.assertTrue(all(row["engineering_only"] for row in soft_labels))
            self.assertIn("not new votes or research labels", manifest["warning"])
            config["engineering_only"] = False
            write_json(root / "bad.json", config)
            with self.assertRaisesRegex(ValueError, "engineering_only"):
                write_engineering_smoke_labels(root / "bad.json")

    def test_helpsteer_group_outputs_have_isolated_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            with gzip.open(root / "data/helpsteer3.jsonl.gz", "wt", encoding="utf-8") as handle:
                for i in range(20):
                    handle.write(json.dumps(helpsteer_row(i, preference=1 if i % 2 else -1)) + "\n")
                handle.write(json.dumps(helpsteer_row(20, preference=0)) + "\n")
                handle.write(json.dumps(helpsteer_row(21, domain="stem")) + "\n")
            config = {
                "root_dir": str(root), "output_dir": "prepared", "seed": 13,
                "sources": [{"name": "helpsteer3", "kind": "helpsteer3", "path_glob": "data/*.jsonl.gz", "revision": "fixed-hs3"}],
            }
            write_json(root / "config.json", config)
            prepare_data(root / "config.json")
            manifest = read_json(root / "prepared/helpsteer3/manifest.json")
            self.assertEqual(manifest["prepared_pairs"], 20)
            groups = []
            for split in ("calibration", "development", "test"):
                pairs = list(read_jsonl(root / f"prepared/helpsteer3/{split}/canonical_pairs.jsonl"))
                labels = list(read_jsonl(root / f"prepared/helpsteer3/{split}/historical_human_labels.jsonl"))
                self.assertEqual(len(pairs), len(labels))
                groups.append({p["group_id"] for p in pairs})
            self.assertEqual(set.intersection(*groups), set())


if __name__ == "__main__":
    unittest.main()
