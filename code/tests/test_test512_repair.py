from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from budgeted_pref.io_utils import read_json, read_jsonl, sha256_file, stable_id, write_json, write_jsonl
from budgeted_pref.test512_confirmation import _paths as confirmation_paths
from budgeted_pref.test512_confirmation import _validate_collection, sanitize_test512_pairs
from budgeted_pref.test512_repair import (
    FINAL_VALID,
    TARGET_ID,
    _paths,
    merge_test512_repair,
    prepare_test512_repair,
    run_test512_repair,
)
from budgeted_pref.vote_collection import _vote_id


REQUEST = Path(__file__).resolve().parents[1] / "configs/rebuild/repair_test512_vote.helpsteer3.json"


def pair_row(pair_id: str, index: int) -> dict:
    return {
        "pair_id": pair_id,
        "prompt": [{"role": "user", "content": f"test prompt {index}"}],
        "response_a": f"response A {index}",
        "response_b": f"response B {index}",
    }


class FakeCompletion:
    def __init__(self, text: str):
        self.text = text
        self.token_ids = [1, 2, 3]


class FakeResult:
    def __init__(self, text: str):
        self.prompt_token_ids = list(range(20))
        self.outputs = [FakeCompletion(text)]


class FakeLLM:
    def __init__(self, text: str):
        self.text = text
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return [FakeResult(self.text)]


class Test512RepairTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.paths = _paths(self.root)
        self.target_pair = "helpsteer3_d9f704de5736dd1a"
        self.pair_ids = [self.target_pair] + [f"test-{index:04d}" for index in range(511)]
        write_jsonl(self.paths["source_pairs"], [
            {**pair_row(pair_id, index), "human_label": index % 2}
            for index, pair_id in enumerate(self.pair_ids)
        ])
        sanitize_test512_pairs(self.root)
        self.config = {
            "task": "helpfulness",
            "pairs_path": str(self.paths["source_pairs"]),
            "expected_pair_count": 512,
            "output_dir": str(self.paths["collection"]),
            "votes_per_pair_per_judge": 8,
            "max_attempts": 4,
            "judges": {
                "cheap": {"model": "Qwen/Qwen3-8B", "revision": "a" * 40, "tensor_parallel_size": 1},
                "strong": {"model": "Qwen/Qwen3-32B", "revision": "b" * 40, "tensor_parallel_size": 4},
            },
            "sampling": {
                "min_tokens": 10, "max_tokens": 4096, "temperature": 0.6,
                "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5,
            },
            "chat_template_kwargs": {"enable_thinking": True},
            "seed": 13,
            "batch_size": 16,
            "max_model_len": 12288,
            "gpu_memory_utilization": 0.85,
        }
        write_json(self.paths["config"], self.config)
        write_json(self.paths["snapshot"], self.config)
        self.signature = stable_id("vote_collection", {
            "config": self.config, "pairs_sha256": sha256_file(self.paths["source_pairs"]),
        }, length=64)
        votes = []
        raw = []
        for pair_id in self.pair_ids:
            for judge_index, judge in enumerate(("cheap", "strong")):
                for sample in range(8):
                    order = "AB" if sample % 2 == 0 else "BA"
                    vote_id = _vote_id(pair_id, judge, sample)
                    seed = 13 + judge_index * 1_000_000 + sample
                    if vote_id == TARGET_ID:
                        for attempt in range(4):
                            raw.append(self.raw_row(
                                pair_id, judge, sample, order, attempt, seed + attempt * 1_000_000_000,
                                None, '{"answer":"A"}\n{"answer":"B"}',
                            ))
                        continue
                    vote = self.raw_row(
                        pair_id, judge, sample, order, 0, seed, "A", '{"answer":"A"}',
                    )
                    votes.append(vote)
                    raw.append(vote)
        votes.sort(key=lambda row: (row["pair_id"], row["judge_id"], row["sample_index"], row["vote_id"]))
        write_jsonl(self.paths["votes"], votes)
        write_jsonl(self.paths["raw"], raw)
        total = math.fsum(float(row["cost"]) for row in raw)
        self.manifest = {
            "schema_version": 1,
            "status": "completed",
            "collection_signature": self.signature,
            "task": "helpfulness",
            "pairs_path": str(self.paths["source_pairs"]),
            "pairs_sha256": sha256_file(self.paths["source_pairs"]),
            "pair_count": 512,
            "planned_vote_count": 8192,
            "planned_distinct_vote_count": 8192,
            "raw_vote_count": len(raw),
            "raw_attempt_count": len(raw),
            "valid_vote_count": 8191,
            "valid_attempt_count": 8191,
            "invalid_vote_count": 4,
            "invalid_attempt_count": 4,
            "valid_all_groups_balanced": False,
            "valid_panel_ready": False,
            "max_attempts": 4,
            "votes_per_pair_per_judge": 8,
            "judges": self.config["judges"],
            "sampling": self.config["sampling"],
            "chat_template_kwargs": self.config["chat_template_kwargs"],
            "cost_unit": "gpu_hour",
            "measured_valid_generation_gpu_hours": math.fsum(float(row["cost"]) for row in votes),
            "measured_total_gpu_hours": total + 0.1,
            "outputs": {
                "raw_votes": {"path": str(self.paths["raw"]), "sha256": sha256_file(self.paths["raw"])},
                "valid_votes": {"path": str(self.paths["votes"]), "sha256": sha256_file(self.paths["votes"])},
            },
        }
        write_json(self.paths["manifest"], self.manifest)
        self.protected = [
            self.paths["config"], self.paths["snapshot"], self.paths["source_pairs"],
            self.paths["unlabeled_pairs"], self.paths["manifest"], self.paths["votes"], self.paths["raw"],
        ]

    def tearDown(self):
        self.temporary.cleanup()

    def raw_row(self, pair_id, judge, sample, order, attempt, seed, displayed, response):
        engine = self.config["judges"][judge]
        canonical = displayed if order == "AB" else ({"A": "B", "B": "A"}.get(displayed))
        return {
            "vote_id": _vote_id(pair_id, judge, sample), "attempt": attempt,
            "pair_id": pair_id, "judge_id": judge, "sample_index": sample, "order": order,
            "displayed_choice": displayed, "canonical_choice": canonical,
            "raw_response": response, "valid": displayed is not None,
            "parse_status": "valid" if displayed else "invalid",
            "parse_error": None if displayed else "Raw judge response has no unique A/B answer",
            "input_tokens": 20, "output_tokens": 3,
            "latency_seconds": 3.6, "cost": 0.001 if judge == "cheap" else 0.004,
            "cost_unit": "gpu_hour", "gpu_count": engine["tensor_parallel_size"],
            "model": engine["model"], "model_revision": engine["revision"],
            "sampling_params": {**self.config["sampling"], "n": 1, "seed": seed},
            "chat_template_kwargs": self.config["chat_template_kwargs"],
            "collection_signature": self.signature, "run_id": "source",
        }

    def protected_hashes(self):
        return {path: sha256_file(path) for path in self.protected}

    def run_repair(self, text='{"answer":"A"}'):
        llm = FakeLLM(text)
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3"}):
            result = run_test512_repair(
                self.paths["policy"], llm_factory=lambda **kwargs: llm,
                sampling_factory=lambda **kwargs: kwargs,
            )
        return result, llm

    def test_valid_one_shot_repair_creates_complete_final_panel(self):
        original_hashes = self.protected_hashes()
        policy = prepare_test512_repair(self.root, REQUEST)
        self.assertEqual(policy["repair"]["seed"], 4_000_000_015)
        result, llm = self.run_repair()
        self.assertTrue(result["valid"])
        self.assertEqual(len(llm.calls), 1)
        final = merge_test512_repair(self.paths["policy"])
        self.assertEqual(final["valid_vote_count"], FINAL_VALID)
        self.assertTrue(final["valid_panel_ready"])
        votes = list(read_jsonl(self.paths["final_votes"]))
        self.assertEqual(len(votes), 8192)
        self.assertEqual(sum(row["vote_id"] == TARGET_ID for row in votes), 1)
        self.assertEqual(self.protected_hashes(), original_hashes)
        repeated = merge_test512_repair(self.paths["policy"])
        self.assertEqual(repeated, final)
        paths = confirmation_paths(self.root)
        self.assertEqual(paths["votes"], self.paths["final_votes"])
        pairs = list(read_jsonl(paths["test_pairs"]))
        evidence, _ = _validate_collection(paths, pairs)
        self.assertEqual(evidence["valid_vote_count"], 8192)
        self.assertEqual(evidence["valid_votes_sha256"], sha256_file(self.paths["final_votes"]))

    def test_invalid_repair_is_terminal_and_cannot_merge_or_resample(self):
        prepare_test512_repair(self.root, REQUEST)
        result, _ = self.run_repair('{"answer":"A"}\n{"answer":"B"}')
        self.assertFalse(result["valid"])
        self.assertFalse(result["merge_eligible"])
        with self.assertRaisesRegex(ValueError, "invalid or incomplete"):
            merge_test512_repair(self.paths["policy"])
        with self.assertRaises(FileExistsError):
            self.run_repair()
        self.assertFalse(self.paths["final_votes"].exists())

    def test_source_mutation_after_freezing_fails_closed(self):
        prepare_test512_repair(self.root, REQUEST)
        original = self.paths["votes"].read_bytes()
        self.paths["votes"].write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "source output hash mismatch"):
            self.run_repair()
        self.assertFalse(self.paths["repair_output"].exists())

    def test_orphaned_final_votes_fail_confirmation_path_validation(self):
        prepare_test512_repair(self.root, REQUEST)
        self.run_repair()
        merge_test512_repair(self.paths["policy"])
        self.paths["final_manifest"].unlink()
        with self.assertRaisesRegex(ValueError, "must coexist"):
            confirmation_paths(self.root)


if __name__ == "__main__":
    unittest.main()
