import copy
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from budgeted_pref.calibration_repair import (
    merge_calibration_repair,
    run_calibration_repair,
)
from budgeted_pref.io_utils import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from budgeted_pref.vote_collection import build_judge_messages, collect_votes
from budgeted_pref.votes import load_votes


TARGET_ID = "p0:cheap:0:AB"
REPAIR_SEED = 4_000_000_013
VALID_RESPONSE = '{"answer":"A","reasoning":"CPU test double"}'
INVALID_RESPONSE = "I cannot decide between these responses"


class FakeCompletion:
    def __init__(self, text):
        self.text = text
        self.token_ids = [11, 12, 13]


class FakeResult:
    def __init__(self, text):
        self.prompt_token_ids = list(range(17))
        self.outputs = [FakeCompletion(text)]


class CollectionFakeLLM:
    """Make only the target invalid for all four original attempts."""

    def chat(self, messages, **kwargs):
        seed = kwargs["sampling_params"]["seed"]
        target_seeds = {13 + attempt * 1_000_000_000 for attempt in range(4)}
        results = []
        for message in messages:
            invalid = seed in target_seeds and "question 0" in message[-1]["content"]
            results.append(FakeResult(INVALID_RESPONSE if invalid else VALID_RESPONSE))
        return results


class RepairFakeLLM:
    def __init__(self, text):
        self.text = text
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        return [FakeResult(self.text)]


def payload_sha256(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()


class CalibrationRepairTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.pairs_path = self.root / "canonical_pairs.jsonl"
        write_jsonl(self.pairs_path, [
            {
                "pair_id": f"p{index}",
                "source": "helpsteer3",
                "prompt": [{"role": "user", "content": f"question {index}"}],
                "response_a": f"canonical A {index}",
                "response_b": f"canonical B {index}",
            }
            for index in range(2)
        ])
        self.output_dir = self.root / "source_collection"
        self.config = {
            "task": "helpfulness",
            "pairs_path": str(self.pairs_path),
            "expected_pair_count": 2,
            "output_dir": str(self.output_dir),
            "votes_per_pair_per_judge": 2,
            "judges": {
                "cheap": {
                    "model": "Qwen/Qwen3-8B",
                    "revision": "a" * 40,
                    "tensor_parallel_size": 1,
                },
                "strong": {
                    "model": "Qwen/Qwen3-32B",
                    "revision": "b" * 40,
                    "tensor_parallel_size": 1,
                },
            },
            "sampling": {"temperature": 0.6, "top_p": 0.95, "max_tokens": 64},
            "chat_template_kwargs": {"enable_thinking": True},
            "seed": 13,
            "batch_size": 2,
            "max_model_len": 4096,
            "gpu_memory_utilization": 0.85,
        }
        self.config_path = self.root / "collection_config.source.json"
        write_json(self.config_path, self.config)
        self.source_manifest = collect_votes(
            self.config_path,
            llm_factory=lambda **kwargs: CollectionFakeLLM(),
            sampling_factory=lambda **kwargs: kwargs,
        )
        self.assertEqual(self.source_manifest["status"], "completed")
        self.assertFalse(self.source_manifest["valid_panel_ready"])
        self.assertEqual(self.source_manifest["valid_vote_count"], 7)
        self.raw_path = self.output_dir / "raw_votes.jsonl"
        self.votes_path = self.output_dir / "votes.jsonl"
        self.manifest_path = self.output_dir / "collection_manifest.json"
        raw_rows = list(read_jsonl(self.raw_path))
        parents = sorted(
            (row for row in raw_rows if row["vote_id"] == TARGET_ID),
            key=lambda row: row["attempt"],
        )
        self.assertEqual([row["attempt"] for row in parents], [0, 1, 2, 3])
        self.assertTrue(all(row["valid"] is False for row in parents))
        self.repair_output = self.root / "independent_repair/repair_output.json"
        self.policy = {
            "schema_version": 1,
            "policy_id": "cpu_mock_single_vote_repair",
            "status": "frozen",
            "policy_frozen_before_sampling": True,
            "original_artifacts_mutation_allowed": False,
            "copy_or_synthetic_allowed": False,
            "calibration_human_labels_used_by_repair": False,
            "test_labels_read": False,
            "test_results_read_or_modified": False,
            "source_manifest_status_required": "completed",
            "source_valid_panel_ready_required": False,
            "source_collection_config_path": str(self.config_path),
            "source_collection_config_sha256": sha256_file(self.config_path),
            "source_collection_config_snapshot_sha256": sha256_file(
                self.output_dir / "collection_config.json"
            ),
            "source_pairs_path": str(self.pairs_path),
            "source_pairs_sha256": sha256_file(self.pairs_path),
            "source_collection_output_dir": str(self.output_dir),
            "source_collection_manifest_path": str(self.manifest_path),
            "source_votes_path": str(self.votes_path),
            "source_raw_votes_path": str(self.raw_path),
            "source_collection_signature": self.source_manifest["collection_signature"],
            "target": {
                "vote_id": TARGET_ID,
                "pair_id": "p0",
                "judge_id": "cheap",
                "sample_index": 0,
                "order": "AB",
                "parent_attempt_indices": [0, 1, 2, 3],
            },
            "parent_raw_sha256": [
                {"attempt": row["attempt"], "sha256": payload_sha256(row)}
                for row in parents
            ],
            "repair": {
                "max_repair_attempts": 1,
                "attempt": 4,
                "seed": REPAIR_SEED,
                "batch_size": 1,
                "physical_gpu": 1,
                "tensor_parallel_size": 1,
            },
            "model": {
                "model": "Qwen/Qwen3-8B",
                "revision": "a" * 40,
            },
            "sampling": self.config["sampling"],
            "chat_template_kwargs": self.config["chat_template_kwargs"],
            "max_model_len": self.config["max_model_len"],
            "gpu_memory_utilization": self.config["gpu_memory_utilization"],
            "repair_output_path": str(self.repair_output),
            "repair_lock_path": str(self.repair_output.parent / "repair.lock"),
            "final_votes_path": str(self.output_dir / "final_votes.jsonl"),
            "final_votes_manifest_path": str(self.output_dir / "final_votes_manifest.json"),
            "expected_panel": {
                "pair_count": 2,
                "judge_ids": ["cheap", "strong"],
                "votes_per_pair_per_judge": 2,
                "pre_repair_valid_vote_count": 7,
                "post_repair_valid_vote_count": 8,
            },
        }
        self.policy_path = self.root / "repair_policy.json"
        write_json(self.policy_path, self.policy)

    def tearDown(self):
        self.temporary.cleanup()

    def no_model(self, **kwargs):
        raise AssertionError("Model loading is forbidden on this rejection path")

    def run_repair(self, text=VALID_RESPONSE):
        llm = RepairFakeLLM(text)
        factory_calls = []
        sampling_calls = []

        def llm_factory(**kwargs):
            factory_calls.append(kwargs)
            return llm

        def sampling_factory(**kwargs):
            sampling_calls.append(kwargs)
            return kwargs

        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}):
            result = run_calibration_repair(
                self.policy_path,
                llm_factory=llm_factory,
                sampling_factory=sampling_factory,
            )
        return result, llm, factory_calls, sampling_calls

    def refresh_valid_manifest_hash(self):
        manifest = read_json(self.manifest_path)
        manifest["outputs"]["valid_votes"]["sha256"] = sha256_file(self.votes_path)
        write_json(self.manifest_path, manifest)

    def source_artifact_hashes(self):
        paths = [
            self.config_path,
            self.pairs_path,
            self.output_dir / "collection_config.json",
            self.manifest_path,
            self.raw_path,
            self.votes_path,
            *sorted((self.output_dir / "shards").glob("*.jsonl")),
        ]
        return {str(path): sha256_file(path) for path in paths}

    def assert_no_forbidden_label_or_result_reads(self, operation):
        original_open = Path.open
        forbidden = ("historical_human_labels", "test_labels", "test_results")

        def guarded_open(path, *args, **kwargs):
            normalized = str(path).replace("\\", "/").lower()
            if any(fragment in normalized for fragment in forbidden):
                raise AssertionError(f"Forbidden label/result read: {path}")
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", guarded_open):
            return operation()

    def test_production_policy_is_frozen_to_the_single_requested_vote(self):
        code_dir = Path(__file__).resolve().parents[1]
        policy = read_json(
            code_dir / "configs/rebuild/repair_calibration_vote.helpsteer3.json"
        )
        self.assertEqual(policy["status"], "frozen")
        self.assertTrue(policy["policy_frozen_before_sampling"])
        self.assertEqual(
            policy["target"]["vote_id"],
            "helpsteer3_e8459d53e3400a46:cheap:4:AB",
        )
        self.assertEqual(policy["repair"]["attempt"], 4)
        self.assertEqual(policy["repair"]["seed"], 4_000_000_017)
        self.assertEqual(policy["repair"]["batch_size"], 1)
        self.assertEqual(policy["repair"]["physical_gpu"], 1)
        self.assertEqual(policy["expected_panel"]["pre_repair_valid_vote_count"], 16_383)
        self.assertEqual(policy["expected_panel"]["post_repair_valid_vote_count"], 16_384)

    def test_invalid_repair_stops_without_merge_or_resampling(self):
        original_hashes = self.source_artifact_hashes()
        result, llm, factory_calls, sampling_calls = self.run_repair(INVALID_RESPONSE)
        self.assertEqual(result["status"], "completed")
        self.assertFalse(result["valid"])
        self.assertFalse(result["merge_eligible"])
        self.assertFalse(result["repair_record"]["valid"])
        self.assertEqual(len(factory_calls), 1)
        self.assertEqual(len(sampling_calls), 1)
        self.assertEqual(len(llm.calls), 1)
        with self.assertRaisesRegex(ValueError, "Invalid or incomplete repair"):
            merge_calibration_repair(self.policy_path)
        self.assertFalse((self.output_dir / "final_votes.jsonl").exists())
        self.assertFalse((self.output_dir / "final_votes_manifest.json").exists())
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}):
            with self.assertRaises(FileExistsError):
                run_calibration_repair(
                    self.policy_path,
                    llm_factory=self.no_model,
                    sampling_factory=lambda **kwargs: kwargs,
                )
        self.assertEqual(self.source_artifact_hashes(), original_hashes)

    def test_valid_mock_repair_merges_exactly_one_vote_and_is_idempotent(self):
        original_hashes = self.source_artifact_hashes()
        original_votes = load_votes(self.votes_path, {"p0", "p1"})
        result, llm, factory_calls, sampling_calls = self.assert_no_forbidden_label_or_result_reads(
            lambda: self.run_repair()
        )
        self.assertTrue(result["valid"])
        self.assertTrue(result["merge_eligible"])
        self.assertFalse(result["calibration_human_labels_used_by_repair"])
        self.assertFalse(result["test_labels_read"])
        self.assertFalse(result["test_results_read_or_modified"])
        self.assertEqual(result["repair_record"]["attempt"], 4)
        self.assertEqual(result["repair_record"]["sampling_params"]["seed"], REPAIR_SEED)
        self.assertEqual(result["repair_record"]["input_tokens"], 17)
        self.assertEqual(result["repair_record"]["output_tokens"], 3)
        self.assertEqual(result["device_mapping"]["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(factory_calls, [{
            "model": "Qwen/Qwen3-8B",
            "revision": "a" * 40,
            "tensor_parallel_size": 1,
            "max_model_len": 4096,
            "max_num_seqs": 1,
            "gpu_memory_utilization": 0.85,
        }])
        self.assertEqual(sampling_calls, [{
            **self.config["sampling"], "n": 1, "seed": REPAIR_SEED,
        }])
        self.assertEqual(len(llm.calls), 1)
        pair = list(read_jsonl(self.pairs_path))[0]
        expected_messages = build_judge_messages(pair, "helpfulness", "AB")
        self.assertEqual(llm.calls[0]["messages"], [expected_messages])
        self.assertEqual(llm.calls[0]["chat_template_kwargs"], {"enable_thinking": True})
        self.assertFalse(llm.calls[0]["use_tqdm"])

        manifest = self.assert_no_forbidden_label_or_result_reads(
            lambda: merge_calibration_repair(self.policy_path)
        )
        final_path = self.output_dir / "final_votes.jsonl"
        final_manifest_path = self.output_dir / "final_votes_manifest.json"
        final_votes = load_votes(final_path, {"p0", "p1"})
        self.assertEqual(len(final_votes), 8)
        self.assertEqual(
            {row["vote_id"] for row in final_votes},
            {row["vote_id"] for row in original_votes} | {TARGET_ID},
        )
        for original in original_votes:
            self.assertIn(original, final_votes)
        repair_vote = next(row for row in final_votes if row["vote_id"] == TARGET_ID)
        self.assertEqual(repair_vote["raw_response"], VALID_RESPONSE)
        self.assertEqual(repair_vote["attempt"], 4)
        self.assertEqual(manifest["pre_repair_valid_vote_count"], 7)
        self.assertEqual(manifest["post_repair_valid_vote_count"], 8)
        self.assertEqual(manifest["added_valid_vote_count"], 1)
        self.assertEqual(manifest["duplicate_vote_count"], 0)
        self.assertEqual(manifest["copied_vote_count"], 0)
        self.assertEqual(manifest["synthetic_vote_count"], 0)
        self.assertEqual(manifest["changed_vote_ids"], [TARGET_ID])
        self.assertTrue(manifest["valid_panel_ready"])
        self.assertTrue(manifest["panel_validation"]["complete_panel"])
        self.assertEqual(manifest["panel_validation"]["votes_per_pair_judge"], 2)
        self.assertEqual(manifest["lineage"]["repair_seed"], REPAIR_SEED)
        self.assertEqual(manifest["lineage"]["repair_attempt"], 4)
        self.assertEqual(
            manifest["lineage"]["source_collection_signature"],
            self.source_manifest["collection_signature"],
        )
        expected_total = (
            self.source_manifest["measured_total_gpu_hours"]
            + result["generation_gpu_hours"]
            + result["model_load"]["gpu_hours"]
        )
        self.assertAlmostEqual(manifest["cost"]["combined_total_gpu_hours"], expected_total)
        self.assertFalse(manifest["calibration_human_labels_used_by_repair"])
        self.assertFalse(manifest["test_labels_read"])
        self.assertFalse(manifest["test_results_read_or_modified"])
        self.assertEqual(self.source_artifact_hashes(), original_hashes)
        final_hash = sha256_file(final_path)
        final_manifest_hash = sha256_file(final_manifest_path)
        repeated = merge_calibration_repair(self.policy_path)
        self.assertEqual(repeated, manifest)
        self.assertEqual(sha256_file(final_path), final_hash)
        self.assertEqual(sha256_file(final_manifest_path), final_manifest_hash)
        self.assertEqual(self.source_artifact_hashes(), original_hashes)

    def test_missing_other_valid_vote_is_rejected(self):
        self.run_repair()
        rows = [row for row in read_jsonl(self.votes_path) if row["vote_id"] != "p1:cheap:0:AB"]
        write_jsonl(self.votes_path, rows)
        self.refresh_valid_manifest_hash()
        with self.assertRaisesRegex(ValueError, "every non-target vote"):
            merge_calibration_repair(self.policy_path)
        self.assertFalse((self.output_dir / "final_votes.jsonl").exists())

    def test_duplicate_other_valid_vote_is_rejected(self):
        self.run_repair()
        rows = list(read_jsonl(self.votes_path))
        duplicate = copy.deepcopy(next(row for row in rows if row["vote_id"] != TARGET_ID))
        write_jsonl(self.votes_path, [*rows, duplicate])
        self.refresh_valid_manifest_hash()
        with self.assertRaisesRegex(ValueError, "duplicate vote_id"):
            merge_calibration_repair(self.policy_path)
        self.assertFalse((self.output_dir / "final_votes.jsonl").exists())

    def test_non_target_choice_drift_is_rejected_despite_refreshed_manifest_hash(self):
        self.run_repair()
        rows = list(read_jsonl(self.votes_path))
        changed = next(row for row in rows if row["vote_id"] == "p1:cheap:0:AB")
        changed["displayed_choice"] = "B"
        changed["canonical_choice"] = "B"
        changed["raw_response"] = '{"answer":"B","reasoning":"tampered"}'
        write_jsonl(self.votes_path, rows)
        self.refresh_valid_manifest_hash()
        with self.assertRaisesRegex(ValueError, "non-target changes are forbidden"):
            merge_calibration_repair(self.policy_path)
        self.assertFalse((self.output_dir / "final_votes.jsonl").exists())

    def test_noncompleted_source_is_rejected_before_model_loading(self):
        manifest = read_json(self.manifest_path)
        manifest["status"] = "failed_resumable"
        write_json(self.manifest_path, manifest)
        with self.assertRaisesRegex(ValueError, "completed source collection"):
            run_calibration_repair(self.policy_path, llm_factory=self.no_model)
        self.assertFalse(self.repair_output.exists())

    def test_unfrozen_policy_is_rejected_before_model_loading(self):
        self.policy["status"] = "draft"
        write_json(self.policy_path, self.policy)
        with self.assertRaisesRegex(ValueError, "status=frozen"):
            run_calibration_repair(self.policy_path, llm_factory=self.no_model)
        self.assertFalse(self.repair_output.exists())

    def test_target_with_a_valid_parent_is_rejected_before_model_loading(self):
        rows = list(read_jsonl(self.raw_path))
        target = next(
            row for row in rows
            if row["vote_id"] == TARGET_ID and row["attempt"] == 3
        )
        target["valid"] = True
        write_jsonl(self.raw_path, rows)
        manifest = read_json(self.manifest_path)
        manifest["outputs"]["raw_votes"]["sha256"] = sha256_file(self.raw_path)
        write_json(self.manifest_path, manifest)
        with self.assertRaisesRegex(ValueError, "four original invalid raw attempts"):
            run_calibration_repair(self.policy_path, llm_factory=self.no_model)
        self.assertFalse(self.repair_output.exists())

    def test_frozen_source_hash_mismatch_is_rejected_before_model_loading(self):
        self.policy["source_pairs_sha256"] = "0" * 64
        write_json(self.policy_path, self.policy)
        with self.assertRaisesRegex(ValueError, "Canonical pairs hash"):
            run_calibration_repair(self.policy_path, llm_factory=self.no_model)
        self.assertFalse(self.repair_output.exists())

    def test_wrong_gpu_mapping_is_rejected_before_output_or_model_loading(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
            with self.assertRaisesRegex(ValueError, "physical GPU1"):
                run_calibration_repair(self.policy_path, llm_factory=self.no_model)
        self.assertFalse(self.repair_output.exists())


if __name__ == "__main__":
    unittest.main()
