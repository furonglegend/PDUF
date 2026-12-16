import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from budgeted_pref.calibration_replacement import (
    REMOVED_PAIR_ID,
    finalize_calibration_replacement,
    make_replacement_collection_config,
    prepare_replacement_selection,
)
from budgeted_pref.io_utils import read_json, read_jsonl, sha256_file, stable_id, write_json, write_jsonl
from budgeted_pref.prepare import deterministic_slices, write_pair_set
from budgeted_pref.vote_collection import _vote_id, collect_votes
from budgeted_pref.votes import load_votes


VALID_RESPONSE = '{"answer":"A","reasoning":"CPU test double"}'
INVALID_RESPONSE = "no unique verdict"


def pair_row(index, split="calibration"):
    return {
        "pair_id": f"{split}-{index:04d}",
        "group_id": f"{split}-group-{index:04d}",
        "source": "helpsteer3",
        "prompt": [{"role": "user", "content": f"{split} question {index}"}],
        "response_a": f"{split} response A {index}",
        "response_b": f"{split} response B {index}",
        "human_label": index % 2,
    }


class FakeCompletion:
    def __init__(self, text):
        self.text = text
        self.token_ids = [1, 2, 3]


class FakeResult:
    def __init__(self, text):
        self.prompt_token_ids = list(range(19))
        self.outputs = [FakeCompletion(text)]


class FakeLLM:
    def __init__(self, incomplete=False):
        self.incomplete = incomplete

    def chat(self, messages, **kwargs):
        seed = kwargs["sampling_params"]["seed"]
        invalid = self.incomplete and seed in {
            13 + attempt * 1_000_000_000 for attempt in range(4)
        }
        return [
            FakeResult(INVALID_RESPONSE if invalid else VALID_RESPONSE)
            for _ in messages
        ]


class CalibrationReplacementTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.full_path = self.root / "artifacts/prepared/helpsteer3/calibration/canonical_pairs.jsonl"
        self.full_rows = [pair_row(index) for index in range(1025)]
        initial = deterministic_slices(self.full_rows, 13, {"panel": 1024})
        removed_group_id = initial["panel"][0]["group_id"]
        for row in self.full_rows:
            if row["group_id"] == removed_group_id:
                row["pair_id"] = REMOVED_PAIR_ID
        write_jsonl(self.full_path, self.full_rows)
        slices = deterministic_slices(self.full_rows, 13, {"panel": 1024, "replacement": 1})
        self.current_rows = slices["panel"]
        self.candidate = slices["replacement"][0]
        self.removed_pair_id = REMOVED_PAIR_ID
        self.assertEqual(self.current_rows[0]["pair_id"], self.removed_pair_id)
        self.prepared = self.root / "artifacts/prepared/g1/helpsteer3_calibration1024"
        outputs = write_pair_set(
            self.prepared, "helpsteer3_calibration_1024", self.current_rows, labels=True,
        )
        self.panel_manifest = {
            "status": "planned_panel",
            "source_split": "calibration",
            "source_pairs": str(self.full_path.resolve()),
            "source_pairs_sha256": sha256_file(self.full_path),
            "source_labels_sha256": "0" * 64,
            "pair_count": 1024,
            "group_count": 1024,
            "selection_seed": 13,
            "selection_rule": "deterministic_slices/grouped-slice/v1",
            "outputs": {
                name: {"path": path, "sha256": sha256_file(path)}
                for name, path in outputs.items()
            },
        }
        write_json(self.prepared / "panel_manifest.json", self.panel_manifest)
        self.development_path = self.root / "artifacts/prepared/g1/helpsteer3_development512/canonical_pairs.jsonl"
        self.test_path = self.root / "artifacts/prepared/g1/helpsteer3_test512/canonical_pairs.unlabeled.jsonl"
        write_jsonl(self.development_path, [pair_row(index, "development") for index in range(512)])
        test_rows = [pair_row(index, "test") for index in range(512)]
        for row in test_rows:
            del row["human_label"]
        write_jsonl(self.test_path, test_rows)
        self.test_labels = self.root / "artifacts/prepared/g1/helpsteer3_test512/historical_human_labels.jsonl"
        write_jsonl(self.test_labels, [{"pair_id": "forbidden", "human_label": 1}])
        self.test_results = self.root / "test_results/results.json"
        write_json(self.test_results, {"forbidden": True})

        self.collection = self.root / "artifacts/vote_collection/helpsteer3_calibration1024"
        self.original_config_path = self.root / "code/configs/rebuild/collect_votes.helpsteer3.calibration1024.server.json"
        self.original_config = {
            "task": "helpfulness",
            "pairs_path": str((self.prepared / "canonical_pairs.jsonl").resolve()),
            "expected_pair_count": 1024,
            "output_dir": str(self.collection.resolve()),
            "votes_per_pair_per_judge": 8,
            "judges": {
                "cheap": {
                    "model": "Qwen/Qwen3-8B",
                    "revision": "a" * 40,
                    "tensor_parallel_size": 1,
                },
                "strong": {
                    "model": "Qwen/Qwen3-32B",
                    "revision": "b" * 40,
                    "tensor_parallel_size": 4,
                },
            },
            "sampling": {
                "min_tokens": 10,
                "max_tokens": 4096,
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 1.5,
            },
            "chat_template_kwargs": {"enable_thinking": True},
            "seed": 13,
            "batch_size": 16,
            "max_model_len": 12288,
            "gpu_memory_utilization": 0.85,
        }
        write_json(self.original_config_path, self.original_config)
        write_json(self.collection / "collection_config.json", self.original_config)
        self.signature = stable_id("vote_collection", {
            "config": self.original_config,
            "pairs_sha256": sha256_file(self.prepared / "canonical_pairs.jsonl"),
        }, length=64)
        self.original_votes = []
        for pair in self.current_rows:
            for judge_index, judge_id in enumerate(("cheap", "strong")):
                for sample_index in range(8):
                    if pair["pair_id"] == self.removed_pair_id and judge_id == "cheap" and sample_index == 4:
                        continue
                    self.original_votes.append(self.vote_row(
                        pair["pair_id"], judge_id, sample_index, 0, judge_index,
                    ))
        self.assertEqual(len(self.original_votes), 16383)
        write_jsonl(self.collection / "votes.jsonl", self.original_votes)
        invalid_parents = [
            self.vote_row(self.removed_pair_id, "cheap", 4, attempt, 0, valid=False)
            for attempt in range(4)
        ]
        write_jsonl(
            self.collection / "raw_votes.jsonl",
            [*self.original_votes, *invalid_parents],
        )
        write_jsonl(self.collection / "shards/mock.jsonl", invalid_parents)
        self.original_manifest = {
            "schema_version": 1,
            "status": "completed",
            "collection_signature": self.signature,
            "task": "helpfulness",
            "pairs_path": str((self.prepared / "canonical_pairs.jsonl").resolve()),
            "pairs_sha256": sha256_file(self.prepared / "canonical_pairs.jsonl"),
            "pair_count": 1024,
            "planned_vote_count": 16384,
            "planned_distinct_vote_count": 16384,
            "max_attempts": 4,
            "votes_per_pair_per_judge": 8,
            "raw_vote_count": 16387,
            "raw_attempt_count": 16387,
            "valid_vote_count": 16383,
            "valid_attempt_count": 16383,
            "invalid_vote_count": 4,
            "invalid_attempt_count": 4,
            "valid_panel_ready": False,
            "valid_all_groups_balanced": False,
            "judges": self.original_config["judges"],
            "sampling": self.original_config["sampling"],
            "chat_template_kwargs": self.original_config["chat_template_kwargs"],
            "cost_unit": "gpu_hour",
            "measured_total_gpu_hours": 100.0,
            "outputs": {
                "raw_votes": {
                    "path": str((self.collection / "raw_votes.jsonl").resolve()),
                    "sha256": sha256_file(self.collection / "raw_votes.jsonl"),
                },
                "valid_votes": {
                    "path": str((self.collection / "votes.jsonl").resolve()),
                    "sha256": sha256_file(self.collection / "votes.jsonl"),
                },
            },
        }
        write_json(self.collection / "collection_manifest.json", self.original_manifest)
        self.repair_output = self.root / "artifacts/vote_collection/helpsteer3_calibration1024_repair/repair_output.json"
        write_json(self.repair_output, {
            "schema_version": 1,
            "status": "completed",
            "valid": False,
            "merge_eligible": False,
            "target": {
                "pair_id": self.removed_pair_id,
                "vote_id": f"{self.removed_pair_id}:cheap:4:AB",
            },
            "repair_run_id": "failed-cpu-repair",
            "repair_record": {"attempt": 4, "valid": False},
            "generation_gpu_hours": 0.2,
            "model_load": {"gpu_hours": 0.05},
            "repair_total_gpu_hours": 0.25,
        })
        self.request_path = self.root / "replacement_request.json"
        write_json(self.request_path, {
            "schema_version": 1,
            "request_id": "helpsteer3_calibration1024_replacement1",
            "status": "approved",
            "removed_pair_id": self.removed_pair_id,
            "selection_seed": 13,
            "selection_rule": "deterministic_slices/grouped-slice/v1",
            "panel_pair_count": 1024,
            "replacement_rank_after_panel": 1,
            "single_replacement_only": True,
            "no_second_candidate": True,
            "human_label_used_for_selection": False,
            "votes_used_for_selection": False,
            "cost_used_for_selection": False,
            "test_results_used_for_selection": False,
            "test_labels_read": False,
            "test_results_read_or_modified": False,
        })
        self.work = self.root / "artifacts/vote_collection/helpsteer3_calibration1024_replacement1"
        self.policy_path = self.work / "replacement_policy.json"

    def tearDown(self):
        self.temporary.cleanup()

    def vote_row(self, pair_id, judge_id, sample_index, attempt, judge_index, valid=True):
        order = "AB" if sample_index % 2 == 0 else "BA"
        displayed = "A" if order == "AB" else "B"
        judge = self.original_config["judges"][judge_id]
        return {
            "vote_id": _vote_id(pair_id, judge_id, sample_index),
            "attempt": attempt,
            "pair_id": pair_id,
            "judge_id": judge_id,
            "sample_index": sample_index,
            "order": order,
            "displayed_choice": displayed if valid else None,
            "canonical_choice": "A" if valid else None,
            "raw_response": json.dumps({"answer": displayed}) if valid else INVALID_RESPONSE,
            "valid": valid,
            "parse_status": "valid" if valid else "invalid",
            "parse_error": None if valid else "no verdict",
            "input_tokens": 19,
            "output_tokens": 3,
            "latency_seconds": 0.1,
            "latency_scope": "cpu_fixture",
            "cost": 0.001,
            "cost_unit": "gpu_hour",
            "cost_allocation": "cpu_fixture",
            "batch_id": "cpu-fixture",
            "batch_elapsed_seconds": 0.1,
            "gpu_count": judge["tensor_parallel_size"],
            "model": judge["model"],
            "model_revision": judge["revision"],
            "sampling_params": {
                **self.original_config["sampling"],
                "n": 1,
                "seed": 13 + judge_index * 1_000_000 + sample_index + attempt * 1_000_000_000,
            },
            "chat_template_kwargs": {"enable_thinking": True},
            "run_id": "cpu-fixture",
            "collection_signature": self.signature,
        }

    def forbid_test_labels_and_results(self, operation):
        original_open = Path.open

        def guarded_open(path, *args, **kwargs):
            normalized = str(path).replace("\\", "/").lower()
            if "helpsteer3_test512/historical_human_labels" in normalized or "test_results" in normalized:
                raise AssertionError(f"Forbidden test label/result read: {path}")
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", guarded_open):
            return operation()

    def prepare(self):
        return self.forbid_test_labels_and_results(
            lambda: prepare_replacement_selection(self.root, self.request_path)
        )

    def collect_replacement(self, incomplete=False):
        make_replacement_collection_config(self.policy_path)
        config_path = self.work / "collect_votes.replacement1.json"
        return collect_votes(
            config_path,
            llm_factory=lambda **kwargs: FakeLLM(incomplete),
            sampling_factory=lambda **kwargs: kwargs,
        )

    def protected_hashes(self):
        paths = [
            self.collection / "votes.jsonl",
            self.collection / "raw_votes.jsonl",
            self.collection / "collection_manifest.json",
            self.collection / "collection_config.json",
            self.collection / "shards/mock.jsonl",
            self.repair_output,
        ]
        return {str(path): sha256_file(path) for path in paths}

    def test_prepare_freezes_deterministic_candidate_and_original_protocol(self):
        selection = self.prepare()
        self.assertEqual(selection["candidate_rank"], 1025)
        self.assertEqual(selection["candidate_rank_after_current_panel"], 1)
        self.assertEqual(selection["removed_pair_id"], self.removed_pair_id)
        self.assertEqual(selection["replacement_pair_id"], self.candidate["pair_id"])
        self.assertTrue(selection["single_replacement_only"])
        self.assertTrue(selection["no_second_candidate"])
        self.assertFalse(selection["human_label_used_for_selection"])
        self.assertFalse(selection["test_labels_read"])
        policy = read_json(self.policy_path)
        self.assertEqual(policy["replacement_pair"], self.candidate)
        self.assertEqual(policy["max_attempts"], 4)
        self.assertEqual(policy["prompt_builder"], "budgeted_pref.vote_collection.build_judge_messages")
        replacement = policy["replacement_collection"]["config"]
        for field in ("task", "judges", "sampling", "chat_template_kwargs", "seed", "batch_size", "max_model_len"):
            self.assertEqual(replacement[field], self.original_config[field])
        self.assertEqual(replacement["votes_per_pair_per_judge"], 8)
        self.assertEqual(replacement["expected_pair_count"], 1)
        self.assertNotIn("max_attempts", replacement)
        materialized = make_replacement_collection_config(self.policy_path)
        self.assertEqual(materialized["replacement_pair_id"], self.candidate["pair_id"])
        policy_hash = sha256_file(self.policy_path)
        repeated = self.prepare()
        self.assertEqual(repeated, selection)
        self.assertEqual(sha256_file(self.policy_path), policy_hash)

    def test_production_request_is_limited_to_approved_removed_pair(self):
        request = read_json(
            Path(__file__).resolve().parents[1]
            / "configs/rebuild/replace_calibration_pair.helpsteer3.json"
        )
        self.assertEqual(request["status"], "approved")
        self.assertEqual(request["removed_pair_id"], "helpsteer3_e8459d53e3400a46")
        self.assertEqual(request["replacement_rank_after_panel"], 1)
        self.assertTrue(request["single_replacement_only"])
        self.assertTrue(request["no_second_candidate"])

    def test_ab_ba_order_invariant_content_overlap_fails_closed(self):
        test_rows = list(read_jsonl(self.test_path))
        test_rows[0]["prompt"] = copy.deepcopy(self.candidate["prompt"])
        test_rows[0]["response_a"] = self.candidate["response_b"]
        test_rows[0]["response_b"] = self.candidate["response_a"]
        write_jsonl(self.test_path, test_rows)
        with self.assertRaisesRegex(ValueError, "Replacement/test overlap"):
            self.prepare()
        self.assertFalse(self.policy_path.exists())

    def test_current_panel_mismatch_cannot_shift_candidate(self):
        shifted = list(self.current_rows)
        shifted[0], shifted[1] = shifted[1], shifted[0]
        write_jsonl(self.prepared / "canonical_pairs.jsonl", shifted)
        with self.assertRaisesRegex(ValueError, "exactly the original deterministic first 1024"):
            self.prepare()
        self.assertFalse(self.policy_path.exists())

    def test_incomplete_replacement_cannot_finalize_or_choose_another_candidate(self):
        selection = self.prepare()
        manifest = self.collect_replacement(incomplete=True)
        self.assertEqual(manifest["status"], "completed")
        self.assertFalse(manifest["valid_panel_ready"])
        self.assertEqual(manifest["valid_vote_count"], 15)
        original_hashes = self.protected_hashes()
        with self.assertRaisesRegex(ValueError, "valid balanced 16-vote panel"):
            finalize_calibration_replacement(self.policy_path)
        self.assertFalse((self.collection / "final_votes.jsonl").exists())
        self.assertFalse((self.collection / "final_votes_manifest.json").exists())
        self.assertFalse((self.root / "artifacts/prepared/g1/helpsteer3_calibration1024_pre_replacement1").exists())
        repeated = self.prepare()
        self.assertEqual(repeated["replacement_pair_id"], selection["replacement_pair_id"])
        self.assertEqual(self.protected_hashes(), original_hashes)

    def test_successful_finalize_reconciles_preserves_archives_and_is_idempotent(self):
        self.prepare()
        replacement_manifest = self.collect_replacement()
        original_hashes = self.protected_hashes()
        old_prepared = {
            path.name: path.read_bytes()
            for path in self.prepared.iterdir() if path.is_file()
        }
        preserved = {
            row["vote_id"]: json.dumps(row, sort_keys=True, allow_nan=False)
            for row in self.original_votes if row["pair_id"] != self.removed_pair_id
        }
        manifest = self.forbid_test_labels_and_results(
            lambda: finalize_calibration_replacement(self.policy_path)
        )
        self.assertEqual(manifest["pre_replacement_valid_vote_count"], 16383)
        self.assertEqual(manifest["removed_original_vote_count"], 15)
        self.assertEqual(manifest["preserved_original_vote_count"], 16368)
        self.assertEqual(manifest["replacement_valid_vote_count"], 16)
        self.assertEqual(manifest["post_replacement_valid_vote_count"], 16384)
        self.assertEqual(manifest["copied_vote_count"], 0)
        self.assertEqual(manifest["synthetic_vote_count"], 0)
        self.assertEqual(manifest["removed_pair_id"], self.removed_pair_id)
        self.assertEqual(manifest["replacement_pair_id"], self.candidate["pair_id"])
        self.assertEqual(manifest["downstream_rule"], "finalize_then_fit_calibrator_then_online_cost")
        final_votes = load_votes(self.collection / "final_votes.jsonl")
        self.assertEqual(len(final_votes), 16384)
        self.assertNotIn(self.removed_pair_id, {row["pair_id"] for row in final_votes})
        replacement_votes = [row for row in final_votes if row["pair_id"] == self.candidate["pair_id"]]
        self.assertEqual(len(replacement_votes), 16)
        self.assertTrue(all(row["attempt"] == 0 for row in replacement_votes))
        for row in final_votes:
            if row["vote_id"] in preserved:
                self.assertEqual(json.dumps(row, sort_keys=True, allow_nan=False), preserved[row["vote_id"]])
        self.assertEqual(len(preserved), 16368)
        self.assertEqual(self.protected_hashes(), original_hashes)
        archive = self.root / "artifacts/prepared/g1/helpsteer3_calibration1024_pre_replacement1"
        for name, payload in old_prepared.items():
            self.assertEqual((archive / name).read_bytes(), payload)
        archive_manifest = read_json(archive / "archive_manifest.json")
        self.assertFalse(archive_manifest["overwrite_allowed"])
        self.assertEqual(len(archive_manifest["files"]), 5)
        new_rows = list(read_jsonl(self.prepared / "canonical_pairs.jsonl"))
        self.assertEqual(len(new_rows), 1024)
        self.assertEqual(new_rows[0], self.candidate)
        self.assertEqual(new_rows[1:], self.current_rows[1:])
        labels = list(read_jsonl(self.prepared / "historical_human_labels.jsonl"))
        self.assertEqual(labels[0], {"pair_id": self.candidate["pair_id"], "human_label": self.candidate["human_label"]})
        self.assertEqual(len(labels), 1024)
        self.assertEqual(len(list(read_jsonl(self.prepared / "pt-helpsteer3_calibration_1024.jsonl"))), 1024)
        self.assertEqual(len(list(read_jsonl(self.prepared / "sft-helpsteer3_calibration_1024.jsonl"))), 1024)
        expected_cost = 100.0 + 0.25 + replacement_manifest["measured_total_gpu_hours"]
        self.assertAlmostEqual(manifest["cost"]["combined_total_gpu_hours"], expected_cost)
        self.assertEqual(manifest["lineage"]["failed_repair_valid"], False)
        self.assertEqual(manifest["lineage"]["replacement_selection_rule"], "first_valid_attempt_per_vote_id")
        final_hash = sha256_file(self.collection / "final_votes.jsonl")
        final_manifest_hash = sha256_file(self.collection / "final_votes_manifest.json")
        repeated = finalize_calibration_replacement(self.policy_path)
        self.assertEqual(repeated, manifest)
        self.assertEqual(sha256_file(self.collection / "final_votes.jsonl"), final_hash)
        self.assertEqual(sha256_file(self.collection / "final_votes_manifest.json"), final_manifest_hash)
        self.assertEqual(self.protected_hashes(), original_hashes)

    def test_existing_different_archive_is_not_overwritten(self):
        self.prepare()
        self.collect_replacement()
        archive = self.root / "artifacts/prepared/g1/helpsteer3_calibration1024_pre_replacement1"
        write_json(archive / "archive_manifest.json", {"status": "do-not-overwrite"})
        original_hashes = self.protected_hashes()
        with self.assertRaisesRegex(ValueError, "archive differs"):
            finalize_calibration_replacement(self.policy_path)
        self.assertEqual(read_json(archive / "archive_manifest.json"), {"status": "do-not-overwrite"})
        self.assertFalse((self.collection / "final_votes.jsonl").exists())
        self.assertEqual(self.protected_hashes(), original_hashes)
        self.assertEqual(
            list(read_jsonl(self.prepared / "canonical_pairs.jsonl")),
            self.current_rows,
        )


if __name__ == "__main__":
    unittest.main()
