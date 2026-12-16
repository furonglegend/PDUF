import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from budgeted_pref.io_utils import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from budgeted_pref.vote_collection import _default_llm_factory, build_judge_messages, collect_votes
from budgeted_pref.votes import load_votes, parse_raw_choice, vote_balance_report


class FakeCompletion:
    def __init__(self, text):
        self.text = text
        self.token_ids = [1, 2, 3, 4]


class FakeResult:
    def __init__(self, text):
        self.prompt_token_ids = list(range(23))
        self.outputs = [FakeCompletion(text)]


class FakeLLM:
    def __init__(self, raw_response='{"answer":"A","reasoning":"real test double output"}', fail_on_call=None):
        self.raw_response = raw_response
        self.fail_on_call = fail_on_call
        self.calls = 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        if self.fail_on_call == self.calls:
            raise RuntimeError("injected interruption")
        return [FakeResult(self.raw_response) for _ in messages]


class SelectiveFakeLLM(FakeLLM):
    """Make only p0/cheap/sample0/attempt0 invalid, then interrupt if requested."""

    def chat(self, messages, **kwargs):
        self.calls += 1
        if self.fail_on_call == self.calls:
            raise RuntimeError("injected interruption")
        seed = kwargs["sampling_params"]["seed"]
        results = []
        for message in messages:
            text = self.raw_response
            if seed == 13 and "question 0" in message[-1]["content"]:
                text = "I cannot decide between these responses"
            results.append(FakeResult(text))
        return results


class VoteCollectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.pairs_path = self.root / "canonical_pairs.jsonl"
        write_jsonl(self.pairs_path, [
            {
                "pair_id": f"p{i}", "source": "helpsteer3",
                "prompt": [{"role": "user", "content": f"question {i}"}],
                "response_a": f"canonical A {i}", "response_b": f"canonical B {i}",
            } for i in range(2)
        ])

    def tearDown(self):
        self.tmp.cleanup()

    def config(self, name="run", votes=4, batch_size=1):
        return {
            "task": "helpfulness", "pairs_path": str(self.pairs_path),
            "expected_pair_count": 2, "output_dir": str(self.root / name),
            "votes_per_pair_per_judge": votes,
            "judges": {
                "cheap": {"model": "Qwen/Qwen3-8B", "revision": "a" * 40, "tensor_parallel_size": 1},
                "strong": {"model": "Qwen/Qwen3-32B", "revision": "b" * 40, "tensor_parallel_size": 2},
            },
            "sampling": {"temperature": 0.6, "top_p": 0.95, "max_tokens": 64},
            "chat_template_kwargs": {"enable_thinking": True},
            "seed": 13, "batch_size": batch_size, "max_model_len": 4096,
        }

    def write_config(self, value, name="config"):
        path = self.root / f"{name}.json"
        write_json(path, value)
        return path

    def test_default_llm_factory_topology_switch_does_not_change_other_kwargs(self):
        module = types.ModuleType("vllm")
        calls = []

        class LLM:
            def __init__(self, **kwargs):
                calls.append(kwargs)

        module.LLM = LLM
        with patch.dict(sys.modules, {"vllm": module}):
            with patch.dict(os.environ, {
                "PYJL_VLLM_DISABLE_CUSTOM_ALL_REDUCE": "1",
                "PYJL_VLLM_ENFORCE_EAGER": "1",
                "PYJL_VLLM_GPU_MEMORY_UTILIZATION": "0.80",
            }):
                _default_llm_factory(
                    model="pinned", tensor_parallel_size=4, gpu_memory_utilization=0.85,
                )
            with patch.dict(os.environ, {}, clear=True):
                _default_llm_factory(
                    model="pinned", tensor_parallel_size=4, gpu_memory_utilization=0.85,
                )
            with patch.dict(os.environ, {"PYJL_VLLM_GPU_MEMORY_UTILIZATION": "0.90"}):
                with self.assertRaisesRegex(ValueError, "not above the frozen value"):
                    _default_llm_factory(model="pinned", gpu_memory_utilization=0.85)
        self.assertEqual(calls, [
            {
                "model": "pinned", "tensor_parallel_size": 4, "gpu_memory_utilization": 0.80,
                "disable_custom_all_reduce": True, "enforce_eager": True,
            },
            {"model": "pinned", "tensor_parallel_size": 4, "gpu_memory_utilization": 0.85},
        ])

    def test_parse_and_ba_prompt_mapping(self):
        self.assertEqual(parse_raw_choice('{"answer":"B","reasoning":"more accurate"}'), "B")
        with self.assertRaises(ValueError):
            parse_raw_choice('{"answer":"A"} {"answer":"B"}')
        with self.assertRaises(ValueError):
            parse_raw_choice('{"reasoning":"no verdict"}')
        pair = list(read_jsonl(self.pairs_path))[0]
        ab = build_judge_messages(pair, "helpfulness", "AB")[1]["content"]
        ba = build_judge_messages(pair, "helpfulness", "BA")[1]["content"]
        self.assertIn("Response A: canonical A 0", ab)
        self.assertIn("Response A: canonical B 0", ba)
        self.assertIn("Response B: canonical A 0", ba)

    def test_balanced_collection_cost_fields_and_atomic_resume(self):
        config_path = self.write_config(self.config())
        interrupted = FakeLLM(fail_on_call=2)
        with self.assertRaisesRegex(RuntimeError, "injected interruption"):
            collect_votes(config_path, llm_factory=lambda **kwargs: interrupted, sampling_factory=lambda **kwargs: kwargs)
        failed = read_json(self.root / "run/collection_manifest.json")
        self.assertEqual(failed["status"], "failed_resumable")
        self.assertTrue(list((self.root / "run/shards").glob("*.jsonl")))

        healthy = FakeLLM()
        manifest = collect_votes(config_path, llm_factory=lambda **kwargs: healthy, sampling_factory=lambda **kwargs: kwargs)
        raw = list(read_jsonl(self.root / "run/raw_votes.jsonl"))
        valid = load_votes(self.root / "run/votes.jsonl")
        self.assertEqual((len(raw), len(valid)), (16, 16))
        self.assertEqual(len({row["vote_id"] for row in raw}), 16)
        self.assertTrue(vote_balance_report(raw)["all_groups_balanced"])
        self.assertTrue(all(vote_balance_report([r for r in raw if r["judge_id"] == judge])["all_groups_balanced"] for judge in ("cheap", "strong")))
        for row in raw:
            self.assertGreater(row["cost"], 0)
            self.assertEqual(row["cost_unit"], "gpu_hour")
            self.assertGreater(row["latency_seconds"], 0)
            self.assertEqual((row["input_tokens"], row["output_tokens"]), (23, 4))
            self.assertEqual(len(row["model_revision"]), 40)
            self.assertEqual(row["sampling_params"]["n"], 1)
            self.assertIn("seed", row["sampling_params"])
        self.assertAlmostEqual(manifest["measured_generation_gpu_hours"], sum(row["cost"] for row in raw))
        self.assertGreaterEqual(manifest["measured_total_gpu_hours"], manifest["measured_generation_gpu_hours"])
        self.assertEqual(manifest["status"], "completed")
        self.assertTrue(manifest["valid_panel_ready"])

        raw_hash = sha256_file(self.root / "run/raw_votes.jsonl")
        def no_model(**kwargs):
            raise AssertionError("A complete resume must not load either model")
        repeated = collect_votes(config_path, llm_factory=no_model, sampling_factory=lambda **kwargs: kwargs)
        self.assertEqual(repeated["raw_vote_count"], 16)
        self.assertEqual(sha256_file(self.root / "run/raw_votes.jsonl"), raw_hash)

    def test_persistent_invalid_outputs_exhaust_four_attempts_without_fabrication(self):
        config_path = self.write_config(self.config(name="invalid", votes=2, batch_size=2), "invalid")
        def factory(**kwargs):
            if kwargs["model"] == "Qwen/Qwen3-8B":
                return FakeLLM("I cannot decide between these responses")
            return FakeLLM()
        manifest = collect_votes(config_path, llm_factory=factory, sampling_factory=lambda **kwargs: kwargs)
        raw = list(read_jsonl(self.root / "invalid/raw_votes.jsonl"))
        valid = list(read_jsonl(self.root / "invalid/votes.jsonl"))
        invalid = [row for row in raw if not row["valid"]]
        self.assertEqual((len(raw), len(valid), len(invalid)), (20, 4, 16))
        for vote_id in {row["vote_id"] for row in invalid}:
            attempts = sorted(
                (row for row in invalid if row["vote_id"] == vote_id),
                key=lambda row: row["attempt"],
            )
            self.assertEqual([row["attempt"] for row in attempts], [0, 1, 2, 3])
            self.assertEqual(len({row["sampling_params"]["seed"] for row in attempts}), 4)
        self.assertTrue(all(row["raw_response"] == "I cannot decide between these responses" for row in invalid))
        self.assertTrue(all(row["displayed_choice"] is None and row["canonical_choice"] is None for row in invalid))
        self.assertTrue(all(row["judge_id"] == "strong" for row in valid))
        self.assertFalse(manifest["valid_panel_ready"])
        self.assertEqual(manifest["planned_distinct_vote_count"], 8)
        self.assertEqual(manifest["raw_attempt_count"], 20)
        self.assertEqual(manifest["invalid_attempt_count"], 16)
        self.assertGreater(manifest["measured_invalid_generation_gpu_hours"], 0.0)
        self.assertAlmostEqual(manifest["measured_invalid_generation_gpu_hours"], sum(row["cost"] for row in invalid))
        self.assertAlmostEqual(
            manifest["measured_valid_generation_gpu_hours"] + manifest["measured_invalid_generation_gpu_hours"],
            manifest["measured_generation_gpu_hours"],
        )
        with self.assertRaises(ValueError):
            load_votes(self.root / "invalid/raw_votes.jsonl")

    def test_targeted_retry_preserves_failure_and_selects_first_valid_attempt(self):
        config_path = self.write_config(self.config(name="retry", votes=2, batch_size=2), "retry")
        def factory(**kwargs):
            return SelectiveFakeLLM() if kwargs["model"] == "Qwen/Qwen3-8B" else FakeLLM()
        manifest = collect_votes(config_path, llm_factory=factory, sampling_factory=lambda **kwargs: kwargs)
        raw = list(read_jsonl(self.root / "retry/raw_votes.jsonl"))
        valid = load_votes(self.root / "retry/votes.jsonl")
        vote_id = "p0:cheap:0:AB"
        attempts = [row for row in raw if row["vote_id"] == vote_id]
        self.assertEqual([row["attempt"] for row in attempts], [0, 1])
        self.assertEqual([row["valid"] for row in attempts], [False, True])
        self.assertNotEqual(attempts[0]["sampling_params"]["seed"], attempts[1]["sampling_params"]["seed"])
        self.assertEqual(attempts[0]["raw_response"], "I cannot decide between these responses")
        self.assertEqual(len([row for row in raw if row["vote_id"] == "p1:cheap:0:AB"]), 1)
        selected = next(row for row in valid if row["vote_id"] == vote_id)
        self.assertEqual(selected["attempt"], 1)
        self.assertTrue(manifest["valid_panel_ready"])
        self.assertEqual(
            (manifest["planned_distinct_vote_count"], manifest["raw_attempt_count"],
             manifest["valid_vote_count"], manifest["invalid_attempt_count"]),
            (8, 9, 8, 1),
        )
        self.assertAlmostEqual(manifest["measured_generation_gpu_hours"], sum(row["cost"] for row in raw))
        self.assertAlmostEqual(
            manifest["measured_total_gpu_hours"],
            manifest["measured_generation_gpu_hours"] + manifest["measured_model_load_gpu_hours"],
        )

    def test_retry_resume_does_not_repeat_resolved_samples_and_accumulates_cost(self):
        config_path = self.write_config(self.config(name="retry_resume", votes=2, batch_size=1), "retry_resume")
        interrupted = SelectiveFakeLLM(fail_on_call=5)
        def factory(**kwargs):
            return interrupted if kwargs["model"] == "Qwen/Qwen3-8B" else FakeLLM()
        with self.assertRaisesRegex(RuntimeError, "injected interruption"):
            collect_votes(config_path, llm_factory=factory, sampling_factory=lambda **kwargs: kwargs)
        failed = read_json(self.root / "retry_resume/collection_manifest.json")
        manifest = collect_votes(
            config_path, llm_factory=lambda **kwargs: FakeLLM(), sampling_factory=lambda **kwargs: kwargs,
        )
        raw = list(read_jsonl(self.root / "retry_resume/raw_votes.jsonl"))
        valid = load_votes(self.root / "retry_resume/votes.jsonl")
        self.assertTrue(manifest["valid_panel_ready"])
        self.assertEqual((len(raw), len(valid)), (9, 8))
        self.assertEqual(len(manifest["runs"]), 2)
        self.assertEqual(len([row for row in raw if row["vote_id"] == "p1:cheap:0:AB"]), 1)
        target = [row for row in raw if row["vote_id"] == "p0:cheap:0:AB"]
        self.assertEqual([row["attempt"] for row in target], [0, 1])
        self.assertGreater(manifest["measured_model_load_gpu_hours"], failed["measured_model_load_gpu_hours"])
        self.assertAlmostEqual(manifest["measured_generation_gpu_hours"], sum(row["cost"] for row in raw))
        self.assertAlmostEqual(
            manifest["measured_total_gpu_hours"],
            manifest["measured_generation_gpu_hours"] + manifest["measured_model_load_gpu_hours"],
        )

    def test_duplicate_attempt_is_rejected_without_model_loading(self):
        config_path = self.write_config(self.config(name="duplicate", votes=2), "duplicate")
        collect_votes(config_path, llm_factory=lambda **kwargs: FakeLLM(), sampling_factory=lambda **kwargs: kwargs)
        for path in (self.root / "duplicate/shards").glob("*.jsonl"):
            rows = list(read_jsonl(path))
            if any(row["vote_id"] == "p0:cheap:0:AB" for row in rows):
                duplicate = dict(next(row for row in rows if row["vote_id"] == "p0:cheap:0:AB"))
                rows.append(duplicate)
                write_jsonl(path, rows)
                break
        def no_model(**kwargs):
            raise AssertionError("Duplicate attempts must fail before model loading")
        with self.assertRaisesRegex(ValueError, "attempt 0"):
            collect_votes(config_path, llm_factory=no_model, sampling_factory=lambda **kwargs: kwargs)

    def test_legacy_missing_attempt_is_zero_and_same_config_resumes(self):
        config_path = self.write_config(self.config(name="legacy", votes=2), "legacy")
        original = collect_votes(
            config_path, llm_factory=lambda **kwargs: FakeLLM(), sampling_factory=lambda **kwargs: kwargs,
        )
        for path in (self.root / "legacy/shards").glob("*.jsonl"):
            rows = list(read_jsonl(path))
            if any(row["vote_id"] == "p0:cheap:0:AB" for row in rows):
                for row in rows:
                    if row["vote_id"] == "p0:cheap:0:AB":
                        del row["attempt"]
                write_jsonl(path, rows)
                break
        def no_model(**kwargs):
            raise AssertionError("A complete legacy resume must not load a model")
        resumed = collect_votes(config_path, llm_factory=no_model, sampling_factory=lambda **kwargs: kwargs)
        self.assertEqual(resumed["collection_signature"], original["collection_signature"])
        raw = list(read_jsonl(self.root / "legacy/raw_votes.jsonl"))
        self.assertEqual(next(row for row in raw if row["vote_id"] == "p0:cheap:0:AB")["attempt"], 0)

    def test_unpinned_revision_and_odd_vote_count_fail_before_model_import(self):
        value = self.config(name="bad")
        value["judges"]["cheap"]["revision"] = "latest"
        with self.assertRaisesRegex(ValueError, "40-character"):
            collect_votes(self.write_config(value, "bad"))
        value = self.config(name="odd", votes=3)
        with self.assertRaisesRegex(ValueError, "even"):
            collect_votes(self.write_config(value, "odd"))


if __name__ == "__main__":
    unittest.main()
