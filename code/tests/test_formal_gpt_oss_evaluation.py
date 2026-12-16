import copy
import hashlib
import json
import math
import random
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from budgeted_pref.formal_gpt_oss_evaluation import (
    FIXED_COST_RULE,
    JUDGE_SAMPLING_SEED,
    MAX_TOKENS,
    POSITION_SEED,
    PROTOCOL,
    RESPONSE_GENERATION_SEED,
    freeze_evaluation_manifest,
    run_gpt_oss_evaluation,
    validate_final_evaluation,
)
from budgeted_pref.formal_response_generation import (
    _materialize_shared_sft,
    _shared_sft_initialization_path,
    generate_formal_responses,
    validate_response_generation,
)
from budgeted_pref.io_utils import read_json, sha256_file, write_json, write_jsonl
from budgeted_pref.model_loading import directory_sha256

JUDGE_REVISION = "a" * 40
BASE_REVISION = "b" * 40


def synthetic_pairs():
    return [
        {
            "pair_id": f"pair-{index:04d}",
            "prompt": [{
                "role": "user",
                "content": "word " * 6200 if index == 2 else f"synthetic question {index:04d}",
            }],
            "response_a": f"original response A {index:04d}",
            "response_b": f"original response B {index:04d}",
        }
        for index in range(2048)
    ]


def adapter_reference(root, name):
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text(json.dumps({"synthetic": name}), encoding="utf-8")
    (path / "weights.bin").write_bytes(f"synthetic weights for {name}".encode("utf-8"))
    return {"path": str(path.resolve()), "sha256": directory_sha256(path)}


def freeze_synthetic_manifest(root, pairs=None, **overrides):
    root.mkdir(parents=True, exist_ok=True)
    pairs_path = root / "held_out_pairs.jsonl"
    write_jsonl(pairs_path, synthetic_pairs() if pairs is None else pairs)
    output_path = root / "evaluation_manifest.json"
    config = {
        "held_out_pairs_path": str(pairs_path.resolve()),
        "output_path": str(output_path.resolve()),
        "task": "helpfulness",
        "judge": {
            "model": "openai/gpt-oss-synthetic-judge",
            "revision": JUDGE_REVISION,
            "tokenizer_model": "openai/gpt-oss-synthetic-tokenizer",
            "tokenizer_revision": JUDGE_REVISION,
        },
        "batch_size": 512,
        **overrides,
    }
    config_path = root / "freeze_config.json"
    write_json(config_path, config)
    reference = freeze_evaluation_manifest(config_path)
    return read_json(reference["path"]), reference


def generate_synthetic_response_pair(
    root, manifest_reference, sft_adapter, dpo_adapter,
    *, run_id="run-a", method="uniform_soft", matrix_seed=13,
    training_metrics_reference=None, shared_sft_metadata_reference=None,
):
    root.mkdir(parents=True, exist_ok=True)
    provenance = root / "provenance"
    base_dir = provenance / "base_model"
    base_dir.mkdir(parents=True, exist_ok=True)
    write_json(base_dir / "config.json", {"synthetic_base": True})
    base_model = {"path": str(base_dir.resolve()), "revision": BASE_REVISION}
    if training_metrics_reference is not None:
        metrics_reference = copy.deepcopy(training_metrics_reference)
        saved_metrics = read_json(metrics_reference["path"])
        base_model = {
            "path": saved_metrics["base_model_path"],
            "revision": saved_metrics["base_model_revision"],
        }
    else:
        metrics_reference = None
    if shared_sft_metadata_reference is None:
        metadata_path = provenance / "sft_adapter_metadata.json"
        write_json(metadata_path, {
            "base_model_path": base_model["path"], "base_model_revision": base_model["revision"],
            "adapter_path": sft_adapter["path"], "sft_adapter_sha256": sft_adapter["sha256"],
        })
        metadata_reference = {"path": str(metadata_path.resolve()), "sha256": sha256_file(metadata_path)}
    else:
        metadata_reference = copy.deepcopy(shared_sft_metadata_reference)
    if metrics_reference is None:
        metrics_path = provenance / "training_metrics.json"
        write_json(metrics_path, {
            "base_model_path": base_model["path"], "base_model_revision": base_model["revision"],
            "shared_sft_adapter": sft_adapter["path"], "sft_adapter_sha256": sft_adapter["sha256"],
            "dpo_adapter": copy.deepcopy(dpo_adapter),
        })
        metrics_reference = {"path": str(metrics_path.resolve()), "sha256": sha256_file(metrics_path)}
    initialization = adapter_reference(root, "vllm_shared_sft")
    engines = []
    sampling_calls = []

    def engine_factory(**kwargs):
        engine = FakeResponseEngine(kwargs["side"], initialization)
        engine.kwargs = kwargs
        engines.append(engine)
        return engine

    config = {
        "run_id": run_id, "task": "helpfulness", "model": "m", "budget_id": "b",
        "method": method, "matrix_seed": matrix_seed,
        "evaluation_manifest": copy.deepcopy(manifest_reference),
        "base_model": base_model, "sft_adapter": copy.deepcopy(sft_adapter),
        "dpo_adapter": copy.deepcopy(dpo_adapter),
        "shared_sft_metadata": metadata_reference, "training_metrics": metrics_reference,
        "tensor_parallel_size": 1, "output_dir": str((root / "generated").resolve()),
    }
    config_path = root / "response_generation_config.json"
    write_json(config_path, config)
    result = generate_formal_responses(
        config_path, engine_factory=engine_factory,
        tokenizer_factory=lambda model, revision: FakeTokenizer(),
        sampling_factory=lambda **kwargs: sampling_calls.append(kwargs) or dict(kwargs),
        lora_request_factory=lambda path: {"dpo_path": path}, clock=FakeClock(),
    )
    return result, engines, sampling_calls


def make_run_config(
    root, manifest_reference, sft_adapter, dpo_adapter,
    *, run_id="run-a", method="uniform_soft", matrix_seed=13,
    training_metrics_reference=None, shared_sft_metadata_reference=None,
):
    generation, _, _ = generate_synthetic_response_pair(
        root, manifest_reference, sft_adapter, dpo_adapter,
        run_id=run_id, method=method, matrix_seed=matrix_seed,
        training_metrics_reference=training_metrics_reference,
        shared_sft_metadata_reference=shared_sft_metadata_reference,
    )
    config = {
        "run_id": run_id, "task": "helpfulness", "model": "m", "budget_id": "b",
        "method": method, "matrix_seed": matrix_seed,
        "evaluation_manifest": copy.deepcopy(manifest_reference),
        "trained_response_generation": generation["trained_response_generation"],
        "base_response_generation": generation["base_response_generation"],
        "tensor_parallel_size": 1,
        "output_path": str((root / "final_evaluation.json").resolve()),
    }
    config_path = root / "evaluation_config.json"
    write_json(config_path, config)
    return config_path


class FakeTokenizer:
    eos_token_id = 0

    def __init__(self):
        self.chat_calls = []

    def encode(self, text, add_special_tokens=False):
        self.last_add_special_tokens = add_special_tokens
        return text.split()

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        self.chat_calls.append((copy.deepcopy(messages), tokenize, add_generation_prompt))
        rendered = "\n".join(f"{message['role']} {message['content']}" for message in messages)
        if add_generation_prompt:
            rendered += "\nassistant"
        return rendered if not tokenize else rendered.split()


class FakeClock:
    def __init__(self, seconds_per_call=36.0):
        self.now = 0.0
        self.seconds_per_call = seconds_per_call

    def __call__(self):
        value = self.now
        self.now += self.seconds_per_call
        return value


class FakeResponseEngine:
    def __init__(self, side, sft_initialization):
        self.side = side
        self.sft_initialization = sft_initialization
        self.next_index = 0
        self.generate_calls = []

    def generate(self, prompts, *, sampling_params, lora_request=None, use_tqdm=False):
        self.generate_calls.append({
            "prompts": prompts, "sampling_params": sampling_params,
            "lora_request": lora_request, "use_tqdm": use_tqdm,
        })
        outputs = []
        for _ in prompts:
            index = self.next_index
            self.next_index += 1
            completion = SimpleNamespace(
                text=f"  {self.side} response {index:04d}  ", token_ids=list(range(10)),
            )
            outputs.append(SimpleNamespace(outputs=[completion]))
        return outputs


class FakeLLM:
    def __init__(self):
        self.pair_calls = Counter()
        self.sampling_params = []
        self.kwargs = None

    def chat(self, messages, sampling_params, use_tqdm=False):
        self.sampling_params.append(sampling_params)
        results = []
        for conversation in messages:
            user = conversation[-1]["content"]
            response_a = re.search(r"Response A: (trained|base) response (\d{4})", user)
            if response_a is None:
                raise AssertionError("Synthetic judge prompt lacks a short Response A")
            displayed_trained = "A" if response_a.group(1) == "trained" else "B"
            index = int(response_a.group(2))
            self.pair_calls[index] += 1
            if index == 1:
                raw = "synthetic output without a verdict"
            else:
                trained_wins = index % 4 < 2
                answer = displayed_trained if trained_wins else ("B" if displayed_trained == "A" else "A")
                raw = json.dumps({"answer": answer, "reasoning": "synthetic judge"})
            results.append(SimpleNamespace(outputs=[SimpleNamespace(text=raw)]))
        return results


def execute_synthetic(config_path):
    llm = FakeLLM()
    tokenizer_calls = []

    def tokenizer_factory(model, revision):
        tokenizer_calls.append((model, revision))
        return FakeTokenizer()

    result = run_gpt_oss_evaluation(
        config_path,
        llm_factory=lambda **kwargs: _make_llm(llm, kwargs),
        tokenizer_factory=tokenizer_factory,
        sampling_factory=lambda **kwargs: dict(kwargs),
        clock=FakeClock(),
    )
    return result, llm, tokenizer_calls


def _make_llm(llm, kwargs):
    llm.kwargs = kwargs
    return llm


def validate_synthetic(evaluation):
    return validate_final_evaluation(
        evaluation, tokenizer_factory=lambda model, revision: FakeTokenizer(),
    )


class FormalGPTOSSEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.manifest, self.manifest_reference = freeze_synthetic_manifest(self.root / "freeze")
        self.sft_adapter = adapter_reference(self.root, "sft_adapter")
        self.dpo_adapter = adapter_reference(self.root, "dpo_adapter")
        self.config_path = make_run_config(
            self.root / "run", self.manifest_reference, self.sft_adapter, self.dpo_adapter,
        )
        self.default_llm = mock.patch(
            "budgeted_pref.formal_gpt_oss_evaluation._default_llm_factory",
            side_effect=AssertionError("default vLLM factory used in synthetic test"),
        )
        self.default_tokenizer = mock.patch(
            "budgeted_pref.formal_gpt_oss_evaluation._default_tokenizer_factory",
            side_effect=AssertionError("default tokenizer factory used in synthetic test"),
        )
        self.default_sampling = mock.patch(
            "budgeted_pref.formal_gpt_oss_evaluation._default_sampling_factory",
            side_effect=AssertionError("default sampling factory used in synthetic test"),
        )
        self.llm_mock = self.default_llm.start()
        self.tokenizer_mock = self.default_tokenizer.start()
        self.sampling_mock = self.default_sampling.start()
        self.result, self.llm, self.tokenizer_calls = execute_synthetic(self.config_path)

    def tearDown(self):
        self.default_sampling.stop()
        self.default_tokenizer.stop()
        self.default_llm.stop()
        self.temporary.cleanup()

    def test_complete_execution_positions_raw_hashes_and_costs(self):
        result = self.result
        self.assertEqual(result["protocol"], PROTOCOL)
        self.assertEqual(result["pair_count"], 2048)
        self.assertEqual(len(result["pair_outcomes"]), 2048)
        self.assertEqual((result["valid_count"], result["invalid_count"], result["oversized_count"]), (2046, 1, 1))
        self.assertEqual(len(result["judge_batches"]), 4)
        self.assertEqual(self.tokenizer_calls, [(self.manifest["judge"]["tokenizer_model"], JUDGE_REVISION)] * 2)
        self.assertEqual(self.manifest["prompt_token_budget"], 4032)
        self.assertTrue(self.manifest["judge_chat_template"]["add_generation_prompt"])
        self.assertGreater(result["pair_outcomes"][0]["prompt_tokens"], 0)
        self.assertEqual(self.llm.kwargs["revision"], JUDGE_REVISION)
        self.assertEqual(self.llm.kwargs["max_model_len"], 8192)
        for sampling in self.llm.sampling_params:
            self.assertEqual(sampling, {
                "temperature": 0.8, "min_tokens": 10, "max_tokens": 4096,
                "seed": JUDGE_SAMPLING_SEED, "n": 1,
            })

        rng = random.Random(POSITION_SEED)
        expected_positions = {
            f"pair-{index:04d}": "AB" if rng.random() < 0.5 else "BA"
            for index in range(2048)
        }
        self.assertEqual({row["position"] for row in result["pair_outcomes"]}, {"AB", "BA"})
        expected_wins = 0
        for index, outcome in enumerate(result["pair_outcomes"]):
            pair_id = f"pair-{index:04d}"
            self.assertEqual(outcome["position"], expected_positions[pair_id])
            if outcome["status"] == "valid":
                expected_won = index % 4 < 2
                expected_wins += int(expected_won)
                self.assertEqual(outcome["trained_won"], expected_won)
                self.assertEqual(outcome["canonical_choice"], "A" if expected_won else "B")
                self.assertEqual(
                    outcome["raw_output_sha256"], hashlib.sha256(outcome["raw_output"].encode("utf-8")).hexdigest(),
                )
        self.assertEqual(result["win_rate"], expected_wins / 2048)
        self.assertAlmostEqual(result["judge_costs"]["model_load_gpu_hours"], 0.01)
        self.assertAlmostEqual(result["judge_costs"]["model_unload_gpu_hours"], 0.01)
        self.assertAlmostEqual(result["judge_costs"]["generation_gpu_hours"], 0.04)
        self.assertAlmostEqual(result["measured_final_judging_gpu_hours"], 0.06)
        self.assertTrue(math.isclose(
            math.fsum(row["judging_cost"] for row in result["pair_outcomes"]),
            result["measured_final_judging_gpu_hours"], rel_tol=1e-9, abs_tol=1e-9,
        ))
        validate_synthetic(result)

    def test_invalid_is_one_judged_loss_and_oversized_skips_judge(self):
        invalid = self.result["pair_outcomes"][1]
        oversized = self.result["pair_outcomes"][2]
        self.assertEqual(invalid["verdict"], "Invalid")
        self.assertEqual((invalid["outcome"], invalid["trained_won"], invalid["judge_call_count"]), (0, False, 1))
        self.assertEqual(self.llm.pair_calls[1], 1)
        self.assertGreater(invalid["generation_judging_cost"], 0)
        self.assertEqual(oversized["verdict"], "Oversized")
        self.assertEqual((oversized["outcome"], oversized["trained_won"], oversized["judge_call_count"]), (0, False, 0))
        self.assertNotIn(2, self.llm.pair_calls)
        self.assertIsNone(oversized["batch_id"])
        self.assertEqual(oversized["generation_judging_cost"], 0)
        self.assertNotIn("pair-0002", {pair_id for batch in self.result["judge_batches"] for pair_id in batch["pair_ids"]})
        self.assertGreater(oversized["judging_cost"], 0)

    def test_valid_outcome_cannot_be_forged_as_oversized_by_removing_raw_and_batch(self):
        evaluation = copy.deepcopy(self.result)
        outcome = evaluation["pair_outcomes"][0]
        outcome.update({
            "status": "oversized", "oversized": True, "verdict": "Oversized",
            "outcome": 0, "trained_won": False, "raw_output": None,
            "raw_output_sha256": None, "displayed_choice": None,
            "canonical_choice": None, "judge_called": False,
            "judge_call_count": 0, "batch_id": None,
            "generation_judging_cost": 0.0,
        })
        outcome["judging_cost"] = outcome["fixed_judging_cost"]
        with self.assertRaisesRegex(ValueError, "Oversized flag|recomputed Oversized"):
            validate_synthetic(evaluation)

        evaluation = copy.deepcopy(self.result)
        evaluation["pair_outcomes"][0]["prompt_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "token counts"):
            validate_synthetic(evaluation)

    def test_manifest_rejects_file_revision_seed_and_coverage_tampering(self):
        cases = {
            "short_revision": lambda manifest: manifest["judge"].__setitem__("revision", "a" * 39),
            "uppercase_revision": lambda manifest: manifest["judge"].__setitem__("revision", "A" * 40),
            "tokenizer_revision": lambda manifest: manifest["judge"].__setitem__("tokenizer_revision", "a" * 39),
            "judge_seed": lambda manifest: manifest.__setitem__("judge_sampling_seed", 12),
            "position_seed": lambda manifest: manifest.__setitem__("position_seed", 41),
            "response_seed": lambda manifest: manifest.__setitem__("response_generation_seed", 54),
            "prompt_budget": lambda manifest: manifest.__setitem__("prompt_token_budget", 8192),
            "chat_template": lambda manifest: manifest["judge_chat_template"].__setitem__("add_generation_prompt", False),
            "deleted_pair": lambda manifest: manifest["pairs"].pop(),
            "duplicate_pair": lambda manifest: manifest["pairs"].__setitem__(1, copy.deepcopy(manifest["pairs"][0])),
            "held_out_hash": lambda manifest: manifest["held_out_pairs"].__setitem__("sha256", "0" * 64),
        }
        for name, mutate in cases.items():
            with self.subTest(case=name):
                evaluation = copy.deepcopy(self.result)
                manifest = copy.deepcopy(self.manifest)
                mutate(manifest)
                path = self.root / f"manifest_{name}.json"
                write_json(path, manifest)
                reference = {"path": str(path.resolve()), "sha256": sha256_file(path)}
                evaluation["evaluation_manifest"] = reference
                evaluation["evaluation_manifest_sha256"] = reference["sha256"]
                with self.assertRaises(ValueError):
                    validate_synthetic(evaluation)

        evaluation = copy.deepcopy(self.result)
        evaluation["evaluation_manifest"]["sha256"] = "0" * 64
        evaluation["evaluation_manifest_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "path/hash"):
            validate_synthetic(evaluation)

    def test_freeze_rejects_labels_short_and_duplicate_pair_inputs(self):
        for name, pairs in (
            ("label", [{**synthetic_pairs()[0], "human_label": 1}, *synthetic_pairs()[1:]]),
            ("short", synthetic_pairs()[:-1]),
            ("duplicate", [synthetic_pairs()[0], *synthetic_pairs()[1:]]),
        ):
            with self.subTest(case=name):
                if name == "duplicate":
                    pairs[1] = copy.deepcopy(pairs[0])
                with self.assertRaises(ValueError):
                    freeze_synthetic_manifest(self.root / f"freeze_{name}", pairs=pairs)

    def test_final_evaluation_requires_every_trained_response_identity_field(self):
        for field in ("run_id", "task", "model", "budget_id", "method", "matrix_seed"):
            with self.subTest(field=field):
                evaluation = copy.deepcopy(self.result)
                evaluation[field] = 999 if field == "matrix_seed" else f"forged-{field}"
                with self.assertRaisesRegex(ValueError, f"identity differs from final evaluation {field}"):
                    validate_synthetic(evaluation)

    def test_production_rejects_negative_and_nan_tokenizer_load_seconds(self):
        for seconds in (-0.1, float("nan")):
            with self.subTest(seconds=seconds):
                clock_values = iter([0.0, seconds])
                with self.assertRaisesRegex(ValueError, "tokenizer load seconds"):
                    run_gpt_oss_evaluation(
                        self.config_path,
                        llm_factory=lambda **kwargs: self.fail("Judge must not load after invalid tokenizer timing"),
                        tokenizer_factory=lambda model, revision: FakeTokenizer(),
                        sampling_factory=lambda **kwargs: dict(kwargs),
                        clock=lambda: next(clock_values),
                    )

    def test_response_hashes_coverage_and_adapter_identities_are_validated(self):
        evaluation = copy.deepcopy(self.result)
        trained_path = Path(evaluation["trained_responses"]["path"])
        original_responses = trained_path.read_bytes()
        try:
            with trained_path.open("a", encoding="utf-8") as handle:
                handle.write("\n")
            with self.assertRaisesRegex(ValueError, "response path/hash"):
                validate_synthetic(evaluation)
        finally:
            trained_path.write_bytes(original_responses)

        evaluation = copy.deepcopy(self.result)
        rows = [json.loads(line) for line in trained_path.read_text(encoding="utf-8").splitlines() if line]
        rows[1] = copy.deepcopy(rows[0])
        duplicate_path = self.root / "duplicate_responses.jsonl"
        write_jsonl(duplicate_path, rows)
        reference = {"path": str(duplicate_path.resolve()), "sha256": sha256_file(duplicate_path)}
        evaluation["trained_responses"] = reference
        evaluation["trained_response_generation"]["responses"] = copy.deepcopy(reference)
        evidence_path = self.root / "duplicate_generation_evidence.json"
        write_json(evidence_path, evaluation["trained_response_generation"])
        evaluation["trained_response_generation_evidence"] = {
            "path": str(evidence_path.resolve()), "sha256": sha256_file(evidence_path),
        }
        with self.assertRaisesRegex(ValueError, "duplicate or invalid"):
            validate_synthetic(evaluation)

        evaluation = copy.deepcopy(self.result)
        adapter_file = Path(self.dpo_adapter["path"]) / "weights.bin"
        original = adapter_file.read_bytes()
        try:
            adapter_file.write_bytes(original + b"tampered")
            with self.assertRaisesRegex(ValueError, "DPO adapter"):
                validate_synthetic(evaluation)
        finally:
            adapter_file.write_bytes(original)

        evaluation = copy.deepcopy(self.result)
        evaluation["base_response_generation"]["dpo_adapter"] = copy.deepcopy(self.dpo_adapter)
        with self.assertRaisesRegex(ValueError, "Embedded response generation differs"):
            validate_synthetic(evaluation)

        evaluation = copy.deepcopy(self.result)
        evaluation["shared_sft_adapter"] = copy.deepcopy(self.dpo_adapter)
        with self.assertRaisesRegex(ValueError, "shared SFT adapter identity"):
            validate_synthetic(evaluation)

    def test_batch_fixed_outcome_and_total_cost_tampering_is_rejected(self):
        cases = {
            "batch": lambda value: value["judge_batches"][0].__setitem__("generation_gpu_hours", 0.02),
            "fixed": lambda value: value["pair_outcomes"][0].__setitem__("fixed_judging_cost", 1.0),
            "outcome": lambda value: value["pair_outcomes"][0].__setitem__("judging_cost", 1.0),
            "generation_total": lambda value: value["judge_costs"].__setitem__("generation_gpu_hours", 1.0),
            "negative_load": lambda value: value["judge_costs"].__setitem__("model_load_gpu_hours", -0.1),
            "nan_unload": lambda value: value["judge_costs"].__setitem__("model_unload_gpu_hours", float("nan")),
            "nonnumeric_generation": lambda value: value["judge_costs"].__setitem__("generation_gpu_hours", "0.04"),
            "negative_tokenizer_seconds": lambda value: value["judge_costs"].__setitem__("tokenizer_load_seconds", -0.1),
            "nan_tokenizer_seconds": lambda value: value["judge_costs"].__setitem__("tokenizer_load_seconds", float("nan")),
            "negative_tokenizer_gpu": lambda value: value["judge_costs"].__setitem__("tokenizer_gpu_hours", -0.1),
            "nan_tokenizer_gpu": lambda value: value["judge_costs"].__setitem__("tokenizer_gpu_hours", float("nan")),
            "positive_tokenizer_gpu": lambda value: value["judge_costs"].__setitem__("tokenizer_gpu_hours", 0.1),
            "negative_fixed_share": lambda value: value["judge_costs"].__setitem__("fixed_cost_per_outcome", -0.1),
            "nan_fixed_share": lambda value: value["judge_costs"].__setitem__("fixed_cost_per_outcome", float("nan")),
            "positive_fixed_share": lambda value: value["judge_costs"].__setitem__("fixed_cost_per_outcome", 0.1),
            "fixed_total": lambda value: value["judge_costs"].__setitem__("fixed_gpu_hours", 1.0),
            "negative_fixed": lambda value: value["judge_costs"].__setitem__("fixed_gpu_hours", -0.02),
            "nan_fixed": lambda value: value["judge_costs"].__setitem__("fixed_gpu_hours", float("nan")),
            "nonnumeric_fixed": lambda value: value["judge_costs"].__setitem__("fixed_gpu_hours", "0.02"),
            "nonnumeric_outcome_fixed": lambda value: value["pair_outcomes"][0].__setitem__("fixed_judging_cost", "0.00001"),
            "negative_outcome_cost": lambda value: value["pair_outcomes"][0].__setitem__("judging_cost", -1.0),
            "nonnumeric_total": lambda value: value["judge_costs"].__setitem__("total_gpu_hours", "0.06"),
            "total": lambda value: value.__setitem__("measured_final_judging_gpu_hours", 1.0),
            "win_rate": lambda value: value.__setitem__("win_rate", 1.0),
        }
        for name, mutate in cases.items():
            with self.subTest(case=name):
                evaluation = copy.deepcopy(self.result)
                mutate(evaluation)
                with self.assertRaises(ValueError):
                    validate_synthetic(evaluation)

    def test_verdict_raw_output_and_batch_membership_cannot_be_rewritten(self):
        def parseable_invalid(evaluation):
            raw = json.dumps({"answer": "A", "reasoning": "tampered"})
            evaluation["pair_outcomes"][1]["raw_output"] = raw
            evaluation["pair_outcomes"][1]["raw_output_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()

        def unequal_batch_shares(evaluation):
            first, second = evaluation["pair_outcomes"][:2]
            delta = 0.001
            first["generation_judging_cost"] += delta
            first["judging_cost"] += delta
            second["generation_judging_cost"] -= delta
            second["judging_cost"] -= delta

        cases = {
            "valid_verdict": lambda value: value["pair_outcomes"][0].__setitem__("verdict", "trained_loss"),
            "valid_call_flag": lambda value: value["pair_outcomes"][0].__setitem__("judge_called", False),
            "parseable_invalid": parseable_invalid,
            "batch_membership": lambda value: value["judge_batches"][0]["pair_ids"].__setitem__(0, "pair-0002"),
            "unequal_batch_shares": unequal_batch_shares,
            "judge_revision": lambda value: value["judge"].__setitem__("revision", "c" * 40),
        }
        for name, mutate in cases.items():
            with self.subTest(case=name):
                evaluation = copy.deepcopy(self.result)
                mutate(evaluation)
                with self.assertRaises(ValueError):
                    validate_synthetic(evaluation)

    def test_method_and_run_id_do_not_change_common_judge_protocol(self):
        other_config = make_run_config(
            self.root / "other_run", self.manifest_reference, self.sft_adapter, self.dpo_adapter,
            run_id="run-b", method="update_risk",
        )
        other, _, _ = execute_synthetic(other_config)
        self.assertEqual(other["evaluation_manifest"], self.result["evaluation_manifest"])
        self.assertEqual(other["judge"], self.result["judge"])
        self.assertEqual(other["sampling"], self.result["sampling"])
        self.assertEqual(other["judge_sampling_seed"], self.result["judge_sampling_seed"])
        self.assertEqual(other["position_seed"], self.result["position_seed"])
        self.assertEqual(
            [(row["pair_id"], row["position"], row["raw_output"]) for row in other["pair_outcomes"]],
            [(row["pair_id"], row["position"], row["raw_output"]) for row in self.result["pair_outcomes"]],
        )

    def test_prepopulated_unattested_sft_initialization_fails_closed(self):
        root = self.root / "forged_initialization"
        base_dir = root / "base"
        write_json(base_dir / "config.json", {"synthetic": True})
        metadata_path = root / "sft_metadata.json"
        write_json(metadata_path, {"synthetic": True})
        kwargs = {
            "work_dir": str(root.resolve()),
            "base_model": {"path": str(base_dir.resolve()), "revision": BASE_REVISION},
            "sft_adapter": copy.deepcopy(self.sft_adapter),
            "shared_sft_metadata": {
                "path": str(metadata_path.resolve()), "sha256": sha256_file(metadata_path),
            },
        }
        destination = _shared_sft_initialization_path(kwargs)
        destination.mkdir(parents=True)
        (destination / "pytorch_model.bin").write_bytes(b"forged-prepopulated-initialization")
        with self.assertRaisesRegex(ValueError, "missing or partial"):
            _materialize_shared_sft(kwargs)

    def test_response_generation_protocol_batches_adapters_and_costs(self):
        generation, engines, sampling_calls = generate_synthetic_response_pair(
            self.root / "response_protocol", self.manifest_reference,
            self.sft_adapter, self.dpo_adapter,
        )
        expected_sampling = {
            "seed": 55, "min_tokens": 10, "max_tokens": 2048,
            "temperature": 1.0, "repetition_penalty": 1.1,
            "top_p": 0.9, "top_k": 50, "stop": ["<|im_end|>"],
            "stop_token_ids": [0], "include_stop_str_in_output": False,
            "skip_special_tokens": True, "n": 1,
        }
        self.assertEqual(sampling_calls, [expected_sampling, expected_sampling])
        self.assertEqual([engine.side for engine in engines], ["trained", "base"])
        self.assertEqual(engines[0].sft_initialization, engines[1].sft_initialization)
        full_prompt = FakeTokenizer().apply_chat_template(
            synthetic_pairs()[2]["prompt"], tokenize=True, add_generation_prompt=True,
        )
        for engine in engines:
            self.assertEqual(len(engine.generate_calls), 64)
            self.assertTrue(all(len(call["prompts"]) == 32 for call in engine.generate_calls))
            self.assertTrue(all(call["sampling_params"] == expected_sampling for call in engine.generate_calls))
            actual_prompt = engine.generate_calls[0]["prompts"][2]["prompt_token_ids"]
            self.assertEqual(actual_prompt, full_prompt[-6144:])
            expected_lora = {"dpo_path": self.dpo_adapter["path"]} if engine.side == "trained" else None
            self.assertTrue(all(call["lora_request"] == expected_lora for call in engine.generate_calls))
            self.assertTrue(all(call["use_tqdm"] is False for call in engine.generate_calls))

        for side in ("trained", "base"):
            evidence = read_json(generation[f"{side}_response_generation"]["path"])
            response_path = Path(evidence["responses"]["path"])
            rows = [json.loads(line) for line in response_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 2048)
            self.assertEqual(rows[0]["response"], f"{side} response 0000")
            self.assertEqual(rows[2]["original_prompt_tokens"], len(full_prompt))
            self.assertEqual(rows[2]["prompt_tokens"], 6144)
            self.assertTrue(all(row["output_tokens"] == 10 for row in rows))
            self.assertEqual(len(evidence["generation_batches"]), 64)
            costs = evidence["generation_costs"]
            self.assertAlmostEqual(costs["model_load_gpu_hours"], 0.01)
            self.assertAlmostEqual(costs["generation_gpu_hours"], 0.64)
            self.assertAlmostEqual(costs["model_unload_gpu_hours"], 0.01)
            self.assertAlmostEqual(costs["total_gpu_hours"], 0.66)
            self.assertAlmostEqual(evidence["measured_response_generation_gpu_hours"], 0.66)
        self.assertAlmostEqual(generation["response_generation_costs"]["model_load_gpu_hours"], 0.02)
        self.assertAlmostEqual(generation["response_generation_costs"]["generation_gpu_hours"], 1.28)
        self.assertAlmostEqual(generation["response_generation_costs"]["model_unload_gpu_hours"], 0.02)
        self.assertAlmostEqual(generation["response_generation_costs"]["total_gpu_hours"], 1.32)

    def test_response_generation_provenance_and_cost_attacks_fail_closed(self):
        generation, _, _ = generate_synthetic_response_pair(
            self.root / "response_attacks", self.manifest_reference,
            self.sft_adapter, self.dpo_adapter,
        )
        trained = read_json(generation["trained_response_generation"]["path"])
        base = read_json(generation["base_response_generation"]["path"])
        validate_response_generation(trained, side="trained", manifest=self.manifest)
        validate_response_generation(base, side="base", manifest=self.manifest)

        for source_field in ("training_metrics", "shared_sft_metadata"):
            for field, value in (
                ("base_model_path", str((self.root / "different_base").resolve())),
                ("base_model_revision", "c" * 40),
            ):
                with self.subTest(source=source_field, field=field):
                    evidence = copy.deepcopy(trained)
                    path = Path(evidence[source_field]["path"])
                    original = read_json(path)
                    changed = copy.deepcopy(original)
                    changed[field] = value
                    try:
                        write_json(path, changed)
                        evidence[source_field]["sha256"] = sha256_file(path)
                        with self.assertRaisesRegex(ValueError, "base path/revision"):
                            validate_response_generation(evidence, side="trained", manifest=self.manifest)
                    finally:
                        write_json(path, original)

        evidence = copy.deepcopy(trained)
        metrics_path = Path(evidence["training_metrics"]["path"])
        metrics = read_json(metrics_path)
        original_metrics = copy.deepcopy(metrics)
        metrics["dpo_adapter"] = copy.deepcopy(self.sft_adapter)
        try:
            write_json(metrics_path, metrics)
            evidence["training_metrics"]["sha256"] = sha256_file(metrics_path)
            with self.assertRaisesRegex(ValueError, "DPO adapter differs"):
                validate_response_generation(evidence, side="trained", manifest=self.manifest)
        finally:
            write_json(metrics_path, original_metrics)

        evidence = copy.deepcopy(base)
        evidence["dpo_adapter"] = copy.deepcopy(self.dpo_adapter)
        with self.assertRaisesRegex(ValueError, "DPO adapter disabled"):
            validate_response_generation(evidence, side="base", manifest=self.manifest)

        for field, value in (
            ("model_load_gpu_hours", -1.0),
            ("generation_gpu_hours", float("nan")),
            ("model_unload_gpu_hours", "0.01"),
        ):
            with self.subTest(cost=field):
                evidence = copy.deepcopy(trained)
                evidence["generation_costs"][field] = value
                with self.assertRaises(ValueError):
                    validate_response_generation(evidence, side="trained", manifest=self.manifest)

    def test_synthetic_execution_never_calls_default_factories(self):
        self.llm_mock.assert_not_called()
        self.tokenizer_mock.assert_not_called()
        self.sampling_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
