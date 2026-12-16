import contextlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from budgeted_pref.io_utils import read_json, write_json
from budgeted_pref.model_loading import directory_sha256, load_sft_with_dpo_lora, resolve_sft_adapter_bundle
from budgeted_pref.sft_adapter import _train_adapter_only, sft_training_tokens_per_epoch


class AdapterArtifactTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.base = self.root / "base_snapshot"
        self.adapter = self.root / "sft_run/adapter"
        self.base.mkdir()
        self.adapter.mkdir(parents=True)
        write_json(self.base / "config.json", {"model_type": "fake"})
        (self.adapter / "adapter_model.safetensors").write_bytes(b"adapter-weights")
        (self.adapter / "tokenizer.json").write_text('{"tokenizer": true}', encoding="utf-8")
        self.revision = "a" * 40
        self.metadata_path = self.adapter.parent / "sft_adapter_metadata.json"
        self.write_metadata()
        self.config = {
            "shared_sft_adapter": str(self.adapter),
            "base_model_path": str(self.base),
            "base_model_revision": self.revision,
        }

    def tearDown(self):
        self.tmp.cleanup()

    def write_metadata(self):
        write_json(self.metadata_path, {
            "status": "completed", "checkpoint_type": "sft_adapter_only",
            "merged_checkpoint_written": False,
            "base_model_path": str(self.base.resolve()), "base_model_revision": self.revision,
            "adapter_path": str(self.adapter.resolve()),
            "sft_adapter_sha256": directory_sha256(self.adapter),
        })

    def test_adapter_metadata_and_hash_fail_closed(self):
        resolved = resolve_sft_adapter_bundle(self.config)
        self.assertEqual(resolved["checkpoint_type"], "sft_adapter_only")
        self.assertEqual(resolved["sft_adapter_sha256"], directory_sha256(self.adapter))
        self.assertEqual(resolved["base_model_revision"], self.revision)
        missing = dict(self.config)
        del missing["base_model_revision"]
        with self.assertRaisesRegex(ValueError, "base_model_revision"):
            resolve_sft_adapter_bundle(missing)
        wrong_revision = dict(self.config, base_model_revision="b" * 40)
        with self.assertRaisesRegex(ValueError, "does not match"):
            resolve_sft_adapter_bundle(wrong_revision)
        (self.adapter / "adapter_model.safetensors").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "hash does not match"):
            resolve_sft_adapter_bundle(self.config)

    def test_mock_adapter_loading_order_merges_sft_before_new_dpo_lora(self):
        events = []

        class BaseModel:
            merged_sft = False

        class SFTModel:
            def __init__(self, base):
                self.base = base

            def merge_and_unload(self):
                events.append("merge_sft")
                self.base.merged_sft = True
                return self.base

        class DPOModel:
            def __init__(self, backbone):
                self.backbone = backbone

            @contextlib.contextmanager
            def disable_adapter(self):
                # With the DPO adapter disabled, the remaining backbone is merged SFT.
                assert self.backbone.merged_sft
                events.append("disable_dpo_leaves_merged_sft")
                yield

        base_model = BaseModel()
        tokenizer = types.SimpleNamespace(name="tokenizer")

        class FastLanguageModel:
            @staticmethod
            def from_pretrained(**kwargs):
                events.append("load_base")
                assert kwargs["model_name"] == str(self.base.resolve())
                return base_model, tokenizer

            @staticmethod
            def get_peft_model(model, **kwargs):
                events.append("add_new_dpo_lora")
                assert model.merged_sft
                assert kwargs == {"random_state": 13}
                return DPOModel(model)

        class PeftModel:
            @staticmethod
            def from_pretrained(model, adapter_path):
                events.append("load_sft_adapter")
                assert model is base_model
                assert Path(adapter_path) == self.adapter.resolve()
                return SFTModel(model)

        modules = {
            "unsloth": types.ModuleType("unsloth"), "peft": types.ModuleType("peft"),
        }
        modules["unsloth"].FastLanguageModel = FastLanguageModel
        modules["peft"].PeftModel = PeftModel
        load_config = types.SimpleNamespace(max_seq_length=64, dtype=None, load_in_4bit=False)
        lora_config = types.SimpleNamespace(model_dump=lambda: {"random_state": 13})
        with patch.dict(sys.modules, modules):
            model, loaded_tokenizer, provenance = load_sft_with_dpo_lora(self.config, load_config, lora_config)
        self.assertEqual(events, ["load_base", "load_sft_adapter", "merge_sft", "add_new_dpo_lora"])
        self.assertIs(loaded_tokenizer, tokenizer)
        self.assertIn("in_memory_merged_sft", provenance["reference_mode"])
        with model.disable_adapter():
            pass
        self.assertEqual(events[-1], "disable_dpo_leaves_merged_sft")

    def test_legacy_merged_path_still_uses_original_loader(self):
        events = []
        sentinel = object()
        tokenizer = object()
        modules = {name: types.ModuleType(name) for name in (
            "tuning", "tuning.training", "tuning.training.common",
        )}

        def legacy_loader(path, load_config, lora_config):
            events.append(path)
            return sentinel, tokenizer

        modules["tuning.training.common"].load_lora_model = legacy_loader
        with patch.dict(sys.modules, modules):
            model, loaded_tokenizer, provenance = load_sft_with_dpo_lora(
                {"model_path": "legacy-merged"}, object(), object(),
            )
        self.assertIs(model, sentinel)
        self.assertIs(loaded_tokenizer, tokenizer)
        self.assertEqual(events, ["legacy-merged"])
        self.assertEqual(provenance["checkpoint_type"], "merged_sft")

    def test_sft_token_accounting_uses_tokenized_nonpadding_inputs(self):
        trainer = types.SimpleNamespace(train_dataset=[
            {"input_ids": [1, 2, 3]}, {"input_ids": [4, 5]},
        ])
        self.assertEqual(sft_training_tokens_per_epoch(trainer), 5)
        with self.assertRaisesRegex(ValueError, "input_ids"):
            sft_training_tokens_per_epoch(types.SimpleNamespace(train_dataset=[{"text": "not tokenized"}]))

    def test_mock_sft_flow_saves_only_adapter_and_complete_cost_metadata(self):
        events = []
        output_dir = self.root / "adapter_training_output"

        class Model:
            def save_pretrained(self, path):
                events.append("save_adapter")
                target = Path(path)
                target.mkdir(parents=True, exist_ok=True)
                (target / "adapter_model.safetensors").write_bytes(b"trained-adapter")

            def save_pretrained_merged(self, *args, **kwargs):
                raise AssertionError("adapter-only SFT must not save a merged model")

        class Tokenizer:
            def save_pretrained(self, path):
                events.append("save_tokenizer")
                (Path(path) / "tokenizer.json").write_text("{}", encoding="utf-8")

        class TrainingArguments:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class Trainer:
            def __init__(self, **kwargs):
                events.append("construct_original_trainer")
                self.train_dataset = [{"input_ids": [1, 2, 3]}, {"input_ids": [4, 5]}]
                self.args = kwargs["args"]

            def train(self):
                events.append("train")
                return types.SimpleNamespace(metrics={"train_runtime": 1.25, "train_loss": 0.5})

        modules = {name: types.ModuleType(name) for name in (
            "unsloth", "transformers", "trl", "tuning", "tuning.data",
            "tuning.data.train_dataset", "tuning.training", "tuning.training.common",
            "tuning.utils", "tuning.utils.utils",
        )}
        modules["unsloth"].is_bfloat16_supported = lambda: True
        modules["transformers"].TrainingArguments = TrainingArguments
        modules["trl"].SFTTrainer = Trainer
        modules["tuning.data.train_dataset"].get_train_dataset = lambda config: {"train": [{"text": "example"}]}
        modules["tuning.training.common"].load_lora_model = lambda *args: (Model(), Tokenizer())

        def save_results(*args):
            events.append("original_save_run_results")

        modules["tuning.training.common"].save_run_results = save_results
        modules["tuning.utils.utils"].apply_chat_template = lambda tokenizer, dataset, name: dataset
        modules["tuning.utils.utils"].chat_template_func = lambda tokenizer, name: tokenizer
        run_config = types.SimpleNamespace(
            output_dir=str(output_dir), run_name="fake_sft", model_name="fake",
            dataset_config=types.SimpleNamespace(dataset="fake", train_size=2),
        )
        lora = types.SimpleNamespace(model_dump=lambda: {"r": 16})
        load = types.SimpleNamespace(max_seq_length=32, model_dump=lambda: {"max_seq_length": 32})
        training = types.SimpleNamespace(
            num_train_epochs=2, trainer_kwargs=lambda: {"learning_rate": 5e-5},
            model_dump=lambda: {"num_train_epochs": 2},
        )
        with patch.dict(sys.modules, modules):
            metadata = _train_adapter_only(
                run_config, lora, load, training, base_path=self.base.resolve(),
                base_revision=self.revision, gpu_count=2, results_csv=None,
            )
        self.assertNotIn("save_pretrained_merged", events)
        self.assertEqual(events[-4:], ["train", "save_adapter", "save_tokenizer", "original_save_run_results"])
        self.assertEqual(metadata["training_tokens_per_epoch"], 5)
        self.assertEqual(metadata["training_tokens"], 10)
        self.assertEqual(metadata["gpu_count"], 2)
        self.assertFalse(metadata["merged_checkpoint_written"])
        self.assertEqual(metadata["sft_adapter_sha256"], directory_sha256(output_dir / "adapter"))
        self.assertEqual(metadata["base_model_revision"], self.revision)
        self.assertGreater(metadata["measured_total_gpu_hours"], 0.0)
        self.assertEqual(metadata["trainer_metrics"]["train_loss"], 0.5)
        self.assertEqual(read_json(output_dir / "sft_adapter_metadata.json"), metadata)
        # The saved bundle is immediately consumable by the common downstream resolver.
        resolved = resolve_sft_adapter_bundle({
            "shared_sft_adapter": str(output_dir / "adapter"),
            "base_model_path": str(self.base), "base_model_revision": self.revision,
        })
        self.assertEqual(resolved["sft_adapter_sha256"], metadata["sft_adapter_sha256"])


if __name__ == "__main__":
    unittest.main()
