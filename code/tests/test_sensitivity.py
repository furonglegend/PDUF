import contextlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from budgeted_pref.io_utils import read_jsonl, write_json, write_jsonl
from budgeted_pref.sensitivity import _policy_parameter_gradients, extract_sensitivities


class BackwardOnlyProduct(torch.autograd.Function):
    """Mimic Unsloth: parameter gradients exist only inside custom backward."""

    @staticmethod
    def forward(ctx, value, weight):
        ctx.value, ctx.weight = value, weight
        with torch.no_grad():
            return value * weight

    @staticmethod
    def backward(ctx, grad_output):
        value = ctx.value.detach().requires_grad_(True)
        with torch.enable_grad():
            output = value * ctx.weight
        torch.autograd.backward(output, grad_output)
        return grad_output * ctx.weight.detach(), None


class FakeModel:
    def __init__(self):
        self.parameter = torch.nn.Parameter(torch.tensor(1.0))

    def named_parameters(self):
        return [("lora.weight", self.parameter)]

    def parameters(self):
        return iter([self.parameter])

    def eval(self):
        return self

    @contextlib.contextmanager
    def disable_adapter(self):
        yield


class SensitivityTests(unittest.TestCase):
    def test_checkpoint_backward_collects_full_gradients_without_accumulation(self):
        weight = torch.nn.Parameter(torch.tensor(3.0))
        named = [("lora.weight", weight)]
        for value, expected in ((2.0, 2.0), (4.0, 4.0)):
            inputs = torch.tensor(value, requires_grad=True)
            policy = BackwardOnlyProduct.apply(inputs, weight)
            gradients = _policy_parameter_gradients(policy, named, checkpointing=True)
            self.assertEqual(float(gradients[0]), expected)
            self.assertEqual(float(weight.grad), expected)

    def test_noncheckpoint_path_keeps_autograd_grad(self):
        weight = torch.nn.Parameter(torch.tensor(3.0))
        gradients = _policy_parameter_gradients(
            weight * 5.0, [("lora.weight", weight)], checkpointing=False,
        )
        self.assertEqual(float(gradients[0]), 5.0)
        self.assertIsNone(weight.grad)

    def test_unused_error_is_compact_and_has_counts_and_boundary_names(self):
        named = [
            (f"lora.{index}", torch.nn.Parameter(torch.tensor(1.0)))
            for index in range(8)
        ]
        with self.assertRaises(RuntimeError) as raised:
            _policy_parameter_gradients(named[0][1] * 2.0, named, checkpointing=False)
        message = str(raised.exception)
        self.assertIn("7/8", message)
        self.assertIn("first=['lora.1', 'lora.2', 'lora.3']", message)
        self.assertIn("last=['lora.5', 'lora.6', 'lora.7']", message)
        self.assertNotIn("lora.4", message)

    def test_logit_mode_never_calls_autograd(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pairs = root / "pairs.jsonl"
            write_jsonl(pairs, [{"pair_id": "p1"}])
            config = {
                "model_name": "fake", "model_path": "fake", "pairs_path": str(pairs),
                "output_dir": str(root / "out"), "beta": 0.1, "seed": 13,
                "max_length": 32, "mode": "logit", "gpu_count": 2,
            }
            config_path = root / "config.json"
            write_json(config_path, config)
            tokenizer = types.SimpleNamespace(pad_token_id=0)
            model = FakeModel()
            modules = {name: types.ModuleType(name) for name in (
                "tuning", "tuning.training", "tuning.training.common",
                "tuning.training.config_training", "tuning.utils", "tuning.utils.utils",
            )}
            modules["tuning.training.common"].load_lora_model = lambda *args, **kwargs: (model, tokenizer)
            modules["tuning.training.config_training"].LoraConfig = lambda **kwargs: kwargs
            modules["tuning.training.config_training"].ModelLoadConfig = lambda **kwargs: kwargs
            modules["tuning.utils.utils"].chat_template_func = lambda value, name: value
            with patch.dict(sys.modules, modules), \
                 patch("budgeted_pref.sensitivity.set_seed", lambda seed: None), \
                 patch("budgeted_pref.sensitivity.PreferenceDataset", lambda *args: None), \
                 patch("budgeted_pref.sensitivity.TokenizedPairDataset", lambda *args: [{"pair_id": "p1"}]), \
                 patch("budgeted_pref.sensitivity.collate_examples", lambda *args: {}), \
                 patch("budgeted_pref.sensitivity.policy_response_logprobs", return_value=(torch.tensor(0.0), torch.tensor([1, 2]))), \
                 patch("budgeted_pref.sensitivity.dpo_logit", return_value=torch.tensor([0.25])), \
                 patch("torch.autograd.grad", side_effect=AssertionError("logit mode called autograd")) as gradient:
                summary = extract_sensitivities(config_path)
            gradient.assert_not_called()
            record = list(read_jsonl(root / "out/sensitivities.jsonl"))[0]
            self.assertEqual(record["mode"], "logit")
            self.assertIsNone(record["sensitivity"])
            self.assertEqual(record["gradient_numel"], 0)
            self.assertEqual(record["gradient_elapsed_seconds"], 0.0)
            self.assertEqual(summary["measured_gradient_gpu_hours"], 0.0)
            self.assertGreater(summary["measured_logit_gpu_hours"], 0.0)
            self.assertEqual(summary["gpu_count"], 2)


if __name__ == "__main__":
    unittest.main()
