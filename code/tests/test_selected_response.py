import types
import unittest

import torch

from budgeted_pref.soft_dpo import policy_response_logprobs
from budgeted_pref.tensor_ops import response_logprobs


class SelectedLogitModel(torch.nn.Module):
    def __init__(self, length, vocab):
        super().__init__()
        self.full_logits = torch.nn.Parameter(torch.randn(1, length, vocab))

    def forward(self, input_ids, attention_mask=None, use_cache=False, logits_to_keep=None):
        batch, length = input_ids.shape
        logits = self.full_logits.expand(batch, -1, -1)
        if logits_to_keep is not None:
            if not isinstance(logits_to_keep, int):
                raise AssertionError("The Unsloth-compatible path must use an integer suffix length")
            logits = logits[:, -logits_to_keep:, :]
        return types.SimpleNamespace(logits=logits)


class SelectedResponseTests(unittest.TestCase):
    def test_ragged_batch_matches_dense_values_and_gradients(self):
        torch.manual_seed(19)
        input_ids = torch.randint(0, 7, (2, 6))
        labels = torch.tensor([
            [-100, -100, 2, 3, -100, -100],
            [-100, -100, -100, 4, 5, 6],
        ])
        batch = {
            "a_input_ids": input_ids,
            "a_labels": labels,
            "a_attention_mask": torch.ones_like(input_ids),
        }
        selected_model = SelectedLogitModel(6, 7)
        dense_model = SelectedLogitModel(6, 7)
        dense_model.load_state_dict(selected_model.state_dict())
        selected, selected_counts = policy_response_logprobs(selected_model, batch, "a", torch.device("cpu"))
        dense, dense_counts = response_logprobs(
            dense_model(input_ids).logits, input_ids, labels,
        )
        self.assertTrue(torch.allclose(selected, dense))
        self.assertTrue(torch.equal(selected_counts, dense_counts))
        selected.sum().backward()
        dense.sum().backward()
        self.assertTrue(torch.allclose(selected_model.full_logits.grad, dense_model.full_logits.grad))


if __name__ == "__main__":
    unittest.main()
