import math
import unittest

import torch

from budgeted_pref.tensor_ops import (
    dpo_logit, flat_gradient_norm, random_project_gradients, response_logprobs,
    selected_response_logprobs, soft_preference_losses,
)


class TensorTests(unittest.TestCase):
    def test_response_logprobs_mask_prompt_and_padding(self):
        logits = torch.log(torch.tensor([[[0.2, 0.8], [0.6, 0.4], [0.4, 0.6]]]))
        input_ids = torch.tensor([[0, 1, 0]])
        labels = torch.tensor([[-100, 1, 0]])
        values, counts = response_logprobs(logits, input_ids, labels)
        self.assertAlmostEqual(values.item(), math.log(0.8) + math.log(0.6), places=6)
        self.assertEqual(counts.item(), 2)

    def test_response_logprobs_match_dense_softmax_and_gradient(self):
        torch.manual_seed(7)
        logits = torch.randn(1, 6, 11, dtype=torch.float32, requires_grad=True)
        input_ids = torch.randint(0, 11, (1, 6))
        labels = torch.tensor([[-100, -100, 3, 4, -100, 5]])
        values, counts = response_logprobs(logits, input_ids, labels)
        dense = torch.log_softmax(logits[:, :-1, :], dim=-1)
        expected = dense[0, torch.tensor([1, 2, 4]), input_ids[0, torch.tensor([2, 3, 5])]].sum()
        self.assertTrue(torch.allclose(values, expected))
        self.assertEqual(counts.item(), 3)
        gradient, = torch.autograd.grad(values, logits, retain_graph=True)
        expected_gradient, = torch.autograd.grad(expected, logits)
        self.assertTrue(torch.allclose(gradient, expected_gradient))

    def test_soft_loss_and_derivative(self):
        logit = torch.tensor([0.0], requires_grad=True)
        q = torch.tensor([0.8])
        loss = soft_preference_losses(logit, q)
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        loss.backward()
        self.assertAlmostEqual(logit.grad.item(), -0.3, places=6)
        hard_zero = soft_preference_losses(torch.tensor([2.0]), torch.tensor([0.0]))
        hard_one = soft_preference_losses(torch.tensor([2.0]), torch.tensor([1.0]))
        self.assertGreater(hard_zero.item(), hard_one.item())

    def test_dpo_logit(self):
        value = dpo_logit(torch.tensor(2.0), torch.tensor(0.5), torch.tensor(1.0), torch.tensor(0.25), 0.1)
        self.assertAlmostEqual(value.item(), 0.075)

    def test_gradient_norm_and_random_projection(self):
        gradients = [torch.tensor([3.0, 4.0]), torch.tensor([12.0])]
        self.assertAlmostEqual(flat_gradient_norm(gradients).item(), 13.0)
        first = random_project_gradients(gradients, [0, 1], 8, 123)
        second = random_project_gradients(gradients, [0, 1], 8, 123)
        different = random_project_gradients(gradients, [0, 1], 8, 124)
        self.assertEqual(first.shape, (8,))
        self.assertTrue(torch.equal(first, second))
        self.assertFalse(torch.equal(first, different))
        self.assertTrue(torch.isfinite(first).all())


if __name__ == "__main__":
    unittest.main()
