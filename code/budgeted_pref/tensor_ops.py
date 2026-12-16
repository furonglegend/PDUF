"""Small tensor operations shared by soft DPO and sensitivity extraction."""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn.functional as F


def response_logprobs(logits: torch.Tensor, input_ids: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum token log-probabilities only where labels are unmasked."""
    if logits.ndim != 3 or input_ids.shape != labels.shape or input_ids.shape != logits.shape[:2]:
        raise ValueError("Expected logits [B,T,V] and matching input_ids/labels [B,T]")
    target = input_ids[:, 1:]
    mask = labels[:, 1:] != -100
    # Only response positions need a vocabulary softmax. Materializing float32
    # log-probabilities for every prompt position can require several GB on
    # long-context pairs without changing any response-token probability.
    batch_indices = mask.nonzero(as_tuple=True)[0]
    selected_logits = logits[:, :-1, :][mask]
    selected_targets = target[mask]
    if selected_targets.numel() == 0:
        raise ValueError("Response log-probabilities require at least one unmasked target")
    log_probs = F.log_softmax(selected_logits.float(), dim=-1)
    gathered = log_probs.gather(-1, selected_targets.unsqueeze(-1)).squeeze(-1)
    sums = gathered.new_zeros(logits.shape[0]).index_add(0, batch_indices, gathered)
    return sums, mask.sum(dim=1)


def selected_response_logprobs(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    position_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum response log-probabilities from logits computed only at positions."""
    if (
        logits.ndim != 3
        or positions.shape != position_mask.shape
        or positions.shape != logits.shape[:2]
        or input_ids.shape[0] != logits.shape[0]
        or positions.dtype != torch.long
        or position_mask.dtype != torch.bool
    ):
        raise ValueError("Expected selected logits [B,N,V] with matching long positions and boolean mask")
    batch_indices, column_indices = position_mask.nonzero(as_tuple=True)
    if batch_indices.numel() == 0:
        raise ValueError("Selected response log-probabilities require at least one position")
    selected_positions = positions[position_mask]
    selected_targets = input_ids[batch_indices, selected_positions + 1]
    selected_logits = logits[batch_indices, column_indices]
    log_probs = F.log_softmax(selected_logits.float(), dim=-1)
    gathered = log_probs.gather(-1, selected_targets.unsqueeze(-1)).squeeze(-1)
    sums = gathered.new_zeros(logits.shape[0]).index_add(0, batch_indices, gathered)
    return sums, position_mask.sum(dim=1)


def dpo_logit(policy_a: torch.Tensor, policy_b: torch.Tensor, reference_a: torch.Tensor, reference_b: torch.Tensor, beta: float) -> torch.Tensor:
    return beta * ((policy_a - reference_a) - (policy_b - reference_b))


def soft_preference_losses(logits: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Cross-entropy preference loss for q=P(canonical A preferred)."""
    q = q.to(device=logits.device, dtype=logits.dtype)
    return -(q * F.logsigmoid(logits) + (1.0 - q) * F.logsigmoid(-logits))


def flat_gradient_norm(gradients: Iterable[torch.Tensor]) -> torch.Tensor:
    gradients = list(gradients)
    if not gradients:
        raise ValueError("No gradients")
    return torch.sqrt(sum((g.detach().float().reshape(-1) ** 2).sum() for g in gradients))


def random_project_gradients(
    gradients: list[torch.Tensor], parameter_ids: list[int], projection_dim: int, seed: int
) -> torch.Tensor:
    """Gaussian random projections with shared, parameter-specific randomness.

    Resetting generators by parameter/projection IDs makes the projection matrix
    identical across pairs without storing its dense entries.
    """
    if projection_dim <= 0 or len(gradients) != len(parameter_ids):
        raise ValueError("Invalid projection dimensions or parameter IDs")
    outputs = []
    for projection_index in range(projection_dim):
        value = None
        for gradient, parameter_id in zip(gradients, parameter_ids):
            generator = torch.Generator(device=gradient.device)
            generator.manual_seed(seed + 1000003 * parameter_id + 9176 * projection_index)
            random = torch.randn(gradient.shape, generator=generator, device=gradient.device, dtype=gradient.dtype)
            term = (gradient.float() * random.float()).sum() / projection_dim ** 0.5
            value = term if value is None else value + term
        outputs.append(value)
    return torch.stack(outputs)
