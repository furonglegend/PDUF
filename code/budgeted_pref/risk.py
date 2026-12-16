"""Local DPO update-risk scores and posterior risk-reduction estimates."""

from __future__ import annotations

import math


def _probability(q: float) -> float:
    q = float(q)
    if not math.isfinite(q) or not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be finite and in [0, 1], got {q}")
    return q


def update_risk(q: float, sensitivity: float) -> float:
    """E[(Y-q)^2 | E] ||grad z||^2 for a calibrated Bernoulli label."""
    q = _probability(q)
    sensitivity = float(sensitivity)
    if not math.isfinite(sensitivity) or sensitivity < 0:
        raise ValueError("sensitivity must be finite and nonnegative")
    return q * (1.0 - q) * sensitivity * sensitivity


def beta_expected_label_variance(a: float, b: float, information_weight: float = 1.0) -> float:
    """Expected q'(1-q') after a weighted Bernoulli observation.

    This is a local controller approximation, not a guarantee about final model
    quality. a and b are the current Beta posterior parameters.
    """
    if min(a, b) <= 0 or information_weight <= 0:
        raise ValueError("Beta parameters and information_weight must be positive")
    n = a + b
    q = a / n
    return q * (1.0 - q) * n * (n + 2.0 * information_weight) / (n + information_weight) ** 2


def risk_reduction_per_cost(
    q: float,
    sensitivity: float,
    cost: float,
    a: float,
    b: float,
    information_weight: float = 1.0,
    selection_cost: float = 0.0,
) -> tuple[float, float]:
    """Return (expected absolute risk reduction, reduction / total cost).

    The local proxy preserves the evidence concentration n=a+b from raw votes
    plus prior pseudo-counts, but resets its mean to calibrated q using
    alpha=n*q and beta=n*(1-q). It does not guarantee final model quality.
    """
    q = _probability(q)
    total_cost = float(cost) + float(selection_cost)
    if not math.isfinite(total_cost) or total_cost <= 0:
        raise ValueError("Action cost plus selection cost must be positive")
    sensitivity = float(sensitivity)
    if not math.isfinite(sensitivity) or sensitivity < 0:
        raise ValueError("sensitivity must be finite and nonnegative")
    a, b, information_weight = float(a), float(b), float(information_weight)
    if not all(math.isfinite(value) for value in (a, b, information_weight)) or min(a, b) <= 0 or information_weight <= 0:
        raise ValueError("Beta parameters and information_weight must be finite and positive")
    n = a + b
    if not math.isfinite(n):
        raise ValueError("Beta evidence concentration must be finite")
    if q in (0.0, 1.0):
        return 0.0, 0.0
    alpha, beta = n * q, n * (1.0 - q)
    expected_variance = beta_expected_label_variance(alpha, beta, information_weight)
    reduction = q * (1.0 - q) - expected_variance
    absolute = sensitivity * sensitivity * reduction
    return absolute, absolute / total_cost


def strong_static_update_risk_per_cost(
    q: float,
    sensitivity: float,
    cost: float,
    selection_cost: float = 0.0,
) -> tuple[float, float]:
    """Strong-only static risk without the posterior evidence discount."""
    q = _probability(q)
    total_cost = float(cost) + float(selection_cost)
    if not math.isfinite(total_cost) or total_cost <= 0:
        raise ValueError("Action cost plus selection cost must be positive")
    sensitivity = float(sensitivity)
    if not math.isfinite(sensitivity) or sensitivity < 0:
        raise ValueError("sensitivity must be finite and nonnegative")
    absolute = sensitivity * sensitivity * q * (1.0 - q)
    return absolute, absolute / total_cost


def sharp_acquisition(dpo_logit: float, weighted: bool = False) -> float:
    """SHARP acquisition from the two possible hard-label DPO gradients.

    If v=grad(z), the two loss-gradient norms are sigmoid(-z)*||v|| and
    sigmoid(z)*||v||. W-SHARP uses p=sigmoid(z); SHARP uses p=0.5. The norm
    cancels. Repeated-vote use in this repository is an adapted baseline.
    """
    z = float(dpo_logit)
    if not math.isfinite(z):
        raise ValueError("dpo_logit must be finite")
    if not weighted:
        # coth(|z|/2), evaluated without overflow and with a finite trace cap.
        denominator = max(1e-12, -math.expm1(-abs(z)))
        return 2.0 / denominator - 1.0
    p = _probability(1.0 / (1.0 + math.exp(-z))) if abs(z) < 700 else (1.0 if z > 0 else 0.0)
    g1 = 1.0 / (1.0 + math.exp(z)) if z >= 0 else 1.0 - 1.0 / (1.0 + math.exp(-z))
    g2 = p
    mean = p * g1 + (1.0 - p) * g2
    variance = p * (1.0 - p) * (g1 - g2) ** 2
    return mean / max(1e-12, math.sqrt(variance))
