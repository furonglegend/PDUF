"""Adapted strong-vote acquisition from fixed projected LoRA gradients.

This is not the official ActiveDPO pair-selection algorithm. Projections are
fixed for one allocation round and every action appends one strong-judge vote.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .io_utils import read_jsonl


def load_normalized_projections(
    path: str | Path,
    pair_ids: set[str],
    expected_dim: int,
    expected_seed: int,
) -> dict[str, np.ndarray]:
    """Fail closed on exact-only, inconsistent, or incomplete projections."""
    rows = list(read_jsonl(path))
    seen = set()
    dimensions = set()
    seeds = set()
    vectors = {}
    for row in rows:
        pair_id = str(row.get("pair_id"))
        if pair_id in seen or pair_id not in pair_ids:
            raise ValueError(f"Duplicate or unknown projection pair_id {pair_id}")
        seen.add(pair_id)
        if row.get("mode") != "projected" or "projection" not in row:
            raise ValueError("active_dpo_strong_vote_adapted rejects exact-only projection files")
        try:
            vector = np.asarray(row["projection"], dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid projection for {pair_id}") from exc
        if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
            raise ValueError(f"Projection for {pair_id} must be a nonempty finite vector")
        if row.get("projection_dim") != vector.size:
            raise ValueError(f"Projection dimension field does not match vector for {pair_id}")
        dimensions.add(int(vector.size))
        seeds.add(row.get("projection_seed"))
        norm = float(np.linalg.norm(vector))
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError(f"Projection for {pair_id} has zero or invalid L2 norm")
        vectors[pair_id] = vector / norm
    if seen != pair_ids:
        raise ValueError(f"Projection pair coverage mismatch; missing={sorted(pair_ids - seen)}")
    if dimensions != {expected_dim}:
        raise ValueError(f"Projection dimensions {sorted(dimensions)} do not match registered {expected_dim}")
    if seeds != {expected_seed}:
        raise ValueError(f"Projection seeds {sorted(seeds, key=str)} do not match registered {expected_seed}")
    return vectors


class StrongVoteAcquisition:
    """Maintain V^-1 for V=lambda I and rank-one selected-vote updates."""

    def __init__(self, projections: dict[str, np.ndarray], regularization: float):
        if isinstance(regularization, bool):
            raise ValueError("active_dpo_lambda must be finite and positive")
        try:
            regularization = float(regularization)
        except (TypeError, ValueError) as exc:
            raise ValueError("active_dpo_lambda must be finite and positive") from exc
        if not math.isfinite(regularization) or regularization <= 0:
            raise ValueError("active_dpo_lambda must be finite and positive")
        if not projections:
            raise ValueError("Active adapted acquisition requires projections")
        self.projections = projections
        self.regularization = regularization
        self.dimension = len(next(iter(projections.values())))
        self.inverse = np.eye(self.dimension, dtype=float) / regularization
        self.update_count = 0

    def acquisition(self, pair_id: str) -> float:
        phi = self.projections[pair_id]
        value = float(phi @ self.inverse @ phi)
        if not math.isfinite(value) or value <= 0:
            raise RuntimeError("Active adapted acquisition lost positive definiteness")
        return math.sqrt(value)

    def update(self, pair_id: str) -> None:
        """Apply V+=phi phi^T via the Sherman–Morrison rank-one update."""
        phi = self.projections[pair_id]
        inverse_phi = self.inverse @ phi
        denominator = 1.0 + float(phi @ inverse_phi)
        if not math.isfinite(denominator) or denominator <= 1.0:
            raise RuntimeError("Invalid Sherman–Morrison denominator")
        self.inverse -= np.outer(inverse_phi, inverse_phi) / denominator
        self.inverse = (self.inverse + self.inverse.T) / 2.0
        self.update_count += 1
