"""Budget-constrained, redundancy-aware selection of retrieved memories.

Greedy maximal marginal relevance (MMR): at each step pick the candidate that fits the
remaining token budget and maximises

    (1 - diversity) * relevance - diversity * max cosine similarity to already-selected

`diversity=0` takes candidates in relevance order, skipping any that no longer fit.
Greedy selection is not an optimal knapsack: one large, highly relevant memory can use
budget that two smaller ones would have shared.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np

T = TypeVar("T")


@dataclass
class Candidate(Generic[T]):
    item: T
    relevance: float
    tokens: int
    vector: Sequence[float] | np.ndarray | None = None


@dataclass
class Selection(Generic[T]):
    selected: list[Candidate[T]]
    total_tokens: int
    omitted_for_budget: int


def _unit(vector: Sequence[float] | np.ndarray | None) -> np.ndarray | None:
    if vector is None:
        return None
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else None


def select(
    candidates: Sequence[Candidate[T]],
    max_items: int,
    token_budget: int | None = None,
    diversity: float = 0.0,
) -> Selection[T]:
    """`candidates` must be sorted by relevance, best first; ties keep that order."""
    if not 0.0 <= diversity <= 1.0:
        raise ValueError("diversity must be between 0 and 1")
    pool = list(candidates)
    units = [_unit(c.vector) for c in pool]
    redundancy = [0.0] * len(pool)
    remaining = list(range(len(pool)))
    chosen: list[int] = []
    used = 0

    while remaining and len(chosen) < max_items:
        best, best_value = None, -np.inf
        for i in remaining:
            if token_budget is not None and used + pool[i].tokens > token_budget:
                continue
            value = (1 - diversity) * pool[i].relevance - diversity * redundancy[i]
            if value > best_value:
                best, best_value = i, value
        if best is None:
            break
        chosen.append(best)
        remaining.remove(best)
        used += pool[best].tokens
        if diversity and units[best] is not None:
            for i in remaining:
                if units[i] is not None:
                    redundancy[i] = max(redundancy[i], float(units[i] @ units[best]))

    omitted = 0
    if token_budget is not None and len(chosen) < max_items:
        omitted = sum(1 for i in remaining if used + pool[i].tokens > token_budget)
    return Selection([pool[i] for i in chosen], used, omitted)
