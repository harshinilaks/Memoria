"""Core memory: a small, token-capped set per repository that is loaded into every
session, so agents start with the most-used knowledge without having to ask for it."""

import logging
from dataclasses import dataclass

from sqlalchemy.orm import Session

from memoria.database.models import Memory, MemoryType
from memoria.lifecycle.policy import LifecyclePolicy
from memoria.lifecycle.scoring import effective_importance
from memoria.memory.repository import MemoryRepository
from memoria.retrieval.tokens import TokenCounter, render_memory

logger = logging.getLogger(__name__)


def uses(memory: Memory) -> int:
    """How often a memory has proved useful: recalls, re-confirmations and verification."""
    return (memory.access_count or 0) + (memory.reinforcement_count or 0) + (2 if memory.verified_at else 0)


def _priority(memory: Memory, policy: LifecyclePolicy) -> tuple:
    return (uses(memory), effective_importance(memory, policy), memory.updated_at, memory.id)


def fit(memories: list[Memory], counter: TokenCounter, budget: int) -> tuple[list[Memory], int, int]:
    """Greedy fill in the given order. Returns (selected, tokens used, omitted)."""
    selected, used = [], 0
    for memory in memories:
        tokens = counter.count(render_memory(memory) + "\n")
        if used + tokens <= budget:
            selected.append(memory)
            used += tokens
    return selected, used, len(memories) - len(selected)


@dataclass
class CoreRefresh:
    promoted: list[Memory]
    demoted: list[Memory]
    core: list[Memory]
    total_tokens: int


class CoreMemoryService:
    def __init__(self, db: Session, policy: LifecyclePolicy, counter: TokenCounter):
        self.db = db
        self.repository = MemoryRepository(db)
        self.policy = policy
        self.counter = counter

    def get(self, namespace: str, repository_id: str | None, budget: int) -> tuple[list[Memory], int, int]:
        """Core memories that fit `budget`, most used first. Reading core memory does not
        count as a use, otherwise the core set would only ever reinforce itself."""
        memories = sorted(
            self.repository.in_repository(namespace, repository_id, core_only=True),
            key=lambda m: _priority(m, self.policy),
            reverse=True,
        )
        return fit(memories, self.counter, budget)

    def refresh(
        self, namespace: str, repository_id: str | None, budget: int, min_uses: int, dry_run: bool = True
    ) -> CoreRefresh:
        """Recompute the core set: active non-hypothesis memories with at least `min_uses`
        uses, most used first, within `budget`. Current core memories (including manually
        pinned ones) stay eligible regardless of uses and win ties, so the set is stable."""
        memories = self.repository.in_repository(namespace, repository_id)
        eligible = [
            m
            for m in memories
            if m.memory_type != MemoryType.HYPOTHESIS and (m.core or uses(m) >= min_uses)
        ]
        def rank(m: Memory) -> tuple:
            used_count, *rest = _priority(m, self.policy)
            return (used_count + (1 if m.core else 0), *rest)

        eligible.sort(key=rank, reverse=True)
        selected, used, _ = fit(eligible, self.counter, budget)
        chosen = {m.id for m in selected}
        promoted = [m for m in selected if not m.core]
        demoted = [m for m in memories if m.core and m.id not in chosen]
        if not dry_run and (promoted or demoted):
            for m in promoted:
                m.core = True
            for m in demoted:
                m.core = False
            self.db.commit()
            for m in [*promoted, *demoted]:
                self.db.refresh(m)
        logger.info(
            "core memory refreshed",
            extra={
                "namespace": namespace,
                "repository_id": repository_id,
                "dry_run": dry_run,
                "promoted": len(promoted),
                "demoted": len(demoted),
                "core": len(selected),
            },
        )
        return CoreRefresh(promoted, demoted, selected, used)
