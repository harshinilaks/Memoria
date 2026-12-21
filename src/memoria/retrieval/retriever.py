import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

import numpy as np
from sqlalchemy.orm import Session

from memoria.database.models import Memory, MemoryStatus, MemoryType
from memoria.lifecycle.policy import LifecyclePolicy
from memoria.lifecycle.scoring import ScoreBreakdown, score
from memoria.memory.repository import MemoryRepository
from memoria.retrieval.embeddings import EmbeddingProvider
from memoria.retrieval.selection import Candidate, select
from memoria.retrieval.tokens import CharacterTokenCounter, TokenCounter, render_memory

logger = logging.getLogger(__name__)


class RetrievalStrategy(str, Enum):
    SIMILARITY = "similarity"  # cosine similarity to the query only
    HYBRID = "hybrid"  # similarity blended with recency and importance
    RECENCY = "recency"  # most recently changed first; the query is optional


@dataclass(frozen=True)
class SearchFilters:
    repository_id: str | None = None
    session_id: str | None = None
    memory_type: MemoryType | None = None
    status: MemoryStatus = MemoryStatus.ACTIVE


@dataclass
class RetrievedMemory:
    memory: Memory
    score: float  # what results are ranked by under the chosen strategy
    similarity: float | None
    recency: float
    importance: float
    tokens: int


@dataclass
class RetrievalResult:
    results: list[RetrievedMemory]
    total_tokens: int
    omitted_for_budget: int


# Candidates fetched before re-ranking and selection, so a recent or important memory can
# outrank a slightly more similar one.
CANDIDATE_MULTIPLIER = 4
MIN_CANDIDATES = 40
MAX_CANDIDATES = 200


class MemoryRetriever:
    """Retrieval over memories in one namespace.

    1. Fetch candidates: nearest neighbours by cosine similarity, or the most recent
       memories for the `recency` strategy.
    2. Score each candidate by the strategy (`hybrid` blends similarity, recency and
       importance).
    3. Select up to `top_k` within an optional token budget, optionally penalising
       redundancy (see `memoria.retrieval.selection`).
    """

    def __init__(
        self,
        db: Session,
        embedder: EmbeddingProvider,
        policy: LifecyclePolicy = LifecyclePolicy(),
        counter: TokenCounter = CharacterTokenCounter(),
    ):
        self.db = db
        self.repository = MemoryRepository(db)
        self.embedder = embedder
        self.policy = policy
        self.counter = counter

    def search(
        self,
        namespace: str,
        query: str | None,
        top_k: int = 10,
        min_similarity: float | None = None,
        filters: SearchFilters = SearchFilters(),
        strategy: RetrievalStrategy = RetrievalStrategy.HYBRID,
        diversity: float = 0.0,
        token_budget: int | None = None,
        similarity_gap: float | None = None,
    ) -> RetrievalResult:
        if query is None and strategy is not RetrievalStrategy.RECENCY:
            raise ValueError(f"strategy '{strategy.value}' requires a query")
        pool_size = min(MAX_CANDIDATES, max(MIN_CANDIDATES, top_k * CANDIDATE_MULTIPLIER))
        query_vector = np.asarray(self.embedder.embed_query(query)) if query is not None else None

        if strategy is RetrievalStrategy.RECENCY:
            memories = self.repository.recent(
                namespace,
                status=filters.status,
                repository_id=filters.repository_id,
                session_id=filters.session_id,
                memory_type=filters.memory_type,
                limit=pool_size,
            )
            vectors = self.repository.embeddings([m.id for m in memories], self.embedder.model_name)
            pairs = [(m, _cosine(query_vector, vectors.get(m.id))) for m in memories]
            if min_similarity is not None:
                pairs = [(m, s) for m, s in pairs if s is not None and s >= min_similarity]
        else:
            pairs = self.repository.similar(
                namespace,
                query_vector.tolist(),
                self.embedder.model_name,
                status=filters.status,
                repository_id=filters.repository_id,
                session_id=filters.session_id,
                memory_type=filters.memory_type,
                min_similarity=min_similarity,
                limit=pool_size,
            )
            vectors = (
                self.repository.embeddings([m.id for m, _ in pairs], self.embedder.model_name)
                if diversity
                else {}
            )

        if similarity_gap is not None and query_vector is not None:
            pairs = _within_gap(pairs, similarity_gap)

        now = datetime.now(timezone.utc)
        candidates = []
        for memory, similarity in pairs:
            breakdown = score(memory, similarity or 0.0, now, self.policy)
            retrieved = RetrievedMemory(
                memory=memory,
                score=_relevance(strategy, breakdown),
                similarity=similarity,
                recency=breakdown.recency,
                importance=breakdown.importance,
                tokens=self.counter.count(render_memory(memory) + "\n"),
            )
            candidates.append(Candidate(retrieved, retrieved.score, retrieved.tokens, vectors.get(memory.id)))
        candidates.sort(key=lambda c: (-c.relevance, c.item.memory.id))

        selection = select(candidates, top_k, token_budget, diversity)
        results = [c.item for c in selection.selected]

        self.repository.touch_many([r.memory.id for r in results])
        self.db.commit()
        for r in results:
            self.db.refresh(r.memory)

        logger.info(
            "memories searched",
            extra={
                "namespace": namespace,
                "strategy": strategy.value,
                "top_k": top_k,
                "token_budget": token_budget,
                "candidates": len(candidates),
                "results": len(results),
                "tokens": selection.total_tokens,
            },
        )
        return RetrievalResult(results, selection.total_tokens, selection.omitted_for_budget)


def _within_gap(
    pairs: "list[tuple[Memory, float | None]]", gap: float
) -> "list[tuple[Memory, float | None]]":
    """Keep candidates whose similarity is within `gap` of the best one. Unlike a fixed
    threshold, this adapts to how strongly the query matches anything at all."""
    similarities = [s for _, s in pairs if s is not None]
    if not similarities:
        return pairs
    floor = max(similarities) - gap
    return [(m, s) for m, s in pairs if s is not None and s >= floor]


def _relevance(strategy: RetrievalStrategy, breakdown: ScoreBreakdown) -> float:
    if strategy is RetrievalStrategy.SIMILARITY:
        return breakdown.similarity
    if strategy is RetrievalStrategy.RECENCY:
        return breakdown.recency
    return breakdown.score


def _cosine(a: np.ndarray | None, b: Sequence[float] | None) -> float | None:
    if a is None or b is None:
        return None
    b = np.asarray(b, dtype=float)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / denominator if denominator else 0.0


def render_context(results: list[RetrievedMemory]) -> str:
    return render_memories([r.memory for r in results])


def render_memories(memories: Sequence[Memory]) -> str:
    return "\n".join(render_memory(m) for m in memories)
