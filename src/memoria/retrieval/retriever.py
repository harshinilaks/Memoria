import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from memoria.database.models import Memory, MemoryStatus, MemoryType
from memoria.lifecycle.policy import LifecyclePolicy
from memoria.lifecycle.scoring import ScoreBreakdown, score
from memoria.memory.repository import MemoryRepository
from memoria.retrieval.embeddings import EmbeddingProvider
from memoria.retrieval.selection import Candidate, select
from memoria.retrieval.temporal import TimeRange, parse_time_range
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
    created_after: datetime | None = None
    created_before: datetime | None = None


@dataclass
class RetrievedMemory:
    memory: Memory
    score: float  # what results are ranked by under the chosen strategy
    similarity: float | None
    recency: float
    importance: float
    tokens: int
    keyword: float | None = None  # full-text rank, if keyword search matched


@dataclass
class RetrievalResult:
    results: list[RetrievedMemory]
    total_tokens: int
    omitted_for_budget: int
    time_range: TimeRange | None = None


# Candidates fetched before re-ranking and selection, so a recent or important memory can
# outrank a slightly more similar one.
CANDIDATE_MULTIPLIER = 4
MIN_CANDIDATES = 40
MAX_CANDIDATES = 200
# Reciprocal rank fusion constant (Cormack et al., 2009).
RRF_K = 60


class MemoryRetriever:
    """Retrieval over memories in one namespace.

    1. Fetch candidates: nearest neighbours by cosine similarity, or the most recent
       memories for the `recency` strategy. With `keyword`, full-text matches join them.
    2. Score each candidate by the strategy (`hybrid` blends similarity, recency and
       importance). With `keyword`, the strategy's ranking and the full-text ranking are
       merged by reciprocal rank fusion.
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
        keyword: bool = False,
        temporal: bool = False,
        as_of: datetime | None = None,
    ) -> RetrievalResult:
        """`as_of` searches the memories as they were then: created by then, in the status
        they had, with recency measured from then. `temporal` favours memories created in
        the time range a phrase in the query refers to ("last week", "in March"), relative
        to `as_of` or now: in-range memories join the candidates and get a second ranking,
        merged by reciprocal rank fusion. It is a preference, not a filter, because a
        memory is often recorded after the event it describes; `created_after` and
        `created_before` filter."""
        if query is None and strategy is not RetrievalStrategy.RECENCY:
            raise ValueError(f"strategy '{strategy.value}' requires a query")
        if keyword and (query is None or strategy is RetrievalStrategy.RECENCY):
            raise ValueError("keyword search needs a query and the similarity or hybrid strategy")
        now = as_of or datetime.now(timezone.utc)
        time_range = parse_time_range(query, now) if temporal and query is not None else None
        pool_size = min(MAX_CANDIDATES, max(MIN_CANDIDATES, top_k * CANDIDATE_MULTIPLIER))
        query_vector = np.asarray(self.embedder.embed_query(query)) if query is not None else None
        scope = {
            "status": filters.status,
            "repository_id": filters.repository_id,
            "session_id": filters.session_id,
            "memory_type": filters.memory_type,
            "created_after": filters.created_after,
            "created_before": filters.created_before,
            "as_of": as_of,
        }

        def candidates_in(window: dict[str, Any]) -> list[tuple[Memory, float | None]]:
            if strategy is RetrievalStrategy.RECENCY:
                return [(m, None) for m in self.repository.recent(namespace, limit=pool_size, **window)]
            return self.repository.similar(
                namespace,
                query_vector.tolist(),
                self.embedder.model_name,
                min_similarity=min_similarity,
                limit=pool_size,
                **window,
            )

        pairs = candidates_in(scope)
        seen = {m.id for m, _ in pairs}
        extra: list[Memory] = []

        in_range: set[str] = set()
        if time_range is not None:
            window = {
                **scope,
                "created_after": _latest(time_range.start, filters.created_after),
                "created_before": _earliest(time_range.end, filters.created_before),
            }
            for memory, similarity in candidates_in(window):
                in_range.add(memory.id)
                if memory.id not in seen:
                    seen.add(memory.id)
                    pairs.append((memory, similarity))

        keyword_scores: dict[str, float] = {}
        if keyword:
            hits = self.repository.keyword(namespace, query, limit=pool_size, **scope)
            keyword_scores = {m.id: rank for m, rank in hits}
            extra = [m for m, _ in hits if m.id not in seen]

        vectors: dict[str, Any] = {}
        if strategy is RetrievalStrategy.RECENCY:
            vectors = self.repository.embeddings([m.id for m, _ in pairs], self.embedder.model_name)
            pairs = [(m, _cosine(query_vector, vectors.get(m.id))) for m, _ in pairs]
            if min_similarity is not None:
                pairs = [(m, s) for m, s in pairs if s is not None and s >= min_similarity]
        if extra:
            extra_vectors = self.repository.embeddings([m.id for m in extra], self.embedder.model_name)
            vectors.update(extra_vectors)
            extra_pairs = [(m, _cosine(query_vector, extra_vectors.get(m.id))) for m in extra]
            if min_similarity is not None:
                extra_pairs = [(m, s) for m, s in extra_pairs if s is not None and s >= min_similarity]
            pairs = pairs + extra_pairs

        if diversity and strategy is not RetrievalStrategy.RECENCY:
            missing = [m.id for m, _ in pairs if m.id not in vectors]
            vectors.update(self.repository.embeddings(missing, self.embedder.model_name))

        if similarity_gap is not None and query_vector is not None:
            pairs = _within_gap(pairs, similarity_gap)

        scored = [(memory, similarity, score(memory, similarity or 0.0, now, self.policy)) for memory, similarity in pairs]
        relevance = {memory.id: _relevance(strategy, breakdown) for memory, _, breakdown in scored}
        rankings = [relevance]
        if keyword:
            rankings.append(keyword_scores)
        if in_range:
            rankings.append({i: v for i, v in relevance.items() if i in in_range})
        if len(rankings) > 1:
            relevance = fuse(*rankings)
        candidates = []
        for memory, similarity, breakdown in scored:
            retrieved = RetrievedMemory(
                memory=memory,
                score=relevance[memory.id],
                similarity=similarity,
                recency=breakdown.recency,
                importance=breakdown.importance,
                tokens=self.counter.count(render_memory(memory) + "\n"),
                keyword=keyword_scores.get(memory.id),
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
                "keyword": keyword,
                "time_range": time_range.phrase if time_range else None,
                "top_k": top_k,
                "token_budget": token_budget,
                "candidates": len(candidates),
                "results": len(results),
                "tokens": selection.total_tokens,
            },
        )
        return RetrievalResult(results, selection.total_tokens, selection.omitted_for_budget, time_range)


def _latest(*times: datetime | None) -> datetime | None:
    return max((t for t in times if t is not None), default=None)


def _earliest(*times: datetime | None) -> datetime | None:
    return min((t for t in times if t is not None), default=None)


def fuse(*rankings: dict[str, float]) -> dict[str, float]:
    """Reciprocal rank fusion of rankings given as {id: score}, higher is better. Each
    item gets the sum of 1 / (RRF_K + rank) over the rankings it appears in, scaled so
    that first place in every ranking is 1. Every id in the first ranking is kept."""
    fused = dict.fromkeys(rankings[0], 0.0)
    for ranking in rankings:
        ordered = sorted(ranking, key=lambda i: (-ranking[i], i))
        for rank, item in enumerate(ordered, 1):
            if item in fused:
                fused[item] += 1 / (RRF_K + rank)
    best = len(rankings) / (RRF_K + 1)
    return {item: value / best for item, value in fused.items()}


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
