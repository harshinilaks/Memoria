from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import ColumnElement, Select, and_, func, or_, select, text, update
from sqlalchemy.orm import Session, aliased

from memoria.database.models import Memory, MemoryEmbedding, MemoryStatus, MemoryType
from memoria.transcripts.repository import or_query

# ts_rank normalization: divide by 1 + log(document length), so long memories don't win
# just by containing more words.
TS_RANK_NORMALIZATION = 1


def status_at(status: MemoryStatus, as_of: Optional[datetime]) -> ColumnElement[bool]:
    """Memories that had `status` at `as_of` (now if None). A superseded memory was still
    active before its replacement was created; archiving isn't dated, so it counts as is."""
    if as_of is None:
        return Memory.status == status
    replacement = aliased(Memory)
    replaced_later = (
        select(replacement.id)
        .where(replacement.id == Memory.superseded_by_id, replacement.created_at > as_of)
        .exists()
    )
    if status is MemoryStatus.ACTIVE:
        return or_(Memory.status == status, and_(Memory.status == MemoryStatus.SUPERSEDED, replaced_later))
    if status is MemoryStatus.SUPERSEDED:
        return and_(Memory.status == status, ~replaced_later)
    return Memory.status == status


class MemoryRepository:
    """Database access for memories. Every query is scoped to a namespace."""

    def __init__(self, db: Session):
        self.db = db

    def add(self, memory: Memory) -> Memory:
        self.db.add(memory)
        self.db.commit()
        self.db.refresh(memory)
        return memory

    def add_all(self, memories: Sequence[Memory]) -> None:
        self.db.add_all(memories)
        self.db.commit()

    def get_by_id(
        self, memory_id: str, namespace: str, include_archived: bool = False
    ) -> Optional[Memory]:
        query = select(Memory).where(Memory.id == memory_id, Memory.namespace == namespace)
        if not include_archived:
            query = query.where(Memory.status != MemoryStatus.ARCHIVED)
        return self.db.execute(query).scalar_one_or_none()

    def list(
        self,
        namespace: str,
        repository_id: Optional[str] = None,
        session_id: Optional[str] = None,
        memory_type: Optional[MemoryType] = None,
        status: Optional[MemoryStatus] = None,
        offset: int = 0,
        limit: int = 20,
    ) -> tuple[Sequence[Memory], int]:
        """List memories. Archived memories are excluded unless requested via `status`."""
        query = select(Memory).where(Memory.namespace == namespace)
        if repository_id is not None:
            query = query.where(Memory.repository_id == repository_id)
        if session_id is not None:
            query = query.where(Memory.session_id == session_id)
        if memory_type is not None:
            query = query.where(Memory.memory_type == memory_type)
        if status is not None:
            query = query.where(Memory.status == status)
        else:
            query = query.where(Memory.status != MemoryStatus.ARCHIVED)

        total = self.db.execute(select(func.count()).select_from(query.subquery())).scalar_one()
        memories = self.db.execute(
            query.order_by(Memory.created_at.desc(), Memory.id).offset(offset).limit(limit)
        ).scalars().all()
        return memories, total

    def update(self, memory: Memory, **fields: Any) -> Memory:
        for field, value in fields.items():
            setattr(memory, field, value)
        self.db.commit()
        self.db.refresh(memory)
        return memory

    def archive(self, memory: Memory) -> Memory:
        return self.update(memory, status=MemoryStatus.ARCHIVED)

    def similar(
        self,
        namespace: str,
        vector: list[float],
        model: str,
        *,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        repository_id: Optional[str] = None,
        exact_repository: bool = False,
        session_id: Optional[str] = None,
        memory_type: Optional[MemoryType] = None,
        min_similarity: Optional[float] = None,
        created_after: Optional[datetime] = None,
        created_before: Optional[datetime] = None,
        as_of: Optional[datetime] = None,
        limit: int = 10,
    ) -> list[tuple[Memory, float]]:
        """Nearest memories by cosine similarity, most similar first.

        `exact_repository` matches `repository_id` exactly (including NULL); otherwise
        `repository_id=None` means any repository.
        """
        distance = MemoryEmbedding.embedding.cosine_distance(vector)
        query = (
            select(Memory, (1 - distance).label("similarity"))
            .join(MemoryEmbedding)
            .where(MemoryEmbedding.model == model)
        )
        if exact_repository:
            query = query.where(Memory.repository_id.is_not_distinct_from(repository_id))
            repository_id = None
        query = _scope(
            query, namespace, status, repository_id, session_id, memory_type, created_after, created_before, as_of
        )
        if min_similarity is not None:
            query = query.where(distance <= 1 - min_similarity)
        query = query.order_by(distance, Memory.id).limit(limit)

        # Without iterative scans, the HNSW index returns at most ef_search candidates
        # before filters apply, so selective filters could silently drop matches.
        self.db.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
        return [(memory, float(sim)) for memory, sim in self.db.execute(query).all()]

    def recent(
        self,
        namespace: str,
        *,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        repository_id: Optional[str] = None,
        session_id: Optional[str] = None,
        memory_type: Optional[MemoryType] = None,
        created_after: Optional[datetime] = None,
        created_before: Optional[datetime] = None,
        as_of: Optional[datetime] = None,
        limit: int = 10,
    ) -> Sequence[Memory]:
        """Most recently changed memories first."""
        query = _scope(
            select(Memory), namespace, status, repository_id, session_id, memory_type,
            created_after, created_before, as_of,
        )
        query = query.order_by(Memory.updated_at.desc(), Memory.id).limit(limit)
        return self.db.execute(query).scalars().all()

    def keyword(
        self,
        namespace: str,
        query: str,
        *,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        repository_id: Optional[str] = None,
        session_id: Optional[str] = None,
        memory_type: Optional[MemoryType] = None,
        created_after: Optional[datetime] = None,
        created_before: Optional[datetime] = None,
        as_of: Optional[datetime] = None,
        limit: int = 10,
    ) -> list[tuple[Memory, float]]:
        """Full-text matches (Postgres `english` configuration) containing any word of
        `query`, best `ts_rank` first."""
        terms = or_query(query)
        if not terms:
            return []
        tsquery = func.websearch_to_tsquery("english", terms)
        rank = func.ts_rank(Memory.search, tsquery, TS_RANK_NORMALIZATION)
        stmt = _scope(
            select(Memory, rank.label("rank")).where(Memory.search.op("@@")(tsquery)),
            namespace, status, repository_id, session_id, memory_type, created_after, created_before, as_of,
        )
        rows = self.db.execute(stmt.order_by(rank.desc(), Memory.id).limit(limit)).all()
        return [(memory, float(r)) for memory, r in rows]

    def embeddings(self, memory_ids: Sequence[str], model: str) -> dict[str, Any]:
        """Stored vectors (numpy arrays) for the given memories and model."""
        if not memory_ids:
            return {}
        rows = self.db.execute(
            select(MemoryEmbedding.memory_id, MemoryEmbedding.embedding).where(
                MemoryEmbedding.memory_id.in_(memory_ids), MemoryEmbedding.model == model
            )
        ).all()
        return {memory_id: vector for memory_id, vector in rows}

    def predecessors(self, memory_ids: Sequence[str], namespace: str) -> Sequence[Memory]:
        return self.db.execute(
            select(Memory)
            .where(Memory.superseded_by_id.in_(memory_ids), Memory.namespace == namespace)
            .order_by(Memory.created_at.desc(), Memory.id)
        ).scalars().all()

    def supersede(self, old: Memory, replacement: Memory) -> tuple[Memory, Memory]:
        self.db.add(replacement)
        self.db.flush()
        old.status = MemoryStatus.SUPERSEDED
        old.superseded_by_id = replacement.id
        self.db.commit()
        self.db.refresh(old)
        self.db.refresh(replacement)
        return old, replacement

    def touch_many(self, memory_ids: Sequence[str]) -> None:
        """Record a retrieval without changing `updated_at`. Caller commits."""
        if memory_ids:
            self.db.execute(
                update(Memory)
                .where(Memory.id.in_(memory_ids))
                .values(
                    last_accessed_at=datetime.now(timezone.utc),
                    access_count=Memory.access_count + 1,
                    updated_at=Memory.updated_at,
                )
                .execution_options(synchronize_session=False)
            )

    def touch(self, memory: Memory) -> Memory:
        """Record a retrieval without changing `updated_at`."""
        self.db.execute(
            update(Memory)
            .where(Memory.id == memory.id)
            .values(last_accessed_at=datetime.now(timezone.utc), updated_at=Memory.updated_at)
        )
        self.db.commit()
        self.db.refresh(memory)
        return memory

    def in_repository(
        self, namespace: str, repository_id: Optional[str], *, core_only: bool = False
    ) -> Sequence[Memory]:
        """Active memories of exactly this repository (NULL matches NULL)."""
        query = select(Memory).where(
            Memory.namespace == namespace,
            Memory.status == MemoryStatus.ACTIVE,
            Memory.repository_id.is_not_distinct_from(repository_id),
        )
        if core_only:
            query = query.where(Memory.core.is_(True))
        return self.db.execute(query.order_by(Memory.created_at, Memory.id)).scalars().all()


def _scope(
    query: Select,
    namespace: str,
    status: MemoryStatus,
    repository_id: Optional[str],
    session_id: Optional[str],
    memory_type: Optional[MemoryType],
    created_after: Optional[datetime],
    created_before: Optional[datetime],
    as_of: Optional[datetime],
) -> Select:
    query = query.where(Memory.namespace == namespace, status_at(status, as_of))
    if repository_id is not None:
        query = query.where(Memory.repository_id == repository_id)
    if session_id is not None:
        query = query.where(Memory.session_id == session_id)
    if memory_type is not None:
        query = query.where(Memory.memory_type == memory_type)
    if created_after is not None:
        query = query.where(Memory.created_at >= created_after)
    if created_before is not None:
        query = query.where(Memory.created_at <= created_before)
    if as_of is not None:
        query = query.where(Memory.created_at <= as_of)
    return query
