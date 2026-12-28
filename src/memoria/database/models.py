from datetime import datetime, timezone
from enum import Enum as PyEnum
from typing import Any, Optional
from uuid import uuid4

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Computed,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Must match the embedding provider's output size; changing it requires a migration.
EMBEDDING_DIMENSIONS = 384


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class MemoryType(str, PyEnum):
    FACT = "fact"
    DECISION = "decision"
    OBSERVATION = "observation"
    HYPOTHESIS = "hypothesis"


class MemoryStatus(str, PyEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    ARCHIVED = "archived"


class Memory(Base):
    __tablename__ = "memories"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    agent_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    namespace: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    repository_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True, index=True)
    session_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    memory_type: Mapped[MemoryType] = mapped_column(Enum(MemoryType), nullable=False, index=True)
    source: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )
    last_accessed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    importance_score: Mapped[Optional[float]] = mapped_column(nullable=True)
    status: Mapped[MemoryStatus] = mapped_column(
        Enum(MemoryStatus), nullable=False, default=MemoryStatus.ACTIVE, index=True
    )
    superseded_by_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("memories.id"), nullable=True, index=True
    )
    # Times the same knowledge was stored again and merged into this memory.
    reinforcement_count: Mapped[int] = mapped_column(nullable=False, default=0, server_default="0")
    # Times the memory was returned by search, recall or context (not by get or core).
    access_count: Mapped[int] = mapped_column(nullable=False, default=0, server_default="0")
    # Set when the memory was checked against evidence; `evidence` says how.
    verified_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    evidence: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Core memories are loaded into every session of their repository.
    core: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="false")
    # Incremented on every ORM update; clients can pass `expected_version` to avoid
    # overwriting a change they have not seen.
    version: Mapped[int] = mapped_column(nullable=False, default=1, server_default="1")
    # `metadata` is reserved on declarative classes, so the attribute is `metadata_`
    # while the column keeps the name `metadata`.
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict
    )

    superseded_by: Mapped[Optional["Memory"]] = relationship(
        "Memory", remote_side=[id], backref="supersedes"
    )
    embedding: Mapped[Optional["MemoryEmbedding"]] = relationship(
        back_populates="memory", cascade="all, delete-orphan", uselist=False
    )
    search: Mapped[Any] = mapped_column(
        TSVECTOR, Computed("to_tsvector('english', content)", persisted=True), deferred=True
    )

    __table_args__ = (
        CheckConstraint("id != superseded_by_id", name="check_no_self_supersession"),
        Index("idx_memories_search", "search", postgresql_using="gin"),
        Index("idx_namespace_status", "namespace", "status"),
        Index("idx_repository_session", "repository_id", "session_id"),
        Index("idx_agent_session", "agent_id", "session_id"),
    )
    __mapper_args__ = {"version_id_col": version}


class MemoryEmbedding(Base):
    """Embedding of a memory's content. One row per memory; `model` records which
    provider produced it so rows from a previous model can be re-embedded."""

    __tablename__ = "memory_embeddings"

    memory_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("memories.id", ondelete="CASCADE"), primary_key=True
    )
    model: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIMENSIONS), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )

    memory: Mapped[Memory] = relationship(back_populates="embedding")

    __table_args__ = (
        Index(
            "idx_memory_embeddings_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )


class TranscriptEvent(Base):
    """One event of an agent session: the task, a tool call and its output, or a message.

    Transcripts are the raw record of what happened. Memories are claims distilled from
    them, so dreaming can check memories against transcripts."""

    __tablename__ = "transcript_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    namespace: Mapped[str] = mapped_column(String(255), nullable=False)
    repository_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    session_id: Mapped[str] = mapped_column(String(255), nullable=False)
    agent_id: Mapped[str] = mapped_column(String(255), nullable=False)
    seq: Mapped[int] = mapped_column(nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    is_error: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="false")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    metadata_: Mapped[dict[str, Any]] = mapped_column("metadata", JSONB, nullable=False, default=dict)
    search: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('english', coalesce(name, '') || ' ' || content)", persisted=True),
    )

    __table_args__ = (
        UniqueConstraint("namespace", "session_id", "seq", name="uq_transcript_session_seq"),
        Index("idx_transcript_repository_created", "namespace", "repository_id", "created_at"),
        Index("idx_transcript_search", "search", postgresql_using="gin"),
    )
