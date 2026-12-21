"""Session transcripts: the raw, append-only record of what agents did. Memories are
claims distilled from sessions; transcripts are the evidence to check them against."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from memoria.database.models import TranscriptEvent


@dataclass
class SessionSummary:
    session_id: str
    agent_id: str
    repository_id: Optional[str]
    events: int
    started_at: datetime
    ended_at: datetime


@dataclass
class SearchHit:
    event: TranscriptEvent
    rank: float
    snippet: str


def or_query(query: str) -> str:
    """Natural-language queries match events containing any of their words; events
    containing more of them rank higher."""
    return " or ".join(re.findall(r"\w+", query))


class TranscriptRepository:
    """Every query is scoped to a namespace."""

    def __init__(self, db: Session):
        self.db = db

    def append(
        self,
        namespace: str,
        session_id: str,
        agent_id: str,
        repository_id: Optional[str],
        events: Sequence[dict[str, Any]],
    ) -> int:
        """Append events to a session, numbering them after the existing ones. Returns the
        first sequence number used."""
        # Serialise concurrent appends to one session so sequence numbers don't collide.
        self.db.execute(
            text("SELECT pg_advisory_xact_lock(hashtext(:key))"), {"key": f"{namespace}\n{session_id}"}
        )
        last = self.db.execute(
            select(func.max(TranscriptEvent.seq)).where(
                TranscriptEvent.namespace == namespace, TranscriptEvent.session_id == session_id
            )
        ).scalar_one()
        first = 1 if last is None else last + 1
        for offset, event in enumerate(events):
            self.db.add(
                TranscriptEvent(
                    namespace=namespace,
                    session_id=session_id,
                    agent_id=agent_id,
                    repository_id=repository_id,
                    seq=first + offset,
                    kind=event["kind"],
                    name=event.get("name"),
                    content=event["content"].replace("\x00", ""),  # PostgreSQL text cannot hold NUL
                    is_error=event.get("is_error", False),
                    metadata_=event.get("metadata", {}),
                )
            )
        self.db.commit()
        return first

    def events(self, namespace: str, session_id: str) -> Sequence[TranscriptEvent]:
        return self.db.execute(
            select(TranscriptEvent)
            .where(TranscriptEvent.namespace == namespace, TranscriptEvent.session_id == session_id)
            .order_by(TranscriptEvent.seq)
        ).scalars().all()

    def sessions(
        self,
        namespace: str,
        repository_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        since: Optional[datetime] = None,
        limit: int = 50,
    ) -> list[SessionSummary]:
        """The most recent sessions (by last event), returned oldest first."""
        ended = func.max(TranscriptEvent.created_at)
        query = (
            select(
                TranscriptEvent.session_id,
                func.min(TranscriptEvent.agent_id),
                func.min(TranscriptEvent.repository_id),
                func.count(),
                func.min(TranscriptEvent.created_at),
                ended,
            )
            .where(TranscriptEvent.namespace == namespace)
            .group_by(TranscriptEvent.session_id)
        )
        if repository_id is not None:
            query = query.where(TranscriptEvent.repository_id == repository_id)
        if agent_id is not None:
            query = query.where(TranscriptEvent.agent_id == agent_id)
        if since is not None:
            query = query.having(ended > since)
        rows = self.db.execute(query.order_by(ended.desc()).limit(limit)).all()
        return [SessionSummary(*row) for row in reversed(rows)]

    def search(
        self,
        namespace: str,
        query: str,
        repository_id: Optional[str] = None,
        session_id: Optional[str] = None,
        kind: Optional[str] = None,
        limit: int = 10,
    ) -> list[SearchHit]:
        """Full-text search (Postgres `english` configuration), best match first."""
        terms = or_query(query)
        if not terms:
            return []
        tsquery = func.websearch_to_tsquery("english", terms)
        rank = func.ts_rank(TranscriptEvent.search, tsquery)
        snippet = func.ts_headline(
            "english",
            TranscriptEvent.content,
            tsquery,
            "MaxFragments=2, MinWords=8, MaxWords=30, StartSel=**, StopSel=**",
        )
        stmt = select(TranscriptEvent, rank, snippet).where(
            TranscriptEvent.namespace == namespace, TranscriptEvent.search.op("@@")(tsquery)
        )
        if repository_id is not None:
            stmt = stmt.where(TranscriptEvent.repository_id == repository_id)
        if session_id is not None:
            stmt = stmt.where(TranscriptEvent.session_id == session_id)
        if kind is not None:
            stmt = stmt.where(TranscriptEvent.kind == kind)
        stmt = stmt.order_by(rank.desc(), TranscriptEvent.created_at.desc(), TranscriptEvent.seq).limit(limit)
        return [SearchHit(event, float(r), snip) for event, r, snip in self.db.execute(stmt).all()]
