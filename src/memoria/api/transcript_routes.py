from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from memoria.api.dependencies import get_namespace
from memoria.api.schemas import (
    TranscriptAppend,
    TranscriptAppendResponse,
    TranscriptEventResponse,
    TranscriptResponse,
    TranscriptSearchHit,
    TranscriptSearchRequest,
    TranscriptSearchResponse,
    TranscriptSessionsResponse,
    TranscriptSessionSummary,
)
from memoria.database.session import get_db
from memoria.transcripts.repository import TranscriptRepository

router = APIRouter(prefix="/transcripts", tags=["transcripts"])


def get_transcripts(db: Session = Depends(get_db)) -> TranscriptRepository:
    return TranscriptRepository(db)


@router.post("/events", response_model=TranscriptAppendResponse, status_code=201)
def append_events(
    data: TranscriptAppend,
    namespace: str = Depends(get_namespace),
    transcripts: TranscriptRepository = Depends(get_transcripts),
) -> TranscriptAppendResponse:
    """Append events to a session's transcript. Transcripts are append-only."""
    first = transcripts.append(
        namespace,
        data.session_id,
        data.agent_id,
        data.repository_id,
        [e.model_dump() for e in data.events],
    )
    return TranscriptAppendResponse(session_id=data.session_id, first_seq=first, count=len(data.events))


@router.get("/sessions", response_model=TranscriptSessionsResponse)
def list_sessions(
    repository_id: str | None = None,
    agent_id: str | None = None,
    since: datetime | None = Query(None, description="Only sessions with events after this time."),
    limit: int = Query(50, ge=1, le=500),
    namespace: str = Depends(get_namespace),
    transcripts: TranscriptRepository = Depends(get_transcripts),
) -> TranscriptSessionsResponse:
    """The most recent sessions, oldest first."""
    sessions = transcripts.sessions(namespace, repository_id, agent_id, since, limit)
    return TranscriptSessionsResponse(
        sessions=[TranscriptSessionSummary(**vars(s)) for s in sessions]
    )


@router.get("/sessions/{session_id:path}", response_model=TranscriptResponse)
def get_transcript(
    session_id: str,
    namespace: str = Depends(get_namespace),
    transcripts: TranscriptRepository = Depends(get_transcripts),
) -> TranscriptResponse:
    events = transcripts.events(namespace, session_id)
    if not events:
        raise HTTPException(status_code=404, detail=f"No transcript for session {session_id}")
    return TranscriptResponse(
        session_id=session_id, events=[TranscriptEventResponse.model_validate(e) for e in events]
    )


@router.post("/search", response_model=TranscriptSearchResponse)
def search_transcripts(
    request: TranscriptSearchRequest,
    namespace: str = Depends(get_namespace),
    transcripts: TranscriptRepository = Depends(get_transcripts),
) -> TranscriptSearchResponse:
    """Full-text search over transcript events; events matching more query words rank higher."""
    hits = transcripts.search(
        namespace,
        request.query,
        repository_id=request.repository_id,
        session_id=request.session_id,
        kind=request.kind,
        limit=request.limit,
    )
    return TranscriptSearchResponse(
        results=[
            TranscriptSearchHit(
                event=TranscriptEventResponse.model_validate(h.event), rank=h.rank, snippet=h.snippet
            )
            for h in hits
        ]
    )
