from datetime import datetime, timezone
from typing import Any, Optional
from uuid import UUID

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from memoria.database.models import MemoryStatus, MemoryType
from memoria.retrieval.retriever import RetrievalStrategy


class MemoryFields(BaseModel):
    """A memory as written by a client. The namespace comes from the caller identity."""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(..., min_length=1, max_length=10000)
    memory_type: MemoryType
    agent_id: str = Field(..., min_length=1, max_length=255)
    session_id: str = Field(..., min_length=1, max_length=255)
    repository_id: Optional[str] = Field(None, min_length=1, max_length=255)
    source: Optional[str] = Field(None, max_length=500)
    importance_score: Optional[float] = Field(None, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    evidence: Optional[str] = Field(
        None, max_length=4000, description="How the claim is known, e.g. 'tests passed in session s3'."
    )
    verified: bool = Field(False, description="The claim was checked against evidence when stored.")


class MemoryCreate(MemoryFields):
    """Request body for creating a memory."""

    deduplicate: bool = Field(
        True,
        description="Merge into an existing near-duplicate active memory instead of storing a new one.",
    )


def _utc(value: Optional[datetime]) -> Optional[datetime]:
    """Times without a zone are taken as UTC."""
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


class MemoryImport(MemoryFields):
    created_at: Optional[datetime] = Field(
        None, description="When the memory was originally recorded, for importing history. Defaults to now."
    )

    _utc_created_at = field_validator("created_at")(_utc)


class MemoryBatchCreate(BaseModel):
    """Bulk import, e.g. of existing history. Memories are stored as given: no
    deduplication or contradiction checks."""

    model_config = ConfigDict(extra="forbid")

    memories: list[MemoryImport] = Field(..., min_length=1, max_length=500)


class MemoryBatchResponse(BaseModel):
    ids: list[UUID] = Field(description="IDs of the stored memories, in request order.")


class MemorySupersede(BaseModel):
    """Replacement for an active memory: either new `content` (a new memory is stored;
    omitted type and importance are inherited) or the id of an existing active memory."""

    model_config = ConfigDict(extra="forbid")

    content: Optional[str] = Field(None, min_length=1, max_length=10000)
    replacement_id: Optional[UUID] = Field(
        None, description="Supersede by an existing active memory instead of storing new content."
    )
    agent_id: str = Field(..., min_length=1, max_length=255)
    session_id: str = Field(..., min_length=1, max_length=255)
    memory_type: Optional[MemoryType] = None
    source: Optional[str] = Field(None, max_length=500)
    importance_score: Optional[float] = Field(None, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    evidence: Optional[str] = Field(None, max_length=4000)
    verified: bool = False
    expected_version: Optional[int] = Field(
        None, ge=1, description="Fail with 409 if the memory being replaced has changed since this version."
    )

    @model_validator(mode="after")
    def content_or_replacement(self) -> "MemorySupersede":
        if (self.content is None) == (self.replacement_id is None):
            raise ValueError("give exactly one of content or replacement_id")
        return self


class MemoryUpdate(BaseModel):
    """Fields a client may change. Omitted fields are left untouched."""

    model_config = ConfigDict(extra="forbid")

    content: Optional[str] = Field(None, min_length=1, max_length=10000)
    importance_score: Optional[float] = Field(None, ge=0.0, le=1.0)
    metadata: Optional[dict[str, Any]] = None
    core: Optional[bool] = Field(None, description="Pin to (or remove from) the repository's core memory.")
    expected_version: Optional[int] = Field(
        None, ge=1, description="Fail with 409 if the memory has changed since this version."
    )

    @field_validator("content", "metadata", "core")
    @classmethod
    def reject_explicit_null(cls, value: Any) -> Any:
        if value is None:
            raise ValueError("may be omitted but not set to null")
        return value


class MemoryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    agent_id: str
    namespace: str
    repository_id: Optional[str]
    session_id: str
    content: str
    memory_type: MemoryType
    source: Optional[str]
    created_at: datetime
    updated_at: datetime
    last_accessed_at: Optional[datetime]
    importance_score: Optional[float]
    status: MemoryStatus
    superseded_by_id: Optional[UUID]
    reinforcement_count: int
    access_count: int = 0
    verified_at: Optional[datetime] = None
    evidence: Optional[str] = None
    core: bool = False
    version: int = 1
    metadata: dict[str, Any] = Field(validation_alias=AliasChoices("metadata_", "metadata"))


class MemoryVerify(BaseModel):
    """Record that a memory was checked against evidence."""

    model_config = ConfigDict(extra="forbid")

    evidence: str = Field(..., min_length=1, max_length=4000)
    memory_type: Optional[MemoryType] = Field(
        None, description="New type. Defaults to turning a hypothesis into a fact; others keep their type."
    )
    expected_version: Optional[int] = Field(None, ge=1)


class ConflictResponse(BaseModel):
    memory: MemoryResponse
    similarity: float
    reasons: list[str]


class MemoryCreateResponse(MemoryResponse):
    """The stored memory. If `deduplicated`, this is the existing memory it was merged into."""

    deduplicated: bool = False
    conflicts: list[ConflictResponse] = Field(
        default_factory=list,
        description="Similar active memories that may contradict this one. Nothing is changed "
        "automatically; supersede or archive the wrong one.",
    )


class SupersedeResponse(BaseModel):
    superseded: MemoryResponse
    replacement: MemoryResponse


class MemoryHistoryResponse(BaseModel):
    memory: MemoryResponse
    newer: list[MemoryResponse] = Field(description="Replacements, oldest first, ending at the current version.")
    older: list[MemoryResponse] = Field(description="Memories this one replaced, newest first.")


class ConsolidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repository_id: Optional[str] = None
    session_id: Optional[str] = None
    memory_type: Optional[MemoryType] = None
    similarity_threshold: Optional[float] = Field(
        None, ge=0.5, le=1.0, description="Defaults to the configured deduplication threshold."
    )
    dry_run: bool = True


class ConsolidationCluster(BaseModel):
    canonical: MemoryResponse
    merged: list[MemoryResponse]


class ConsolidateResponse(BaseModel):
    dry_run: bool
    clusters: list[ConsolidationCluster]


class MemoryListResponse(BaseModel):
    memories: list[MemoryResponse]
    total: int
    page: int
    page_size: int


class HealthResponse(BaseModel):
    status: str
    version: str
    database: str


class MemorySearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Optional[str] = Field(
        None, min_length=1, max_length=2000, description="Required unless strategy is 'recency'."
    )
    top_k: int = Field(10, ge=1, le=50)
    strategy: RetrievalStrategy = RetrievalStrategy.HYBRID
    diversity: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description="Redundancy penalty (maximal marginal relevance). 0 ranks by relevance only.",
    )
    token_budget: Optional[int] = Field(
        None, ge=1, le=100_000, description="Maximum total tokens of the returned memories."
    )
    min_similarity: Optional[float] = Field(
        None, ge=-1.0, le=1.0, description="Minimum cosine similarity to include a result."
    )
    similarity_gap: Optional[float] = Field(
        None,
        ge=0.0,
        le=2.0,
        description="Drop results whose similarity is more than this below the best match's.",
    )
    keyword: bool = Field(
        False,
        description="Also run full-text keyword search and merge its ranking with the strategy's "
        "(reciprocal rank fusion). Helps with exact names and identifiers.",
    )
    temporal: bool = Field(
        False,
        description="Favour memories created in the time range a phrase in the query refers to, e.g. "
        "'last week', 'in March', 'three days ago', relative to as_of or now. A preference, not a "
        "filter: memories are often recorded after the event. Use created_after/created_before to filter.",
    )
    as_of: Optional[datetime] = Field(
        None,
        description="Search as of this time: only memories created by then, in the status they "
        "had then, with recency measured from then.",
    )
    created_after: Optional[datetime] = None
    created_before: Optional[datetime] = None
    repository_id: Optional[str] = None
    session_id: Optional[str] = None
    memory_type: Optional[MemoryType] = None
    status: MemoryStatus = MemoryStatus.ACTIVE

    _utc_times = field_validator("as_of", "created_after", "created_before")(_utc)

    @model_validator(mode="after")
    def query_required_for_semantic_strategies(self) -> "MemorySearchRequest":
        if self.query is None and self.strategy is not RetrievalStrategy.RECENCY:
            raise ValueError(f"query is required for strategy '{self.strategy.value}'")
        if self.keyword and self.strategy is RetrievalStrategy.RECENCY:
            raise ValueError("keyword search applies to the similarity and hybrid strategies")
        return self


class MemoryContextRequest(MemorySearchRequest):
    top_k: int = Field(50, ge=1, le=200, description="Maximum number of memories.")
    diversity: float = Field(0.3, ge=0.0, le=1.0)
    token_budget: int = Field(..., ge=1, le=100_000)


class MemorySearchResult(BaseModel):
    memory: MemoryResponse
    score: float = Field(description="What results are ranked by under the chosen strategy.")
    similarity: Optional[float] = Field(description="Cosine similarity to the query, if one was given.")
    recency: float
    importance: float
    tokens: int = Field(description="Tokens this memory uses in the rendered context.")
    keyword: Optional[float] = Field(None, description="Full-text rank, if keyword search matched.")


class TimeRangeResponse(BaseModel):
    start: Optional[datetime]
    end: Optional[datetime]
    phrase: str = Field(description="The phrase in the query the range comes from.")


class MemorySearchResponse(BaseModel):
    results: list[MemorySearchResult]
    model: str
    strategy: RetrievalStrategy
    total_tokens: int
    omitted_for_budget: int = Field(0, description="Candidates left out because they did not fit the budget.")
    time_range: Optional[TimeRangeResponse] = Field(
        None, description="The time range `temporal` found in the query, if any."
    )


class MemoryContextResponse(MemorySearchResponse):
    context: str = Field(description="Selected memories rendered one per line, ready for a prompt.")
    token_budget: int
    token_counter: str


class CoreResponse(BaseModel):
    memories: list[MemoryResponse]
    context: str = Field(description="Core memories rendered one per line, ready for a prompt.")
    total_tokens: int
    token_budget: int
    omitted_for_budget: int
    token_counter: str


class CoreRefreshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repository_id: Optional[str] = None
    token_budget: Optional[int] = Field(None, ge=1, le=10_000, description="Defaults to CORE_TOKEN_BUDGET.")
    min_uses: Optional[int] = Field(
        None, ge=0, description="Uses (recalls + reinforcements + verification) needed for promotion."
    )
    dry_run: bool = True


class CoreRefreshResponse(BaseModel):
    dry_run: bool
    promoted: list[MemoryResponse]
    demoted: list[MemoryResponse]
    core: list[MemoryResponse] = Field(description="The core set after the refresh.")
    total_tokens: int


class ConflictsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repository_id: Optional[str] = None


class ConflictPair(BaseModel):
    first: MemoryResponse
    second: MemoryResponse
    similarity: float
    reasons: list[str]


class ConflictsResponse(BaseModel):
    pairs: list[ConflictPair]


class TranscriptEventIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str = Field(..., min_length=1, max_length=32, description="e.g. task, tool, message, note.")
    name: Optional[str] = Field(None, max_length=255, description="Tool name for tool events.")
    content: str = Field(..., max_length=50_000)
    is_error: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class TranscriptAppend(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(..., min_length=1, max_length=255)
    agent_id: str = Field(..., min_length=1, max_length=255)
    repository_id: Optional[str] = Field(None, min_length=1, max_length=255)
    events: list[TranscriptEventIn] = Field(..., min_length=1, max_length=500)


class TranscriptAppendResponse(BaseModel):
    session_id: str
    first_seq: int
    count: int


class TranscriptEventResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    session_id: str
    agent_id: str
    repository_id: Optional[str]
    seq: int
    kind: str
    name: Optional[str]
    content: str
    is_error: bool
    created_at: datetime
    metadata: dict[str, Any] = Field(validation_alias=AliasChoices("metadata_", "metadata"))


class TranscriptSessionSummary(BaseModel):
    session_id: str
    agent_id: str
    repository_id: Optional[str]
    events: int
    started_at: datetime
    ended_at: datetime


class TranscriptSessionsResponse(BaseModel):
    sessions: list[TranscriptSessionSummary]


class TranscriptResponse(BaseModel):
    session_id: str
    events: list[TranscriptEventResponse]


class TranscriptSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=2000)
    repository_id: Optional[str] = None
    session_id: Optional[str] = None
    kind: Optional[str] = None
    limit: int = Field(10, ge=1, le=50)


class TranscriptSearchHit(BaseModel):
    event: TranscriptEventResponse
    rank: float
    snippet: str


class TranscriptSearchResponse(BaseModel):
    results: list[TranscriptSearchHit]
