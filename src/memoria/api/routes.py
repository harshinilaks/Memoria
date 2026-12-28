from uuid import UUID

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy.orm import Session

from memoria.api.dependencies import get_namespace
from memoria.api.schemas import (
    ConflictPair,
    ConflictResponse,
    ConflictsRequest,
    ConflictsResponse,
    ConsolidateRequest,
    ConsolidateResponse,
    ConsolidationCluster,
    CoreRefreshRequest,
    CoreRefreshResponse,
    CoreResponse,
    MemoryBatchCreate,
    MemoryBatchResponse,
    MemoryContextRequest,
    MemoryContextResponse,
    MemoryCreate,
    MemoryCreateResponse,
    MemoryHistoryResponse,
    MemoryListResponse,
    MemoryResponse,
    MemorySearchRequest,
    MemorySearchResponse,
    MemorySearchResult,
    MemorySupersede,
    MemoryUpdate,
    MemoryVerify,
    SupersedeResponse,
    TimeRangeResponse,
)
from memoria.core.config import settings
from memoria.database.models import MemoryStatus, MemoryType
from memoria.database.session import get_db
from memoria.lifecycle.consolidation import Consolidator
from memoria.lifecycle.contradictions import HeuristicContradictionDetector
from memoria.lifecycle.policy import LifecyclePolicy, get_lifecycle_policy
from memoria.memory.core import CoreMemoryService
from memoria.memory.service import MemoryService
from memoria.retrieval.embeddings import EmbeddingProvider, get_embedding_provider
from memoria.retrieval.retriever import (
    MemoryRetriever,
    RetrievalResult,
    SearchFilters,
    render_context,
    render_memories,
)
from memoria.retrieval.tokens import TokenCounter, get_token_counter

router = APIRouter(prefix="/memories", tags=["memories"])


def get_memory_service(
    db: Session = Depends(get_db),
    embedder: EmbeddingProvider = Depends(get_embedding_provider),
    policy: LifecyclePolicy = Depends(get_lifecycle_policy),
) -> MemoryService:
    return MemoryService(db, embedder, policy, HeuristicContradictionDetector())


def get_memory_retriever(
    db: Session = Depends(get_db),
    embedder: EmbeddingProvider = Depends(get_embedding_provider),
    policy: LifecyclePolicy = Depends(get_lifecycle_policy),
    counter: TokenCounter = Depends(get_token_counter),
) -> MemoryRetriever:
    return MemoryRetriever(db, embedder, policy, counter)


def get_consolidator(
    db: Session = Depends(get_db),
    embedder: EmbeddingProvider = Depends(get_embedding_provider),
    policy: LifecyclePolicy = Depends(get_lifecycle_policy),
) -> Consolidator:
    return Consolidator(db, embedder.model_name, policy, HeuristicContradictionDetector())


def get_core_service(
    db: Session = Depends(get_db),
    policy: LifecyclePolicy = Depends(get_lifecycle_policy),
    counter: TokenCounter = Depends(get_token_counter),
) -> CoreMemoryService:
    return CoreMemoryService(db, policy, counter)


@router.post(
    "",
    response_model=MemoryCreateResponse,
    status_code=201,
    responses={200: {"model": MemoryCreateResponse, "description": "Merged into an existing duplicate"}},
)
def create_memory(
    data: MemoryCreate,
    response: Response,
    namespace: str = Depends(get_namespace),
    service: MemoryService = Depends(get_memory_service),
) -> MemoryCreateResponse:
    """Store a memory. A near-duplicate of an active memory with the same type and
    repository is merged into it instead (200, `deduplicated: true`). Possible
    contradictions with existing memories are listed in `conflicts`."""
    result = service.create(namespace, data)
    if result.deduplicated:
        response.status_code = 200
    return MemoryCreateResponse(
        **MemoryResponse.model_validate(result.memory).model_dump(),
        deduplicated=result.deduplicated,
        conflicts=[
            ConflictResponse(
                memory=MemoryResponse.model_validate(c.memory),
                similarity=c.similarity,
                reasons=[r.value for r in c.reasons],
            )
            for c in result.conflicts
        ],
    )


@router.post("/batch", response_model=MemoryBatchResponse, status_code=201)
def create_memories(
    data: MemoryBatchCreate,
    namespace: str = Depends(get_namespace),
    service: MemoryService = Depends(get_memory_service),
) -> MemoryBatchResponse:
    """Store up to 500 memories in one request, e.g. to import existing history. They are
    stored as given, without deduplication or contradiction checks."""
    return MemoryBatchResponse(ids=[m.id for m in service.create_many(namespace, data.memories)])


@router.post("/consolidate", response_model=ConsolidateResponse)
def consolidate_memories(
    request: ConsolidateRequest,
    namespace: str = Depends(get_namespace),
    consolidator: Consolidator = Depends(get_consolidator),
) -> ConsolidateResponse:
    """Merge near-duplicate active memories. Defaults to a dry run that only reports
    the clusters; pass `dry_run: false` to supersede duplicates by their canonical memory."""
    clusters = consolidator.consolidate(
        namespace,
        repository_id=request.repository_id,
        session_id=request.session_id,
        memory_type=request.memory_type,
        threshold=request.similarity_threshold,
        dry_run=request.dry_run,
    )
    return ConsolidateResponse(
        dry_run=request.dry_run,
        clusters=[
            ConsolidationCluster(
                canonical=MemoryResponse.model_validate(c.canonical),
                merged=[MemoryResponse.model_validate(m) for m in c.merged],
            )
            for c in clusters
        ],
    )


@router.post("/conflicts", response_model=ConflictsResponse)
def find_conflicts(
    request: ConflictsRequest,
    namespace: str = Depends(get_namespace),
    consolidator: Consolidator = Depends(get_consolidator),
) -> ConflictsResponse:
    """Pairs of active memories in the same repository that may contradict each other."""
    return ConflictsResponse(
        pairs=[
            ConflictPair(
                first=MemoryResponse.model_validate(p.first),
                second=MemoryResponse.model_validate(p.second),
                similarity=p.similarity,
                reasons=list(p.reasons),
            )
            for p in consolidator.conflicts(namespace, request.repository_id)
        ]
    )


@router.get("/core", response_model=CoreResponse)
def get_core(
    repository_id: str | None = None,
    token_budget: int | None = Query(None, ge=1, le=10_000, description="Defaults to CORE_TOKEN_BUDGET."),
    namespace: str = Depends(get_namespace),
    core: CoreMemoryService = Depends(get_core_service),
) -> CoreResponse:
    """The repository's core memories that fit the budget, as a context block to load at
    the start of every session."""
    budget = token_budget or settings.core_token_budget
    memories, used, omitted = core.get(namespace, repository_id, budget)
    return CoreResponse(
        memories=[MemoryResponse.model_validate(m) for m in memories],
        context=render_memories(memories),
        total_tokens=used,
        token_budget=budget,
        omitted_for_budget=omitted,
        token_counter=core.counter.name,
    )


@router.post("/core/refresh", response_model=CoreRefreshResponse)
def refresh_core(
    request: CoreRefreshRequest,
    namespace: str = Depends(get_namespace),
    core: CoreMemoryService = Depends(get_core_service),
) -> CoreRefreshResponse:
    """Promote the most-used memories into core memory and demote ones that no longer
    fit. Defaults to a dry run."""
    result = core.refresh(
        namespace,
        request.repository_id,
        request.token_budget or settings.core_token_budget,
        settings.core_min_uses if request.min_uses is None else request.min_uses,
        dry_run=request.dry_run,
    )
    return CoreRefreshResponse(
        dry_run=request.dry_run,
        promoted=[MemoryResponse.model_validate(m) for m in result.promoted],
        demoted=[MemoryResponse.model_validate(m) for m in result.demoted],
        core=[MemoryResponse.model_validate(m) for m in result.core],
        total_tokens=result.total_tokens,
    )


@router.post("/search", response_model=MemorySearchResponse)
def search_memories(
    request: MemorySearchRequest,
    namespace: str = Depends(get_namespace),
    retriever: MemoryRetriever = Depends(get_memory_retriever),
) -> MemorySearchResponse:
    """Rank memories by relevance to `query` under the chosen strategy (default `hybrid`:
    similarity blended with recency and importance). Only active memories by default."""
    result = _retrieve(retriever, namespace, request)
    return MemorySearchResponse(**_search_fields(retriever, request, result))


@router.post("/context", response_model=MemoryContextResponse)
def build_context(
    request: MemoryContextRequest,
    namespace: str = Depends(get_namespace),
    retriever: MemoryRetriever = Depends(get_memory_retriever),
) -> MemoryContextResponse:
    """Select the most useful memories that fit `token_budget` and render them as a
    context block. Redundant memories are penalised (`diversity`, default 0.3)."""
    result = _retrieve(retriever, namespace, request)
    context = render_context(result.results)
    # Tokenizing the joined block can differ slightly from the per-line sum.
    while result.results and retriever.counter.count(context) > request.token_budget:
        dropped = result.results.pop()
        result.total_tokens -= dropped.tokens
        result.omitted_for_budget += 1
        context = render_context(result.results)
    return MemoryContextResponse(
        **_search_fields(retriever, request, result),
        context=context,
        token_budget=request.token_budget,
        token_counter=retriever.counter.name,
    )


def _retrieve(retriever: MemoryRetriever, namespace: str, request: MemorySearchRequest) -> RetrievalResult:
    return retriever.search(
        namespace,
        request.query,
        top_k=request.top_k,
        min_similarity=request.min_similarity,
        filters=SearchFilters(
            repository_id=request.repository_id,
            session_id=request.session_id,
            memory_type=request.memory_type,
            status=request.status,
            created_after=request.created_after,
            created_before=request.created_before,
        ),
        strategy=request.strategy,
        diversity=request.diversity,
        token_budget=request.token_budget,
        similarity_gap=request.similarity_gap,
        keyword=request.keyword,
        temporal=request.temporal,
        as_of=request.as_of,
    )


def _search_fields(retriever: MemoryRetriever, request: MemorySearchRequest, result: RetrievalResult) -> dict:
    return {
        "results": [
            MemorySearchResult(
                memory=MemoryResponse.model_validate(r.memory),
                score=r.score,
                similarity=r.similarity,
                recency=r.recency,
                importance=r.importance,
                tokens=r.tokens,
                keyword=r.keyword,
            )
            for r in result.results
        ],
        "model": retriever.embedder.model_name,
        "strategy": request.strategy,
        "total_tokens": result.total_tokens,
        "omitted_for_budget": result.omitted_for_budget,
        "time_range": TimeRangeResponse(**vars(result.time_range)) if result.time_range else None,
    }


@router.post("/{memory_id}/supersede", response_model=SupersedeResponse, status_code=201)
def supersede_memory(
    memory_id: UUID,
    data: MemorySupersede,
    namespace: str = Depends(get_namespace),
    service: MemoryService = Depends(get_memory_service),
) -> SupersedeResponse:
    """Replace an active memory with corrected content. The old memory becomes
    `superseded`, links to its replacement, and drops out of default search and list."""
    old, replacement = service.supersede(memory_id, namespace, data)
    return SupersedeResponse(
        superseded=MemoryResponse.model_validate(old),
        replacement=MemoryResponse.model_validate(replacement),
    )


@router.post("/{memory_id}/verify", response_model=MemoryResponse)
def verify_memory(
    memory_id: UUID,
    data: MemoryVerify,
    namespace: str = Depends(get_namespace),
    service: MemoryService = Depends(get_memory_service),
) -> MemoryResponse:
    """Record that a memory was checked against evidence (e.g. a passing test or a
    transcript). A verified hypothesis becomes a fact."""
    return MemoryResponse.model_validate(service.verify(memory_id, namespace, data))


@router.get("/{memory_id}/history", response_model=MemoryHistoryResponse)
def memory_history(
    memory_id: UUID,
    namespace: str = Depends(get_namespace),
    service: MemoryService = Depends(get_memory_service),
) -> MemoryHistoryResponse:
    """The supersession chain around a memory, including archived and superseded versions."""
    memory, newer, older = service.history(memory_id, namespace)
    return MemoryHistoryResponse(
        memory=MemoryResponse.model_validate(memory),
        newer=[MemoryResponse.model_validate(m) for m in newer],
        older=[MemoryResponse.model_validate(m) for m in older],
    )


@router.get("/{memory_id}", response_model=MemoryResponse)
def get_memory(
    memory_id: UUID,
    namespace: str = Depends(get_namespace),
    service: MemoryService = Depends(get_memory_service),
) -> MemoryResponse:
    return MemoryResponse.model_validate(service.get(memory_id, namespace))


@router.get("", response_model=MemoryListResponse)
def list_memories(
    repository_id: str | None = None,
    session_id: str | None = None,
    memory_type: MemoryType | None = None,
    status: MemoryStatus | None = Query(
        default=None, description="Archived memories are only returned when status=archived."
    ),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    namespace: str = Depends(get_namespace),
    service: MemoryService = Depends(get_memory_service),
) -> MemoryListResponse:
    memories, total = service.list(
        namespace=namespace,
        repository_id=repository_id,
        session_id=session_id,
        memory_type=memory_type,
        status=status,
        page=page,
        page_size=page_size,
    )
    return MemoryListResponse(
        memories=[MemoryResponse.model_validate(memory) for memory in memories],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.patch("/{memory_id}", response_model=MemoryResponse)
def update_memory(
    memory_id: UUID,
    data: MemoryUpdate,
    namespace: str = Depends(get_namespace),
    service: MemoryService = Depends(get_memory_service),
) -> MemoryResponse:
    return MemoryResponse.model_validate(service.update(memory_id, namespace, data))


@router.delete("/{memory_id}", response_model=MemoryResponse)
def delete_memory(
    memory_id: UUID,
    expected_version: int | None = Query(None, ge=1, description="Fail with 409 if the memory changed."),
    namespace: str = Depends(get_namespace),
    service: MemoryService = Depends(get_memory_service),
) -> MemoryResponse:
    """Archive a memory (soft delete). The archived record is returned."""
    return MemoryResponse.model_validate(service.archive(memory_id, namespace, expected_version))
