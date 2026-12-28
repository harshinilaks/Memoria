"""Retrieval benchmark: a labelled set of memories and questions, scored per strategy.

Memories are written through the REST API, then backdated in the database so that
recency ranking sees realistic ages. Each configuration (strategy and diversity) is
scored on:

- ranking: precision@k, recall@k, MRR and nDCG@k. Near-duplicates count as one piece of
  knowledge for recall, so returning both copies does not raise it.
- staleness: share of questions with an outdated answer in the top k.
- redundancy: share of returned results that repeat an earlier result's knowledge.
- leakage: results from another repository (should always be 0).
- context budget: how much of the relevant knowledge `/memories/context` fits into a
  token budget, and how many of those tokens are relevant.
- latency of create, search and context calls.
"""

import json
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from importlib import resources
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import text
from sqlalchemy.orm import Session

from memoria.benchmarks.metrics import (
    latency_summary,
    mean,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

API = "/api/v1/memories"
AGENT_ID = "memoria-bench"
FILLER_REPOSITORY = "bench/filler"


@dataclass
class DatasetMemory:
    label: str
    content: str
    memory_type: str = "fact"
    age_days: float = 0.0
    importance: float | None = None
    repository: str | None = None
    supersedes: str | None = None
    duplicate_of: str | None = None


@dataclass
class DatasetQuery:
    query: str
    relevant: list[str]
    stale: list[str] = field(default_factory=list)


@dataclass
class RetrievalDataset:
    name: str
    repository: str
    memories: list[DatasetMemory]
    queries: list[DatasetQuery]
    description: str = ""

    @classmethod
    def load(cls, path: Path | None = None) -> "RetrievalDataset":
        raw = (
            Path(path).read_text()
            if path
            else resources.files("memoria.benchmarks").joinpath("data/retrieval.json").read_text()
        )
        data = json.loads(raw)
        return cls(
            name=data["name"],
            repository=data["repository"],
            description=data.get("description", ""),
            memories=[DatasetMemory(**m) for m in data["memories"]],
            queries=[DatasetQuery(**q) for q in data["queries"]],
        )

    def root(self, label: str) -> str:
        """The piece of knowledge a label stands for: duplicates map to their original."""
        by_label = {m.label: m for m in self.memories}
        memory = by_label.get(label)
        return memory.duplicate_of if memory and memory.duplicate_of else label

    def other_repository_labels(self) -> set[str]:
        return {m.label for m in self.memories if m.repository and m.repository != self.repository}


@dataclass(frozen=True)
class RetrievalConfig:
    name: str
    strategy: str
    diversity: float = 0.0
    similarity_gap: float | None = None
    keyword: bool = False


DEFAULT_CONFIGS = (
    RetrievalConfig("similarity", "similarity"),
    RetrievalConfig("hybrid", "hybrid"),
    RetrievalConfig("hybrid+keyword", "hybrid", keyword=True),
    RetrievalConfig("hybrid+diversity", "hybrid", 0.3),
    RetrievalConfig("hybrid+diversity+gap", "hybrid", 0.3, 0.1),
    RetrievalConfig("recency", "recency"),
)


def _check(response: httpx.Response) -> dict[str, Any]:
    if response.status_code >= 400:
        raise RuntimeError(f"{response.request.method} {response.request.url.path} -> {response.status_code}: {response.text}")
    return response.json()


def _timed(http: httpx.Client, method: str, path: str, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
    started = time.perf_counter()
    result = _check(http.request(method, path, json=body))
    return result, time.perf_counter() - started


def load_dataset(http: httpx.Client, db: Session, dataset: RetrievalDataset) -> tuple[dict[str, str], list[float]]:
    """Write the dataset through the API and backdate it. Returns label -> id and write latencies."""
    ids: dict[str, str] = {}
    seconds: list[float] = []
    for m in dataset.memories:
        body: dict[str, Any] = {"content": m.content, "agent_id": AGENT_ID, "session_id": "bench-load"}
        if m.importance is not None:
            body["importance_score"] = m.importance
        if m.supersedes:
            result, took = _timed(http, "POST", f"{API}/{ids[m.supersedes]}/supersede", body)
            ids[m.label] = result["replacement"]["id"]
        else:
            body |= {
                "memory_type": m.memory_type,
                "repository_id": m.repository or dataset.repository,
                "deduplicate": False,
            }
            result, took = _timed(http, "POST", API, body)
            ids[m.label] = result["id"]
        seconds.append(took)

    now = datetime.now(timezone.utc)
    for m in dataset.memories:
        when = now - timedelta(days=m.age_days)
        db.execute(
            text("UPDATE memories SET created_at = :when, updated_at = :when WHERE id = :id"),
            {"when": when, "id": ids[m.label]},
        )
    db.commit()
    return ids, seconds


FILLER_TEAMS = ["billing", "ledger", "risk", "growth", "platform", "mobile", "data", "support"]
FILLER_TOPICS = [
    "owns the {x} dashboard and is paged for its alerts",
    "keeps the {x} runbook in the wiki under Operations",
    "rotates the {x} credentials every 90 days",
    "runs the {x} batch job nightly at 02:00 UTC",
    "deprecated the {x} endpoint in favour of the v2 API",
    "tracks {x} incidents in the weekly reliability review",
]
FILLER_THINGS = ["invoice", "payout", "chargeback", "ledger", "onboarding", "statement", "dispute", "settlement"]


def load_filler(http: httpx.Client, count: int, seed: int) -> list[float]:
    """Unrelated memories in another repository, to measure latency at a larger size."""
    rng = random.Random(seed)
    seconds = []
    for i in range(count):
        content = (
            f"The {rng.choice(FILLER_TEAMS)} team "
            + rng.choice(FILLER_TOPICS).format(x=rng.choice(FILLER_THINGS))
            + f" (note {i})."
        )
        body = {
            "content": content,
            "memory_type": "fact",
            "agent_id": AGENT_ID,
            "session_id": "bench-filler",
            "repository_id": FILLER_REPOSITORY,
            "deduplicate": False,
        }
        seconds.append(_timed(http, "POST", API, body)[1])
    return seconds


def _redundancy(roots: list[str]) -> float:
    if not roots:
        return 0.0
    return sum(1 for i, r in enumerate(roots) if r in roots[:i]) / len(roots)


def run_retrieval_benchmark(
    http: httpx.Client,
    db: Session,
    dataset: RetrievalDataset | None = None,
    configs: tuple[RetrievalConfig, ...] = DEFAULT_CONFIGS,
    k: int = 5,
    token_budget: int = 150,
    filler: int = 0,
    repeats: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """`http` must be scoped to an empty namespace (or a fresh database)."""
    dataset = dataset or RetrievalDataset.load()
    ids, create_seconds = load_dataset(http, db, dataset)
    create_seconds += load_filler(http, filler, seed)
    labels = {memory_id: label for label, memory_id in ids.items()}
    other_repo = dataset.other_repository_labels()

    embedder = token_counter = None
    configs_out = []
    for config in configs:
        per_query: list[dict[str, Any]] = []
        search_seconds: list[float] = []
        context_seconds: list[float] = []
        for _ in range(repeats):
            per_query = []
            for q in dataset.queries:
                body = {
                    "query": q.query,
                    "strategy": config.strategy,
                    "diversity": config.diversity,
                    "repository_id": dataset.repository,
                }
                if config.similarity_gap is not None:
                    body["similarity_gap"] = config.similarity_gap
                if config.keyword:
                    body["keyword"] = True
                search, took = _timed(http, "POST", f"{API}/search", body | {"top_k": k})
                search_seconds.append(took)
                context, took = _timed(http, "POST", f"{API}/context", body | {"token_budget": token_budget})
                context_seconds.append(took)
                embedder, token_counter = search["model"], context["token_counter"]

                ranked = [labels.get(r["memory"]["id"], "?") for r in search["results"]]
                in_context = [labels.get(r["memory"]["id"], "?") for r in context["results"]]
                relevant = set(q.relevant)
                relevant_roots = {dataset.root(label) for label in relevant}
                ranked_roots = [dataset.root(label) for label in ranked]
                context_roots = {dataset.root(label) for label in in_context}
                per_query.append({
                    "query": q.query,
                    "ranked": ranked,
                    "context": in_context,
                    "precision_at_k": precision_at_k(ranked, relevant, k),
                    "recall_at_k": recall_at_k(ranked_roots, relevant_roots, k),
                    "mrr": reciprocal_rank(ranked, relevant),
                    "ndcg_at_k": ndcg_at_k(ranked_roots, relevant_roots, k),
                    "stale": bool(set(ranked) & set(q.stale)) if q.stale else None,
                    "redundancy": _redundancy(ranked_roots),
                    "leaked": sum(1 for label in ranked if label in other_repo),
                    "context_recall": len(context_roots & relevant_roots) / len(relevant_roots),
                    "context_precision": (
                        sum(1 for label in in_context if label in relevant) / len(in_context) if in_context else 0.0
                    ),
                    "context_tokens": context["total_tokens"],
                })

        stale = [q["stale"] for q in per_query if q["stale"] is not None]
        configs_out.append({
            "name": config.name,
            "strategy": config.strategy,
            "diversity": config.diversity,
            "similarity_gap": config.similarity_gap,
            "keyword": config.keyword,
            "precision_at_k": mean([q["precision_at_k"] for q in per_query]),
            "recall_at_k": mean([q["recall_at_k"] for q in per_query]),
            "mrr": mean([q["mrr"] for q in per_query]),
            "ndcg_at_k": mean([q["ndcg_at_k"] for q in per_query]),
            "stale_rate": mean([float(s) for s in stale]) if stale else None,
            "redundancy": mean([q["redundancy"] for q in per_query]),
            "leaked": sum(q["leaked"] for q in per_query),
            "context_recall": mean([q["context_recall"] for q in per_query]),
            "context_precision": mean([q["context_precision"] for q in per_query]),
            "context_tokens": mean([q["context_tokens"] for q in per_query]),
            "search_latency": latency_summary(search_seconds),
            "context_latency": latency_summary(context_seconds),
            "queries": per_query,
        })

    return {
        "benchmark": "retrieval",
        "settings": {
            "dataset": dataset.name,
            "memories": len(dataset.memories),
            "queries": len(dataset.queries),
            "filler": filler,
            "k": k,
            "token_budget": token_budget,
            "repeats": repeats,
            "seed": seed,
            "embedder": embedder,
            "token_counter": token_counter,
        },
        "create_latency": latency_summary(create_seconds),
        "configs": configs_out,
    }
