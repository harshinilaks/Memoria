from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from memoria.database.models import Memory
from memoria.retrieval.tokens import CharacterTokenCounter

SEARCH = "/api/v1/memories/search"
CONTEXT = "/api/v1/memories/context"
counter = CharacterTokenCounter()


def create(client: TestClient, content: str, **overrides: Any) -> dict[str, Any]:
    payload = {
        "agent_id": "agent",
        "session_id": "s1",
        "repository_id": "repo",
        "content": content,
        "memory_type": "fact",
        "deduplicate": False,
        **overrides,
    }
    response = client.post("/api/v1/memories", json=payload)
    assert response.status_code == 201, response.text
    return response.json()["memory"] if "memory" in response.json() else response.json()


def post(client: TestClient, url: str, **body: Any) -> dict[str, Any]:
    response = client.post(url, json=body)
    assert response.status_code == 200, response.text
    return response.json()


def age(db: Session, memory_id: str, days: float) -> None:
    db.get(Memory, memory_id).updated_at = datetime.now(timezone.utc) - timedelta(days=days)
    db.commit()


class TestStrategies:
    def test_similarity_strategy_ranks_by_similarity_only(self, client: TestClient, db_session: Session) -> None:
        old = create(client, "cache uses redis for sessions")
        create(client, "cache uses redis")
        age(db_session, old["id"], 365)
        body = post(client, SEARCH, query="cache uses redis for sessions", strategy="similarity")
        assert body["strategy"] == "similarity"
        assert body["results"][0]["memory"]["id"] == old["id"]
        assert all(r["score"] == r["similarity"] for r in body["results"])

    def test_hybrid_is_the_default(self, client: TestClient) -> None:
        create(client, "cache uses redis")
        assert post(client, SEARCH, query="redis")["strategy"] == "hybrid"

    def test_recency_strategy_needs_no_query(self, client: TestClient, db_session: Session) -> None:
        oldest = create(client, "first memory")
        middle = create(client, "second memory")
        newest = create(client, "third memory")
        age(db_session, oldest["id"], 10)
        age(db_session, middle["id"], 5)
        body = post(client, SEARCH, strategy="recency", repository_id="repo")
        assert [r["memory"]["id"] for r in body["results"]] == [newest["id"], middle["id"], oldest["id"]]
        assert all(r["similarity"] is None for r in body["results"])

    def test_recency_with_query_reports_and_filters_similarity(self, client: TestClient) -> None:
        create(client, "cache uses redis")
        create(client, "frontend uses react")
        body = post(client, SEARCH, query="redis cache", strategy="recency", min_similarity=0.3)
        assert [r["memory"]["content"] for r in body["results"]] == ["cache uses redis"]
        assert body["results"][0]["similarity"] >= 0.3

    def test_semantic_strategies_require_a_query(self, client: TestClient) -> None:
        for strategy in ("hybrid", "similarity"):
            response = client.post(SEARCH, json={"strategy": strategy})
            assert response.status_code == 422


class TestTokenBudget:
    def test_results_report_token_counts(self, client: TestClient) -> None:
        create(client, "cache uses redis")
        [result] = post(client, SEARCH, query="redis")["results"]
        assert result["tokens"] == counter.count("- [fact] cache uses redis\n")

    def test_search_respects_token_budget(self, client: TestClient) -> None:
        for i in range(5):
            create(client, f"redis cache detail number {i} " + "x" * 40)
        unlimited = post(client, SEARCH, query="redis cache detail")
        assert len(unlimited["results"]) == 5
        per_item = unlimited["results"][0]["tokens"]

        body = post(client, SEARCH, query="redis cache detail", token_budget=per_item * 2 + 1)
        assert len(body["results"]) == 2
        assert body["total_tokens"] == sum(r["tokens"] for r in body["results"]) <= per_item * 2 + 1
        assert body["omitted_for_budget"] == 3


class TestContext:
    def test_context_renders_selected_memories_within_budget(self, client: TestClient) -> None:
        create(client, "auth uses JWT tokens")
        create(client, "JWT tokens expire after one hour")
        create(client, "frontend uses react")
        body = post(client, CONTEXT, query="JWT auth tokens", token_budget=200, min_similarity=0.2)
        lines = body["context"].split("\n")
        assert lines == [render_memory_line(r) for r in body["results"]]
        assert len(lines) == 2
        assert counter.count(body["context"]) <= body["total_tokens"] <= 200
        assert body["token_budget"] == 200
        assert body["token_counter"] == "chars/4"

    def test_tiny_budget_returns_empty_context(self, client: TestClient) -> None:
        create(client, "auth uses JWT tokens")
        body = post(client, CONTEXT, query="JWT", token_budget=2)
        assert body["results"] == []
        assert body["context"] == ""
        assert body["omitted_for_budget"] == 1

    def test_context_requires_budget(self, client: TestClient) -> None:
        assert client.post(CONTEXT, json={"query": "JWT"}).status_code == 422

    def test_diversity_skips_near_duplicates(self, client: TestClient) -> None:
        create(client, "cache uses redis for user sessions")
        create(client, "cache uses redis for user session data")
        create(client, "redis runs on port 6379")
        query = {"query": "redis cache sessions", "top_k": 2, "token_budget": 500}
        plain = post(client, CONTEXT, diversity=0.0, **query)
        diverse = post(client, CONTEXT, diversity=0.7, **query)
        assert [r["memory"]["content"] for r in plain["results"]] == [
            "cache uses redis for user sessions",
            "cache uses redis for user session data",
        ]
        assert [r["memory"]["content"] for r in diverse["results"]] == [
            "cache uses redis for user sessions",
            "redis runs on port 6379",
        ]

    def test_only_selected_memories_are_marked_accessed(self, client: TestClient, db_session: Session) -> None:
        picked = create(client, "auth uses JWT tokens")
        skipped = create(client, "auth uses JWT tokens " + "and a very long explanation " * 20)
        body = post(client, CONTEXT, query="JWT auth", token_budget=20)
        assert [r["memory"]["id"] for r in body["results"]] == [picked["id"]]
        db_session.expire_all()
        assert db_session.get(Memory, picked["id"]).last_accessed_at is not None
        assert db_session.get(Memory, skipped["id"]).last_accessed_at is None


def render_memory_line(result: dict[str, Any]) -> str:
    memory = result["memory"]
    return f"- [{memory['memory_type']}] {memory['content']}"
