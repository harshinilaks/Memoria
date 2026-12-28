from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi.testclient import TestClient

SEARCH = "/api/v1/memories/search"
NOW = datetime.now(UTC)


def batch(client: TestClient, *items: tuple[str, datetime | None], **overrides: Any) -> list[dict[str, Any]]:
    memories = [
        {
            "agent_id": "agent",
            "session_id": "s1",
            "repository_id": "repo",
            "content": content,
            "memory_type": "fact",
            **({"created_at": created.isoformat()} if created else {}),
            **overrides,
        }
        for content, created in items
    ]
    response = client.post("/api/v1/memories/batch", json={"memories": memories})
    assert response.status_code == 201, response.text
    return [client.get(f"/api/v1/memories/{i}").json() for i in response.json()["ids"]]


def search(client: TestClient, query: str | None, **params: Any) -> dict[str, Any]:
    response = client.post(SEARCH, json={"query": query, **params})
    assert response.status_code == 200, response.text
    return response.json()


def contents(body: dict[str, Any]) -> list[str]:
    return [r["memory"]["content"] for r in body["results"]]


def test_batch_import_keeps_created_at(client: TestClient) -> None:
    when = NOW - timedelta(days=40)
    [memory] = batch(client, ("old note", when))
    assert datetime.fromisoformat(memory["created_at"]) == when
    assert datetime.fromisoformat(memory["updated_at"]) == when
    [naive] = batch(client, ("naive note", None), created_at="2025-01-02T03:04:05")
    assert naive["created_at"].startswith("2025-01-02T03:04:05")


def test_keyword_finds_exact_identifier(client: TestClient) -> None:
    filler = [(f"general note number {i} about testing and deploys", None) for i in range(30)]
    batch(client, *filler, ("call round_cents before storing amounts, never round()", None))
    body = search(client, "round_cents", strategy="similarity", keyword=True, top_k=3)
    assert "round_cents" in contents(body)[0]
    assert body["results"][0]["keyword"] is not None
    assert all(r["score"] <= 1.0 for r in body["results"])


def test_keyword_respects_filters_and_namespace(client: TestClient, act_as: Any) -> None:
    batch(client, ("zebra migration runs nightly", None))
    batch(client, ("zebra cache in other repo", None), repository_id="other")
    body = search(client, "zebra", keyword=True, repository_id="repo")
    assert contents(body) == ["zebra migration runs nightly"]
    act_as("someone-else")
    assert search(client, "zebra", keyword=True)["results"] == []


def test_keyword_without_matches_falls_back_to_strategy(client: TestClient) -> None:
    batch(client, ("auth uses JWT tokens", None))
    assert contents(search(client, "authentication tokens xylophone", keyword=True))


def test_keyword_rejected_for_recency(client: TestClient) -> None:
    response = client.post(SEARCH, json={"query": "x", "strategy": "recency", "keyword": True})
    assert response.status_code == 422


def test_created_range_and_as_of(client: TestClient) -> None:
    batch(
        client,
        ("dentist appointment booked", NOW - timedelta(days=60)),
        ("dentist appointment moved", NOW - timedelta(days=10)),
    )
    old = search(client, "dentist appointment", created_before=(NOW - timedelta(days=30)).isoformat())
    assert contents(old) == ["dentist appointment booked"]
    recent = search(client, "dentist appointment", created_after=(NOW - timedelta(days=30)).isoformat())
    assert contents(recent) == ["dentist appointment moved"]
    as_of = search(client, "dentist appointment", as_of=(NOW - timedelta(days=30)).isoformat())
    assert contents(as_of) == ["dentist appointment booked"]


def test_as_of_sees_superseded_memory_as_active(client: TestClient) -> None:
    [old] = batch(client, ("deploys go out on Fridays", NOW - timedelta(days=20)))
    response = client.post(
        f"/api/v1/memories/{old['id']}/supersede",
        json={"content": "deploys go out on Tuesdays", "agent_id": "agent", "session_id": "s2"},
    )
    assert response.status_code == 201, response.text
    assert contents(search(client, "when do deploys go out")) == ["deploys go out on Tuesdays"]
    past = search(client, "when do deploys go out", as_of=(NOW - timedelta(days=5)).isoformat())
    assert contents(past) == ["deploys go out on Fridays"]


def test_as_of_recency(client: TestClient) -> None:
    batch(client, ("first note", NOW - timedelta(days=30)), ("second note", NOW - timedelta(days=2)))
    body = search(client, None, strategy="recency", as_of=(NOW - timedelta(days=10)).isoformat())
    assert contents(body) == ["first note"]
    assert body["results"][0]["recency"] < 1.0


def test_temporal_phrase_prefers_range_without_filtering(client: TestClient) -> None:
    batch(
        client,
        ("bought a fern for the kitchen", NOW - timedelta(days=200)),
        ("bought a cactus for the desk", NOW - timedelta(days=5)),
    )
    body = search(client, "what plant did I buy in the past two weeks", temporal=True, strategy="similarity")
    assert contents(body) == ["bought a cactus for the desk", "bought a fern for the kitchen"]
    assert "past two weeks" in body["time_range"]["phrase"]
    assert body["time_range"]["end"] is not None
    plain = search(client, "what plant did I buy in the past two weeks")
    assert plain["time_range"] is None
    assert search(client, "what plant did I buy", temporal=True)["time_range"] is None


def test_temporal_brings_in_range_memories_into_the_candidates(client: TestClient) -> None:
    batch(client, *[(f"plant care note {i}", NOW - timedelta(days=300)) for i in range(30)])
    batch(client, ("watered the orchid", NOW - timedelta(days=3)))
    body = search(client, "plant care note in the past two weeks", temporal=True, strategy="similarity", top_k=3)
    assert "watered the orchid" in contents(body)
    assert "watered the orchid" not in contents(search(client, "plant care note in the past two weeks", top_k=3))


def test_temporal_relative_to_as_of(client: TestClient) -> None:
    batch(
        client,
        ("visited the museum", NOW - timedelta(days=100)),
        ("visited the aquarium", NOW - timedelta(days=60)),
    )
    body = search(
        client, "what did I visit in the past month", temporal=True, strategy="similarity",
        as_of=(NOW - timedelta(days=50)).isoformat(),
    )
    assert contents(body)[0] == "visited the aquarium"
