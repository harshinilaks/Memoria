"""Phase 7: transcripts, verification, optimistic versions, core memory, conflicts and
the recall cutoff."""

from collections.abc import Callable
from typing import Any

from fastapi.testclient import TestClient

API = "/api/v1/memories"
TRANSCRIPTS = "/api/v1/transcripts"


def create(client: TestClient, content: str, **overrides: Any) -> dict[str, Any]:
    body = {
        "content": content,
        "agent_id": "agent-1",
        "session_id": "session-1",
        "repository_id": "shop",
        "memory_type": "fact",
        "deduplicate": False,
    } | overrides
    response = client.post(API, json=body)
    assert response.status_code == 201, response.text
    return response.json()


def append(client: TestClient, session_id: str, events: list[dict[str, Any]], **overrides: Any) -> dict[str, Any]:
    body = {"session_id": session_id, "agent_id": "agent-1", "repository_id": "shop", "events": events} | overrides
    response = client.post(f"{TRANSCRIPTS}/events", json=body)
    assert response.status_code == 201, response.text
    return response.json()


class TestTranscripts:
    def test_append_numbers_events_in_order(self, client: TestClient) -> None:
        first = append(client, "repo/s1", [{"kind": "task", "content": "Add a tax helper"}])
        second = append(client, "repo/s1", [
            {"kind": "tool", "name": "run_tests", "content": "Exit code 1\nAssertionError", "is_error": False},
            {"kind": "message", "content": "Done", "metadata": {"steps": 4}},
        ])
        assert (first["first_seq"], first["count"]) == (1, 1)
        assert (second["first_seq"], second["count"]) == (2, 2)

        # Session IDs may contain slashes.
        events = client.get(f"{TRANSCRIPTS}/sessions/repo/s1").json()["events"]
        assert [(e["seq"], e["kind"], e["name"]) for e in events] == [
            (1, "task", None), (2, "tool", "run_tests"), (3, "message", None)
        ]
        assert events[2]["metadata"] == {"steps": 4}

    def test_missing_session_is_404(self, client: TestClient) -> None:
        assert client.get(f"{TRANSCRIPTS}/sessions/nope").status_code == 404

    def test_sessions_filter_by_repository_agent_and_time(self, client: TestClient) -> None:
        append(client, "a", [{"kind": "task", "content": "one"}])
        append(client, "b", [{"kind": "task", "content": "two"}], agent_id="memoria-dream")
        append(client, "c", [{"kind": "task", "content": "three"}], repository_id="other")

        sessions = client.get(f"{TRANSCRIPTS}/sessions", params={"repository_id": "shop"}).json()["sessions"]
        assert [s["session_id"] for s in sessions] == ["a", "b"]  # oldest first
        assert sessions[0]["events"] == 1 and sessions[0]["started_at"] <= sessions[0]["ended_at"]

        dreams = client.get(
            f"{TRANSCRIPTS}/sessions", params={"repository_id": "shop", "agent_id": "memoria-dream"}
        ).json()["sessions"]
        assert [s["session_id"] for s in dreams] == ["b"]

        since = sessions[0]["ended_at"]
        later = client.get(
            f"{TRANSCRIPTS}/sessions", params={"repository_id": "shop", "since": since}
        ).json()["sessions"]
        assert [s["session_id"] for s in later] == ["b"]

    def test_full_text_search(self, client: TestClient) -> None:
        append(client, "s1", [
            {"kind": "task", "content": "Implement shipping_weight_kg"},
            {"kind": "tool", "name": "run_tests", "is_error": False,
             "content": "AssertionError: Item.weight is in grams, not kilograms: divide by 1000"},
        ])
        append(client, "s2", [{"kind": "tool", "name": "run_tests", "content": "Exit code 0, 3 passed"}])
        append(client, "s3", [{"kind": "tool", "content": "weight in grams"}], repository_id="other")

        response = client.post(f"{TRANSCRIPTS}/search", json={"query": "what unit is the weight?", "repository_id": "shop"})
        hits = response.json()["results"]
        assert [h["event"]["session_id"] for h in hits] == ["s1"]
        assert "**grams**" in hits[0]["snippet"] or "**weight**" in hits[0]["snippet"]

        by_kind = client.post(f"{TRANSCRIPTS}/search", json={"query": "shipping", "kind": "tool"}).json()["results"]
        assert by_kind == []
        assert client.post(f"{TRANSCRIPTS}/search", json={"query": "?!"}).json()["results"] == []

    def test_transcripts_are_namespace_scoped(self, client: TestClient, act_as: Callable[[str], None]) -> None:
        append(client, "s1", [{"kind": "task", "content": "secret plan"}])
        act_as("team-b")
        assert client.get(f"{TRANSCRIPTS}/sessions/s1").status_code == 404
        assert client.post(f"{TRANSCRIPTS}/search", json={"query": "secret"}).json()["results"] == []
        assert client.get(f"{TRANSCRIPTS}/sessions").json()["sessions"] == []


class TestVerification:
    def test_verify_turns_a_hypothesis_into_a_fact(self, client: TestClient) -> None:
        memory = create(client, "Flaky test_checkout is caused by the clock.", memory_type="hypothesis")
        assert memory["verified_at"] is None and memory["version"] == 1

        response = client.post(f"{API}/{memory['id']}/verify", json={"evidence": "Freezing time fixed it (session 3)"})
        assert response.status_code == 200, response.text
        verified = response.json()
        assert verified["memory_type"] == "fact"
        assert verified["verified_at"] is not None
        assert verified["evidence"] == "Freezing time fixed it (session 3)"
        assert verified["version"] == 2

    def test_verify_keeps_other_types_unless_given(self, client: TestClient) -> None:
        memory = create(client, "Use integer cents.", memory_type="decision")
        assert client.post(f"{API}/{memory['id']}/verify", json={"evidence": "e"}).json()["memory_type"] == "decision"
        memory = create(client, "Prices look rounded half-up.", memory_type="observation")
        body = {"evidence": "e", "memory_type": "fact"}
        assert client.post(f"{API}/{memory['id']}/verify", json=body).json()["memory_type"] == "fact"

    def test_create_and_supersede_can_record_evidence(self, client: TestClient) -> None:
        memory = create(client, "Port 8000.", evidence="docker-compose.yml", verified=True)
        assert memory["verified_at"] and memory["evidence"] == "docker-compose.yml"
        replaced = client.post(f"{API}/{memory['id']}/supersede", json={
            "content": "Port 9000.", "agent_id": "a", "session_id": "s", "evidence": "compose changed", "verified": True,
        }).json()["replacement"]
        assert replaced["verified_at"] and replaced["evidence"] == "compose changed"

    def test_only_active_memories_can_be_verified(self, client: TestClient) -> None:
        memory = create(client, "Old note.")
        client.post(f"{API}/{memory['id']}/supersede", json={"content": "New note.", "agent_id": "a", "session_id": "s"})
        assert client.post(f"{API}/{memory['id']}/verify", json={"evidence": "e"}).status_code == 409
        archived = create(client, "Archived note.")
        client.delete(f"{API}/{archived['id']}")
        assert client.post(f"{API}/{archived['id']}/verify", json={"evidence": "e"}).status_code == 404

    def test_verified_label_in_context(self, client: TestClient) -> None:
        memory = create(client, "Money is stored in integer cents.")
        client.post(f"{API}/{memory['id']}/verify", json={"evidence": "tests"})
        context = client.post(f"{API}/context", json={"query": "money cents", "token_budget": 200}).json()
        assert "- [fact, verified] Money is stored in integer cents." in context["context"]


class TestVersions:
    def test_stale_update_is_rejected(self, client: TestClient) -> None:
        memory = create(client, "Deploys happen on Tuesdays.")
        ok = client.patch(f"{API}/{memory['id']}", json={"content": "Deploys happen on Wednesdays.", "expected_version": 1})
        assert ok.status_code == 200 and ok.json()["version"] == 2

        stale = client.patch(f"{API}/{memory['id']}", json={"content": "Deploys happen on Fridays.", "expected_version": 1})
        assert stale.status_code == 409
        assert "version 2" in stale.json()["detail"]
        assert client.get(f"{API}/{memory['id']}").json()["content"] == "Deploys happen on Wednesdays."

    def test_without_expected_version_updates_still_apply(self, client: TestClient) -> None:
        memory = create(client, "A.")
        assert client.patch(f"{API}/{memory['id']}", json={"importance_score": 0.9}).status_code == 200

    def test_stale_supersede_verify_and_archive_are_rejected(self, client: TestClient) -> None:
        memory = create(client, "B.")
        client.patch(f"{API}/{memory['id']}", json={"importance_score": 0.9})
        mid = memory["id"]
        supersede = {"content": "C.", "agent_id": "a", "session_id": "s", "expected_version": 1}
        assert client.post(f"{API}/{mid}/supersede", json=supersede).status_code == 409
        assert client.post(f"{API}/{mid}/verify", json={"evidence": "e", "expected_version": 1}).status_code == 409
        assert client.delete(f"{API}/{mid}", params={"expected_version": 1}).status_code == 409
        assert client.delete(f"{API}/{mid}", params={"expected_version": 2}).status_code == 200

    def test_reads_do_not_change_the_version(self, client: TestClient) -> None:
        memory = create(client, "Payments use Stripe.")
        client.post(f"{API}/search", json={"query": "payments stripe"})
        client.post(f"{API}/context", json={"query": "payments", "token_budget": 100})
        fetched = client.get(f"{API}/{memory['id']}").json()
        assert fetched["version"] == 1
        assert fetched["access_count"] == 2
        assert fetched["updated_at"] == memory["updated_at"]


class TestSupersedeWithExisting:
    def test_supersede_by_an_existing_memory(self, client: TestClient) -> None:
        old = create(client, "Timeout is 30s.")
        new = create(client, "Timeout is 5s.")
        response = client.post(f"{API}/{old['id']}/supersede", json={"replacement_id": new["id"], "agent_id": "a", "session_id": "s"})
        assert response.status_code == 201, response.text
        assert response.json()["superseded"]["superseded_by_id"] == new["id"]
        assert response.json()["replacement"]["id"] == new["id"]

    def test_content_or_replacement_id_but_not_both(self, client: TestClient) -> None:
        old = create(client, "X.")
        assert client.post(f"{API}/{old['id']}/supersede", json={"agent_id": "a", "session_id": "s"}).status_code == 422
        both = {"agent_id": "a", "session_id": "s", "content": "Y.", "replacement_id": old["id"]}
        assert client.post(f"{API}/{old['id']}/supersede", json=both).status_code == 422

    def test_cannot_supersede_by_itself_inactive_or_another_repository(self, client: TestClient) -> None:
        old = create(client, "X.")
        elsewhere = create(client, "Y.", repository_id="other")
        assert client.post(
            f"{API}/{old['id']}/supersede", json={"agent_id": "a", "session_id": "s", "replacement_id": elsewhere["id"]}
        ).status_code == 409
        archived = create(client, "Z.")
        client.delete(f"{API}/{archived['id']}")
        assert client.post(
            f"{API}/{old['id']}/supersede", json={"agent_id": "a", "session_id": "s", "replacement_id": old["id"]}
        ).status_code in (409, 422)
        assert client.post(
            f"{API}/{old['id']}/supersede", json={"agent_id": "a", "session_id": "s", "replacement_id": archived["id"]}
        ).status_code == 404


class TestCore:
    def test_pinned_memories_are_core(self, client: TestClient) -> None:
        pinned = create(client, "Run tests with `make test`.")
        create(client, "Not core.")
        client.patch(f"{API}/{pinned['id']}", json={"core": True})

        core = client.get(f"{API}/core", params={"repository_id": "shop"}).json()
        assert [m["id"] for m in core["memories"]] == [pinned["id"]]
        assert core["context"] == "- [fact] Run tests with `make test`."
        assert 0 < core["total_tokens"] <= core["token_budget"]
        # Loading core memory is not a use.
        assert client.get(f"{API}/{pinned['id']}").json()["access_count"] == 0
        assert client.get(f"{API}/core", params={"repository_id": "other"}).json()["memories"] == []

    def test_refresh_promotes_used_memories_and_respects_the_budget(self, client: TestClient) -> None:
        used = create(client, "Money is stored in integer cents.")
        verified = create(client, "Slugs are lowercase ASCII.")
        hypothesis = create(client, "Money might be rounded half-even.", memory_type="hypothesis")
        unused = create(client, "The logo is blue.")
        for _ in range(2):
            client.post(f"{API}/search", json={"query": "money cents", "repository_id": "shop", "top_k": 2})
        client.post(f"{API}/{verified['id']}/verify", json={"evidence": "tests"})

        dry = client.post(f"{API}/core/refresh", json={"repository_id": "shop"}).json()
        assert dry["dry_run"] is True
        promoted = {m["id"] for m in dry["promoted"]}
        assert {used["id"], verified["id"]} <= promoted
        assert hypothesis["id"] not in promoted and unused["id"] not in promoted
        assert client.get(f"{API}/core", params={"repository_id": "shop"}).json()["memories"] == []

        applied = client.post(f"{API}/core/refresh", json={"repository_id": "shop", "dry_run": False}).json()
        assert {m["id"] for m in applied["core"]} == promoted

        tight = client.post(
            f"{API}/core/refresh", json={"repository_id": "shop", "dry_run": False, "token_budget": 12}
        ).json()
        assert len(tight["core"]) < len(applied["core"]) and tight["demoted"]
        assert tight["total_tokens"] <= 12

    def test_core_get_respects_its_budget(self, client: TestClient) -> None:
        for i in range(5):
            m = create(client, f"Core rule number {i} about the checkout flow.")
            client.patch(f"{API}/{m['id']}", json={"core": True})
        core = client.get(f"{API}/core", params={"repository_id": "shop", "token_budget": 25}).json()
        assert core["total_tokens"] <= 25
        assert core["omitted_for_budget"] == 5 - len(core["memories"]) > 0


class TestConflicts:
    def test_reports_contradicting_pairs_across_types(self, client: TestClient) -> None:
        a = create(client, "The API server listens on port 8000.")
        b = create(client, "The API server listens on port 9000.", memory_type="decision")
        create(client, "The API server listens on port 9000.", repository_id="other")
        pairs = client.post(f"{API}/conflicts", json={"repository_id": "shop"}).json()["pairs"]
        assert len(pairs) == 1
        assert {pairs[0]["first"]["id"], pairs[0]["second"]["id"]} == {a["id"], b["id"]}
        assert pairs[0]["reasons"]


class TestRecallCutoff:
    def test_similarity_gap_drops_weak_matches(self, client: TestClient) -> None:
        create(client, "Refunds go through the refunds service.")
        create(client, "Refunds go through the refunds service queue worker.")
        create(client, "The logo is blue and the font is Inter.")
        body = {"query": "how do refunds work in the refunds service", "strategy": "similarity", "top_k": 10}
        everything = client.post(f"{API}/search", json=body).json()["results"]
        cut = client.post(f"{API}/search", json=body | {"similarity_gap": 0.05}).json()["results"]
        assert len(everything) == 3
        assert 1 <= len(cut) < 3
        best = everything[0]["similarity"]
        assert all(r["similarity"] >= best - 0.05 for r in cut)

        context = client.post(f"{API}/context", json=body | {"token_budget": 500, "similarity_gap": 0.05}).json()
        assert "logo" not in context["context"]
