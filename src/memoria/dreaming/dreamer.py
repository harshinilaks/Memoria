"""Dreaming: an offline pass over a repository's memory, run between sessions.

It reads the transcripts of sessions since the last dream and checks the memories against
them, the way the record of what actually happened can correct a note that was wrong when
it was written. It then merges duplicates, resolves contradictions where one side is
verified, and recomputes core memory.

1. Review: a `Judge` reads each new transcript with the current memories and proposes
   changes (supersede, create, verify or archive), each with evidence from the transcript.
2. Consolidate near-duplicates (`POST /memories/consolidate`).
3. Contradictions: where exactly one memory of a conflicting pair is verified, the other
   is superseded by it. Other pairs are only reported.
4. Refresh core memory (`POST /memories/core/refresh`).

Everything goes through the REST API, so the usual lifecycle rules and version checks
apply. Without `apply` nothing changes and the report shows what would. An applied dream
is recorded as a transcript session of the `memoria-dream` agent, which also marks where
the next dream starts.
"""

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Protocol

from memoria.integrations.client import MemoriaAPIError, MemoriaClient

DREAM_AGENT = "memoria-dream"
Action = Literal["supersede", "create", "verify", "archive"]
ACTIONS = ("supersede", "create", "verify", "archive")


@dataclass
class Proposal:
    action: Action
    reason: str
    memory_id: str | None = None
    content: str | None = None
    memory_type: str = "fact"
    evidence: str | None = None
    session_id: str | None = None
    status: str = "proposed"  # proposed | applied | skipped | failed
    detail: str | None = None


class Judge(Protocol):
    name: str

    def review(self, events: list[dict[str, Any]], memories: list[dict[str, Any]]) -> list[Proposal]:
        """Proposals for one session's transcript events, given the active memories."""
        ...


@dataclass
class DreamReport:
    repository_id: str | None
    dry_run: bool
    judge: str | None
    sessions: list[str] = field(default_factory=list)
    proposals: list[Proposal] = field(default_factory=list)
    consolidated: list[dict[str, Any]] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    core: dict[str, Any] = field(default_factory=dict)
    dream_session_id: str | None = None
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def applied(self) -> int:
        return sum(p.status == "applied" for p in self.proposals) + sum(
            c["status"] == "applied" for c in self.conflicts
        ) + (0 if self.dry_run else len(self.consolidated))

    def markdown(self) -> str:
        mode = "dry run (nothing changed)" if self.dry_run else "applied"
        lines = [
            f"# Dream report: `{self.repository_id}`",
            "",
            f"{mode}; judge `{self.judge or 'none'}`; {len(self.sessions)} new session(s): "
            + (", ".join(f"`{s}`" for s in self.sessions) or "none"),
            "",
            "## Proposals from transcripts",
            "",
        ]
        lines += [
            f"- **{p.action}** {p.memory_id or ''} {('→ ' + p.content) if p.content else ''} "
            f"[{p.status}{': ' + p.detail if p.detail else ''}]\n  - reason: {p.reason}"
            + (f"\n  - evidence: {p.evidence}" if p.evidence else "")
            for p in self.proposals
        ] or ["None."]
        lines += ["", "## Duplicates merged", ""]
        lines += [
            f"- keep `{c['canonical']}`, merge {', '.join(f'`{m}`' for m in c['merged'])}" for c in self.consolidated
        ] or ["None."]
        lines += ["", "## Contradictions", ""]
        lines += [
            f"- `{c['first']}` vs `{c['second']}` ({', '.join(c['reasons'])}): {c['resolution']} [{c['status']}]"
            for c in self.conflicts
        ] or ["None."]
        lines += [
            "",
            "## Core memory",
            "",
            f"Promoted {len(self.core.get('promoted', []))}, demoted {len(self.core.get('demoted', []))}, "
            f"{len(self.core.get('core', []))} core memories using {self.core.get('total_tokens', 0)} tokens.",
        ]
        return "\n".join(lines) + "\n"


class Dreamer:
    def __init__(
        self,
        api: MemoriaClient,
        repository_id: str | None,
        judge: Judge | None = None,
        *,
        core_token_budget: int | None = None,
        core_min_uses: int | None = None,
        max_sessions: int = 50,
    ):
        self.api = api
        self.repository_id = repository_id
        self.judge = judge
        self.core_token_budget = core_token_budget
        self.core_min_uses = core_min_uses
        self.max_sessions = max_sessions

    async def run(self, apply: bool = False, sessions: list[str] | None = None) -> DreamReport:
        report = DreamReport(self.repository_id, dry_run=not apply, judge=self.judge.name if self.judge else None)
        dream_session = f"dream-{uuid.uuid4().hex[:12]}"
        report.sessions = sessions if sessions is not None else await self._new_sessions()

        if self.judge is not None:
            for session_id in report.sessions:
                memories = await self._memories()
                events = (await self.api.transcript(session_id))["events"]
                for proposal in self._validate(self.judge.review(events, memories), memories):
                    proposal.session_id = session_id
                    report.proposals.append(proposal)
                    if apply and proposal.status == "proposed":
                        await self._apply(proposal, memories, dream_session)

        consolidation = await self.api.consolidate(repository_id=self.repository_id, dry_run=not apply)
        report.consolidated = [
            {"canonical": c["canonical"]["id"], "merged": [m["id"] for m in c["merged"]]}
            for c in consolidation["clusters"]
        ]

        for pair in (await self.api.conflicts(repository_id=self.repository_id))["pairs"]:
            report.conflicts.append(await self._resolve(pair, apply, dream_session))

        core = await self.api.refresh_core(
            **_present(
                repository_id=self.repository_id,
                token_budget=self.core_token_budget,
                min_uses=self.core_min_uses,
                dry_run=not apply,
            )
        )
        report.core = {
            "promoted": [m["id"] for m in core["promoted"]],
            "demoted": [m["id"] for m in core["demoted"]],
            "core": [m["id"] for m in core["core"]],
            "total_tokens": core["total_tokens"],
        }

        if apply:
            report.dream_session_id = dream_session
            await self._record(report, dream_session)
        return report

    async def _new_sessions(self) -> list[str]:
        last = await self.api.transcript_sessions(repository_id=self.repository_id, agent_id=DREAM_AGENT, limit=1)
        since = last["sessions"][-1]["ended_at"] if last["sessions"] else None
        found = await self.api.transcript_sessions(
            repository_id=self.repository_id, since=since, limit=self.max_sessions
        )
        return [s["session_id"] for s in found["sessions"] if s["agent_id"] != DREAM_AGENT]

    async def _memories(self) -> list[dict[str, Any]]:
        memories, page = [], 1
        while True:
            batch = await self.api.list(
                repository_id=self.repository_id, status="active", page=page, page_size=100
            )
            memories += batch["memories"]
            if len(memories) >= batch["total"] or not batch["memories"]:
                return memories
            page += 1

    @staticmethod
    def _validate(proposals: list[Proposal], memories: list[dict[str, Any]]) -> list[Proposal]:
        known = {m["id"] for m in memories}
        for p in proposals:
            if p.action not in ACTIONS:
                p.status, p.detail = "skipped", f"unknown action {p.action!r}"
            elif p.action != "create" and p.memory_id not in known:
                p.status, p.detail = "skipped", "not an active memory of this repository"
            elif p.action in ("supersede", "create") and not p.content:
                p.status, p.detail = "skipped", "no content"
        return proposals

    async def _apply(self, p: Proposal, memories: list[dict[str, Any]], dream_session: str) -> None:
        version = next((m["version"] for m in memories if m["id"] == p.memory_id), None)
        evidence = f"{p.evidence or p.reason} (transcript {p.session_id})"
        try:
            if p.action == "supersede":
                assert p.memory_id is not None
                result = await self.api.supersede(
                    p.memory_id, content=p.content, memory_type=p.memory_type, agent_id=DREAM_AGENT,
                    session_id=dream_session, evidence=evidence, verified=True, expected_version=version,
                )
                p.detail = f"replacement {result['replacement']['id']}"
            elif p.action == "create":
                result = await self.api.create(
                    content=p.content, memory_type=p.memory_type, agent_id=DREAM_AGENT, session_id=dream_session,
                    repository_id=self.repository_id, evidence=evidence, verified=True,
                )
                p.detail = ("merged into " if result["deduplicated"] else "stored ") + result["id"]
            elif p.action == "verify":
                assert p.memory_id is not None
                await self.api.verify(p.memory_id, evidence=evidence, expected_version=version)
            else:
                assert p.memory_id is not None
                await self.api.archive(p.memory_id, expected_version=version)
            p.status = "applied"
        except MemoriaAPIError as exc:  # e.g. 409: changed since it was read
            p.status, p.detail = "failed", str(exc)

    async def _resolve(self, pair: dict[str, Any], apply: bool, dream_session: str) -> dict[str, Any]:
        first, second = pair["first"], pair["second"]
        entry = {"first": first["id"], "second": second["id"], "reasons": pair["reasons"], "status": "reported"}
        verified = [m for m in (first, second) if m["verified_at"]]
        if len(verified) != 1:
            entry["resolution"] = "needs review: neither or both are verified"
            return entry
        winner = verified[0]
        loser = second if winner is first else first
        entry["resolution"] = f"supersede `{loser['id']}` by verified `{winner['id']}`"
        if apply:
            try:
                await self.api.supersede(
                    loser["id"], replacement_id=winner["id"], agent_id=DREAM_AGENT, session_id=dream_session,
                    expected_version=loser["version"],
                )
                entry["status"] = "applied"
            except MemoriaAPIError as exc:
                entry["status"], entry["resolution"] = "failed", f"{entry['resolution']}: {exc}"
        return entry

    async def _record(self, report: DreamReport, dream_session: str) -> None:
        events: list[dict[str, Any]] = [{
            "kind": "task",
            "content": f"Dream over sessions: {', '.join(report.sessions) or 'none'}",
        }]
        events += [
            {"kind": "note", "name": p.action, "content": f"{p.memory_id or ''} {p.content or ''}\n{p.reason}",
             "metadata": {"status": p.status, "session_id": p.session_id}}
            for p in report.proposals
        ]
        events.append({"kind": "message", "content": report.markdown()[:20_000]})
        await self.api.append_transcript(
            session_id=dream_session, agent_id=DREAM_AGENT, repository_id=self.repository_id, events=events
        )


def _present(**values: Any) -> dict[str, Any]:
    return {k: v for k, v in values.items() if v is not None}
