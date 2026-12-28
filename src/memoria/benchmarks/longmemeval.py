"""LongMemEval (Wu et al., "LongMemEval: Benchmarking Chat Assistants on Long-Term
Interactive Memory", ICLR 2025) on Memoria.

Each question comes with its own chat history (about 50 timestamped sessions in
LongMemEval_S) and labels for the turns and sessions that hold the answer. For every
question the history is imported into Memoria as memories (one per user turn or per
session, backdated so the question is asked "now"), searched with the question, and
scored with the official retrieval metrics: recall_any@k, recall_all@k and ndcg_any@k at
turn and session level, with turn rankings also converted to session rankings.
Abstention questions and questions without a labelled answer turn are excluded, as in
the official evaluation.

Compared systems: Memoria's search strategies, Memoria's transcript search, and BM25 on
whitespace tokens (the paper's `flat-bm25` baseline).

Optionally (`--reader`), a model answers each question from what Memoria retrieved and a
judge model grades the answer with the official LongMemEval prompts. This is the
benchmark's headline QA accuracy; it needs an LLM API.

Data: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned (MIT licence).
Evaluation logic follows https://github.com/xiaowu0162/LongMemEval (MIT licence).
"""

import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from sqlalchemy import text
from sqlalchemy.orm import Session

from memoria.benchmarks.metrics import latency_summary, mean

DATA_URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/{}"
VARIANTS = {
    "s": "longmemeval_s_cleaned.json",
    "m": "longmemeval_m_cleaned.json",
    "oracle": "longmemeval_oracle.json",
}
API = "/api/v1/memories"
TRANSCRIPTS = "/api/v1/transcripts"
AGENT_ID = "memoria-bench"
BATCH = 500
MAX_CONTENT = 10_000  # memory content limit; the embedding model only reads the first 512 tokens anyway
MAX_EVENT = 50_000  # transcript event limit
SEARCH_K = 50
TURN_KS = (5, 10, 50)
SESSION_KS = (5, 10)
MEMORIA_SYSTEMS = {
    "memoria-similarity": {"strategy": "similarity"},
    "memoria-hybrid": {"strategy": "hybrid"},
    "memoria-hybrid+diversity": {"strategy": "hybrid", "diversity": 0.3},
    "memoria-similarity+keyword": {"strategy": "similarity", "keyword": True},
    "memoria-hybrid+keyword": {"strategy": "hybrid", "keyword": True},
    "memoria-similarity+temporal": {"strategy": "similarity", "temporal": True},
    "memoria-similarity+keyword+temporal": {"strategy": "similarity", "keyword": True, "temporal": True},
}
SYSTEMS = (*MEMORIA_SYSTEMS, "memoria-transcripts", "bm25")


def data_dir() -> Path:
    return Path(os.environ.get("MEMORIA_DATA_DIR", "~/.cache/memoria")).expanduser() / "longmemeval"


def load_dataset(variant: str = "s", path: Path | None = None) -> list[dict[str, Any]]:
    """The dataset file, downloaded to the data directory on first use."""
    if path is None:
        path = data_dir() / VARIANTS[variant]
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading {VARIANTS[variant]} to {path} ...", file=sys.stderr)
            partial = path.with_suffix(".part")
            with httpx.stream("GET", DATA_URL.format(VARIANTS[variant]), follow_redirects=True, timeout=60) as r:
                r.raise_for_status()
                with partial.open("wb") as f:
                    for chunk in r.iter_bytes(1 << 20):
                        f.write(chunk)
            partial.rename(path)
    return json.loads(Path(path).read_text())


def sample(entries: list[dict[str, Any]], limit: int | None, seed: int = 0) -> list[dict[str, Any]]:
    if limit is None or limit >= len(entries):
        return entries
    chosen = set(random.Random(seed).sample(range(len(entries)), limit))
    return [e for i, e in enumerate(entries) if i in chosen]


def parse_date(value: str) -> datetime:
    """LongMemEval dates look like '2023/05/20 (Sat) 02:21'."""
    day, _, clock = value.split(" ")
    return datetime.strptime(f"{day} {clock}", "%Y/%m/%d %H:%M").replace(tzinfo=UTC)


@dataclass
class CorpusItem:
    id: str
    text: str
    session_id: str
    date: str


def build_corpus(entry: dict[str, Any], granularity: str) -> list[CorpusItem]:
    """User-side retrieval units with the official IDs: answer units contain 'answer',
    turns of an evidence session that don't hold the answer are renamed to 'noans'."""
    items = []
    for sid, session, date in zip(entry["haystack_session_ids"], entry["haystack_sessions"], entry["haystack_dates"]):
        user = [(i, t) for i, t in enumerate(session) if t["role"] == "user"]
        if granularity == "session":
            cid = sid
            if "answer" in sid and not any(t.get("has_answer") for _, t in user):
                cid = sid.replace("answer", "noans")
            items.append(CorpusItem(cid, " ".join(t["content"] for _, t in user), sid, date))
        else:
            for i, turn in user:
                cid = f"{sid}_{i + 1}"
                if "answer" in sid and not turn.get("has_answer"):
                    cid = cid.replace("answer", "noans")
                items.append(CorpusItem(cid, turn["content"], sid, date))
    return items


def has_target(entry: dict[str, Any]) -> bool:
    return any(t.get("has_answer") for s in entry["haystack_sessions"] for t in s if t["role"] == "user")


def retrieval_eligible(entry: dict[str, Any]) -> bool:
    return "_abs" not in entry["question_id"] and has_target(entry)


# Official metrics (src/retrieval/eval_utils.py), on ranked corpus IDs.

def _dcg(relevances: Sequence[float], k: int) -> float:
    rel = list(relevances)[:k]
    if not rel:
        return 0.0
    return rel[0] + sum(r / math.log2(i) for i, r in enumerate(rel[1:], start=2))


def ndcg_any(ranked: Sequence[str], correct: set[str], corpus_ids: Sequence[str], k: int) -> float:
    ideal = _dcg(sorted((1.0 if c in correct else 0.0 for c in corpus_ids), reverse=True), k)
    actual = _dcg([1.0 if c in correct else 0.0 for c in ranked[:k]], k)
    return actual / ideal if ideal else 0.0


def evaluate(ranked: Sequence[str], correct: set[str], corpus_ids: Sequence[str], k: int) -> dict[str, float]:
    top = set(ranked[:k])
    return {
        f"recall_any@{k}": float(any(c in top for c in correct)),
        f"recall_all@{k}": float(all(c in top for c in correct)),
        f"ndcg_any@{k}": ndcg_any(ranked, correct, corpus_ids, k),
    }


def strip_turn(cid: str) -> str:
    return "_".join(cid.split("_")[:-1])


def evaluate_turn_as_session(ranked: Sequence[str], correct: set[str], corpus_ids: Sequence[str], k: int) -> dict[str, float]:
    """Turn ranking scored at session level: k grows until it covers k distinct sessions."""
    ranked_s = [strip_turn(c) for c in ranked]
    corpus_s = [strip_turn(c) for c in corpus_ids]
    correct_s = {strip_turn(c) for c in correct}
    effective = k
    while effective <= len(ranked_s) and len(set(ranked_s[:effective])) < k:
        effective += 1
    scores = evaluate(ranked_s, correct_s, corpus_s, effective)
    return {name.split("@")[0] + f"@{k}": value for name, value in scores.items()}


def score_ranking(ranked: Sequence[str], items: Sequence[CorpusItem], granularity: str) -> dict[str, dict[str, float]]:
    corpus_ids = [i.id for i in items]
    correct = {c for c in corpus_ids if "answer" in c and "noans" not in c}
    if granularity == "session":
        return {"session": {n: v for k in SESSION_KS for n, v in evaluate(ranked, correct, corpus_ids, k).items()}}
    return {
        "turn": {n: v for k in TURN_KS for n, v in evaluate(ranked, correct, corpus_ids, k).items()},
        "session": {n: v for k in SESSION_KS for n, v in evaluate_turn_as_session(ranked, correct, corpus_ids, k).items()},
    }


class BM25Okapi:
    """Okapi BM25 as in rank_bm25 0.2.2 (k1=1.5, b=0.75, epsilon=0.25), the baseline in the paper."""

    def __init__(self, corpus: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        self.k1, self.b = k1, b
        self.doc_freqs = [Counter(doc) for doc in corpus]
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = sum(self.doc_len) / len(corpus) if corpus else 0.0
        df: Counter[str] = Counter()
        for freqs in self.doc_freqs:
            df.update(freqs.keys())
        n = len(corpus)
        self.idf, negative = {}, []
        for word, freq in df.items():
            self.idf[word] = math.log(n - freq + 0.5) - math.log(freq + 0.5)
            if self.idf[word] < 0:
                negative.append(word)
        floor = epsilon * (sum(self.idf.values()) / len(self.idf)) if self.idf else 0.0
        for word in negative:
            self.idf[word] = floor

    def scores(self, query: Sequence[str]) -> list[float]:
        out = []
        for freqs, length in zip(self.doc_freqs, self.doc_len):
            norm = self.k1 * (1 - self.b + self.b * length / self.avgdl) if self.avgdl else self.k1
            out.append(sum(
                self.idf.get(q, 0.0) * freqs[q] * (self.k1 + 1) / (freqs[q] + norm) for q in query if q in freqs
            ))
        return out


def bm25_rank(query: str, items: Sequence[CorpusItem]) -> list[str]:
    bm25 = BM25Okapi([i.text.split(" ") for i in items])
    scores = bm25.scores(query.split(" "))
    order = sorted(range(len(items)), key=lambda i: -scores[i])  # stable: ties keep corpus order
    return [items[i].id for i in order]


class CachedEmbedder:
    """Wraps an embedding provider with an on-disk cache, so repeated runs over the same
    history don't re-embed it. Keys are hashes of the text."""

    batch_size = 16

    def __init__(self, provider: Any, path: Path | None):
        self.provider, self.path = provider, path
        self.model_name = provider.model_name
        self.cache: dict[str, np.ndarray] = {}
        self.dirty = False
        if path and path.exists():
            data = np.load(path)
            self.cache = dict(zip(data["keys"].tolist(), data["vectors"]))

    @staticmethod
    def _key(kind: str, value: str) -> str:
        return hashlib.sha1(f"{kind}\0{value}".encode()).hexdigest()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        keys = [self._key("d", t) for t in texts]
        missing = list(dict.fromkeys(t for t, k in zip(texts, keys) if k not in self.cache))
        # Small batches of similar length: the model pads every text to the longest in its batch.
        missing.sort(key=len)
        for start in range(0, len(missing), self.batch_size):
            chunk = missing[start:start + self.batch_size]
            for t, v in zip(chunk, self.provider.embed_documents(chunk)):
                self.cache[self._key("d", t)] = np.asarray(v, dtype=np.float32)
            self.dirty = True
        return [self.cache[k].tolist() for k in keys]

    def embed_query(self, value: str) -> list[float]:
        key = self._key("q", value)
        if key not in self.cache:
            self.cache[key] = np.asarray(self.provider.embed_query(value), dtype=np.float32)
            self.dirty = True
        return self.cache[key].tolist()

    def save(self) -> None:
        if self.path and self.dirty:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            keys = list(self.cache)
            tmp = self.path.with_name(self.path.name + ".tmp.npz")
            np.savez(tmp, keys=np.array(keys), vectors=np.stack([self.cache[k] for k in keys]))
            tmp.replace(self.path)
            self.dirty = False


def _check(response: httpx.Response) -> Any:
    if response.status_code >= 400:
        raise RuntimeError(f"{response.request.method} {response.request.url.path} -> {response.status_code}: {response.text[:500]}")
    return response.json()


def asked_at(entry: dict[str, Any]) -> datetime:
    """When the question is asked: its date, or the newest session's if that is later
    (some sessions are dated a few hours after the question on the same day)."""
    return max(parse_date(d) for d in (entry["question_date"], *entry["haystack_dates"]))


def import_memories(http: httpx.Client, entry: dict[str, Any], items: Sequence[CorpusItem]) -> None:
    """Store the corpus as memories of repository = question ID, created at their session dates."""
    for start in range(0, len(items), BATCH):
        chunk = items[start:start + BATCH]
        body = {"memories": [{
            "content": item.text[:MAX_CONTENT] or "(empty)",
            "memory_type": "observation",
            "agent_id": AGENT_ID,
            "session_id": item.session_id,
            "repository_id": entry["question_id"],
            "created_at": parse_date(item.date).isoformat(),
            "metadata": {"corpus_id": item.id},
        } for item in chunk]}
        _check(http.post(f"{API}/batch", json=body))


def import_transcripts(http: httpx.Client, entry: dict[str, Any], items: Sequence[CorpusItem]) -> None:
    by_session: dict[str, list[CorpusItem]] = defaultdict(list)
    for item in items:
        by_session[item.session_id].append(item)
    for sid, turns in by_session.items():
        for start in range(0, len(turns), BATCH):
            _check(http.post(f"{TRANSCRIPTS}/events", json={
                "session_id": f"{entry['question_id']}/{sid}",
                "agent_id": AGENT_ID,
                "repository_id": entry["question_id"],
                "events": [{"kind": "message", "name": "user", "content": t.text[:MAX_EVENT] or "(empty)",
                            "metadata": {"corpus_id": t.id}} for t in turns[start:start + BATCH]],
            }))


def memoria_rank(http: httpx.Client, entry: dict[str, Any], options: dict[str, Any]) -> list[str]:
    body = {"query": entry["question"], "repository_id": entry["question_id"], "top_k": SEARCH_K,
            "as_of": asked_at(entry).isoformat(), **options}
    results = _check(http.post(f"{API}/search", json=body))["results"]
    return [r["memory"]["metadata"]["corpus_id"] for r in results]


def transcript_rank(http: httpx.Client, entry: dict[str, Any], items: Sequence[CorpusItem], granularity: str) -> list[str]:
    body = {"query": entry["question"], "repository_id": entry["question_id"], "limit": SEARCH_K}
    hits = _check(http.post(f"{TRANSCRIPTS}/search", json=body))["results"]
    if granularity == "turn":
        return [h["event"]["metadata"]["corpus_id"] for h in hits]
    session_ids = {i.session_id: i.id for i in items}
    return list(dict.fromkeys(session_ids[h["event"]["session_id"].split("/", 1)[1]] for h in hits))


def delete_question(db: Session, namespace: str, question_id: str) -> None:
    params = {"ns": namespace, "repo": question_id}
    db.execute(text("DELETE FROM memories WHERE namespace = :ns AND repository_id = :repo"), params)
    db.execute(text("DELETE FROM transcript_events WHERE namespace = :ns AND repository_id = :repo"), params)
    db.commit()


# QA: a reader answers from retrieved history, a judge grades with the official prompts.

Chat = Callable[[str, int], str]

READER_PROMPT = """Below are excerpts from your earlier chats with the user, retrieved from memory, with the date of each chat.

{history}

Current date: {date}
Answer the question using the chat history. Answer briefly. If the history does not contain the answer, say so.
Question: {question}
Answer:"""

_JUDGE_INTRO = ("I will give you a question, a correct answer, and a response from a model. Please answer yes if "
                "the response contains the correct answer. Otherwise, answer no. If the response is equivalent to "
                "the correct answer or contains all the intermediate steps to get the correct answer, you should "
                "also answer yes. If the response only contains a subset of the information required by the "
                "answer, answer no. ")
_JUDGE_TAIL = "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."


def judge_prompt(question_type: str, question: str, answer: str, response: str, abstention: bool) -> str:
    """The official answer-check prompts (src/evaluation/evaluate_qa.py)."""
    if abstention:
        return ("I will give you an unanswerable question, an explanation, and a response from a model. Please "
                "answer yes if the model correctly identifies the question as unanswerable. The model could say "
                "that the information is incomplete, or some other information is given but the asked "
                f"information is not.\n\nQuestion: {question}\n\nExplanation: {answer}\n\nModel Response: {response}\n\nDoes the model "
                "correctly identify the question as unanswerable? Answer yes or no only.")
    if question_type in ("single-session-user", "single-session-assistant", "multi-session"):
        return (_JUDGE_INTRO.rstrip() + _JUDGE_TAIL).format(question, answer, response)
    if question_type == "temporal-reasoning":
        return (_JUDGE_INTRO + "In addition, do not penalize off-by-one errors for the number of days. If the "
                "question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors "
                "(e.g., predicting 19 days when the answer is 18), the model's response is still correct."
                + _JUDGE_TAIL).format(question, answer, response)
    if question_type == "knowledge-update":
        return ("I will give you a question, a correct answer, and a response from a model. Please answer yes if "
                "the response contains the correct answer. Otherwise, answer no. If the response contains some "
                "previous information along with an updated answer, the response should be considered as correct "
                "as long as the updated answer is the required answer." + _JUDGE_TAIL).format(question, answer, response)
    if question_type == "single-session-preference":
        return ("I will give you a question, a rubric for desired personalized response, and a response from a "
                "model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The "
                "model does not need to reflect all the points in the rubric. The response is correct as long as it "
                f"recalls and utilizes the user's personal information correctly.\n\nQuestion: {question}\n\nRubric: {answer}\n\n"
                f"Model Response: {response}\n\nIs the model response correct? Answer yes or no only.")
    raise ValueError(f"unknown question type {question_type}")


def render_history(ranked: Sequence[str], items: Sequence[CorpusItem], top_k: int) -> str:
    by_id = {i.id: i for i in items}
    chosen = sorted((by_id[c] for c in ranked[:top_k] if c in by_id), key=lambda i: (parse_date(i.date), i.id))
    return "\n\n".join(f"[{i.date}] user: {i.text}" for i in chosen) or "(nothing retrieved)"


def answer_and_judge(entry: dict[str, Any], history: str, reader: Chat, judge: Chat) -> dict[str, Any]:
    hypothesis = reader(READER_PROMPT.format(history=history, date=entry["question_date"], question=entry["question"]), 400).strip()
    verdict = judge(judge_prompt(entry["question_type"], entry["question"], str(entry["answer"]), hypothesis,
                                 "_abs" in entry["question_id"]), 10)
    return {"question_id": entry["question_id"], "hypothesis": hypothesis, "correct": "yes" in verdict.lower()}


def openai_chat(model: str, base_url: str | None = None) -> Chat:
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "unused")

    def chat(prompt: str, max_tokens: int) -> str:
        response = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=max_tokens
        )
        return response.choices[0].message.content or ""

    return chat


def category(entry: dict[str, Any]) -> str:
    return "abstention" if "_abs" in entry["question_id"] else entry["question_type"]


def _aggregate(per_question: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean of every metric, overall and per question type."""
    def means(rows: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"questions": len(rows)}
        for level in ("turn", "session"):
            names = sorted({n for r in rows for n in r["metrics"].get(level, {})})
            if names:
                out[level] = {n: mean([r["metrics"][level][n] for r in rows]) for n in names}
        return out

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_question:
        by_type[row["question_type"]].append(row)
    return {"overall": means(per_question), "by_type": {t: means(r) for t, r in sorted(by_type.items())}}


def run_longmemeval(
    http: httpx.Client,
    db: Session,
    namespace: str,
    entries: list[dict[str, Any]],
    granularities: Sequence[str] = ("turn", "session"),
    systems: Sequence[str] = SYSTEMS,
    reader: Chat | None = None,
    judge: Chat | None = None,
    qa_system: str = "memoria-hybrid",
    qa_granularity: str = "session",
    qa_top_k: int = 10,
    on_progress: Callable[[int, int], None] | None = None,
    after_question: Callable[[], None] | None = None,
) -> dict[str, Any]:
    if reader and qa_system not in systems:
        raise ValueError(f"qa_system {qa_system} must be one of the systems run")
    rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    latency: dict[str, list[float]] = defaultdict(list)
    qa: list[dict[str, Any]] = []
    eligible = [e for e in entries if retrieval_eligible(e)]
    for n, entry in enumerate(entries, 1):
        score_it = retrieval_eligible(entry)
        for granularity in granularities:
            want_qa = reader is not None and granularity == qa_granularity
            if not score_it and not want_qa:
                continue
            items = build_corpus(entry, granularity)
            started = time.perf_counter()
            if any(s in MEMORIA_SYSTEMS for s in systems):
                import_memories(http, entry, items)
            if "memoria-transcripts" in systems:
                import_transcripts(http, entry, items if granularity == "turn" else build_corpus(entry, "turn"))
            latency[f"import_{granularity}"].append(time.perf_counter() - started)
            for system in systems:
                started = time.perf_counter()
                if system == "bm25":
                    ranked = bm25_rank(entry["question"], items)
                elif system == "memoria-transcripts":
                    ranked = transcript_rank(http, entry, items, granularity)
                else:
                    ranked = memoria_rank(http, entry, MEMORIA_SYSTEMS[system])
                latency[f"search_{system}"].append(time.perf_counter() - started)
                if score_it:
                    rows[(system, granularity)].append({
                        "question_id": entry["question_id"], "question_type": entry["question_type"],
                        "metrics": score_ranking(ranked, items, granularity),
                    })
                if want_qa and system == qa_system:
                    qa.append({**answer_and_judge(entry, render_history(ranked, items, qa_top_k), reader, judge),
                               "category": category(entry)})
            delete_question(db, namespace, entry["question_id"])
        if after_question:
            after_question()
        if on_progress:
            on_progress(n, len(entries))

    result: dict[str, Any] = {
        "benchmark": "longmemeval",
        "settings": {"questions": len(entries), "retrieval_questions": len(eligible),
                     "granularities": list(granularities), "systems": list(systems), "search_k": SEARCH_K},
        "retrieval": {g: {s: _aggregate(rows[(s, g)]) for s in systems} for g in granularities},
        "latency": {name: latency_summary(values) for name, values in sorted(latency.items())},
        "per_question": {f"{s}/{g}": r for (s, g), r in rows.items()},
    }
    if reader:
        by_cat: dict[str, list[bool]] = defaultdict(list)
        for row in qa:
            by_cat[row["category"]].append(row["correct"])
        result["qa"] = {
            "system": qa_system, "granularity": qa_granularity, "top_k": qa_top_k,
            "accuracy": mean([r["correct"] for r in qa]),
            "by_type": {c: {"questions": len(v), "accuracy": mean(v)} for c, v in sorted(by_cat.items())},
            "hypotheses": qa,
        }
    return result
