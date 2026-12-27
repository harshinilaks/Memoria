import math

import pytest

from memoria.benchmarks import longmemeval as lme


def turn(role: str, content: str, answer: bool = False) -> dict:
    return {"role": role, "content": content, **({"has_answer": True} if answer else {})}


ENTRY = {
    "question_id": "q1",
    "question_type": "knowledge-update",
    "question": "where do I keep my bike",
    "answer": "the garage",
    "question_date": "2023/05/30 (Tue) 10:00",
    "haystack_session_ids": ["s_a", "answer_1", "answer_2"],
    "haystack_dates": ["2023/05/01 (Mon) 09:00", "2023/05/10 (Wed) 09:00", "2023/05/20 (Sat) 09:00"],
    "haystack_sessions": [
        [turn("user", "I like pasta"), turn("assistant", "Nice")],
        [turn("user", "I keep my bike in the shed", True), turn("assistant", "ok"), turn("user", "thanks")],
        [turn("user", "hello"), turn("assistant", "hi"), turn("user", "I moved my bike to the garage", True)],
    ],
}


def test_corpus_ids_follow_the_official_rules() -> None:
    turns = lme.build_corpus(ENTRY, "turn")
    assert [t.id for t in turns] == ["s_a_1", "answer_1_1", "noans_1_3", "noans_2_1", "answer_2_3"]
    assert turns[1].text == "I keep my bike in the shed" and turns[1].session_id == "answer_1"
    sessions = lme.build_corpus(ENTRY, "session")
    assert [s.id for s in sessions] == ["s_a", "answer_1", "answer_2"]
    assert sessions[2].text == "hello I moved my bike to the garage"
    assert sessions[2].date == "2023/05/20 (Sat) 09:00"


def test_eligibility_excludes_abstention_and_unlabelled() -> None:
    assert lme.retrieval_eligible(ENTRY)
    assert not lme.retrieval_eligible({**ENTRY, "question_id": "q1_abs"})
    unlabelled = {**ENTRY, "haystack_sessions": [[turn("user", "x")]] * 3}
    assert not lme.retrieval_eligible(unlabelled)
    assert lme.category({**ENTRY, "question_id": "q1_abs"}) == "abstention"


def test_parse_date() -> None:
    assert lme.parse_date("2023/05/20 (Sat) 02:21").isoformat() == "2023-05-20T02:21:00+00:00"


def test_official_metrics() -> None:
    corpus = ["a", "b", "c", "d"]
    scores = lme.evaluate(["c", "a", "d", "b"], {"a", "b"}, corpus, k=2)
    assert scores["recall_any@2"] == 1.0 and scores["recall_all@2"] == 0.0
    # DCG of [0, 1] over the ideal [1, 1]: (1/log2(2)) / (1 + 1/log2(2))
    assert scores["ndcg_any@2"] == pytest.approx(0.5)
    perfect = lme.evaluate(["a", "b"], {"a", "b"}, corpus, k=2)
    assert perfect == {"recall_any@2": 1.0, "recall_all@2": 1.0, "ndcg_any@2": 1.0}
    assert lme.ndcg_any(["c", "d", "a"], {"a"}, corpus, 3) == pytest.approx(1 / math.log2(3))


def test_turn_rankings_are_scored_per_session() -> None:
    corpus = ["x_1", "x_2", "answer_1_1", "y_1", "answer_2_1"]
    correct = {"answer_1_1", "answer_2_1"}
    # Two turns of session x fill the first two slots; k grows until 2 sessions are covered.
    scores = lme.evaluate_turn_as_session(["x_1", "x_2", "answer_1_1", "y_1", "answer_2_1"], correct, corpus, 2)
    assert scores["recall_any@2"] == 1.0 and scores["recall_all@2"] == 0.0


def test_score_ranking_levels() -> None:
    turns = lme.build_corpus(ENTRY, "turn")
    scored = lme.score_ranking(["answer_2_3", "answer_1_1", "s_a_1"], turns, "turn")
    assert scored["turn"]["recall_all@5"] == 1.0 and scored["turn"]["ndcg_any@5"] == 1.0
    assert scored["session"]["recall_all@5"] == 1.0
    sessions = lme.build_corpus(ENTRY, "session")
    partial = lme.score_ranking(["s_a", "answer_1"], sessions, "session")["session"]
    assert partial["recall_any@5"] == 1.0 and partial["recall_all@5"] == 0.0
    assert lme.score_ranking(["s_a"], sessions, "session")["session"]["recall_any@5"] == 0.0


def test_bm25_matches_rank_bm25() -> None:
    corpus = [["the", "bike", "shed"], ["pasta", "is", "great"], ["bike", "bike", "garage"], ["hello"]]
    bm25 = lme.BM25Okapi(corpus)
    # Reference values from rank_bm25 0.2.2 BM25Okapi on the same corpus.
    n, avgdl = 4, 9 / 4
    idf_bike = math.log(n - 2 + 0.5) - math.log(2 + 0.5)
    expected = [idf_bike * 1 * 2.5 / (1 + 1.5 * (1 - 0.75 + 0.75 * 3 / avgdl)), 0.0,
                idf_bike * 2 * 2.5 / (2 + 1.5 * (1 - 0.75 + 0.75 * 3 / avgdl)), 0.0]
    assert bm25.scores(["bike"]) == pytest.approx(expected)
    items = [lme.CorpusItem(str(i), " ".join(doc), "s", "") for i, doc in enumerate(corpus)]
    assert lme.bm25_rank("bike garage", items)[0] == "2"


def test_bm25_floors_negative_idf() -> None:
    bm25 = lme.BM25Okapi([["a", "b"], ["a"], ["a", "c"]])
    # "a" is in every document, so its idf is negative and replaced by epsilon * the mean idf.
    raw_a, raw_b = math.log(0.5) - math.log(3.5), math.log(2.5) - math.log(1.5)
    assert bm25.idf["a"] == pytest.approx(0.25 * (raw_a + 2 * raw_b) / 3)


def test_judge_prompts_follow_question_type() -> None:
    assert "off-by-one" in lme.judge_prompt("temporal-reasoning", "q", "a", "r", False)
    assert "updated answer" in lme.judge_prompt("knowledge-update", "q", "a", "r", False)
    assert "Rubric: a" in lme.judge_prompt("single-session-preference", "q", "a", "r", False)
    assert "unanswerable" in lme.judge_prompt("multi-session", "q", "a", "r", True)
    with pytest.raises(ValueError):
        lme.judge_prompt("other", "q", "a", "r", False)


def test_history_is_chronological() -> None:
    items = lme.build_corpus(ENTRY, "session")
    history = lme.render_history(["answer_2", "answer_1", "missing"], items, top_k=2)
    assert history.index("shed") < history.index("garage")
    assert history.startswith("[2023/05/10 (Wed) 09:00] user:")
    assert lme.render_history([], items, 2) == "(nothing retrieved)"


def test_sample_is_deterministic() -> None:
    entries = [{"question_id": str(i)} for i in range(10)]
    assert lme.sample(entries, 3, seed=1) == lme.sample(entries, 3, seed=1)
    assert len(lme.sample(entries, 3)) == 3 and lme.sample(entries, None) == entries


class CountingEmbedder:
    model_name = "count"

    def __init__(self) -> None:
        self.calls = 0

    def embed_documents(self, texts):
        self.calls += len(texts)
        return [[float(len(t)), 1.0] for t in texts]

    def embed_query(self, text):
        self.calls += 1
        return [0.0, float(len(text))]


def test_cached_embedder_persists(tmp_path) -> None:
    path = tmp_path / "cache.npz"
    inner = CountingEmbedder()
    cached = lme.CachedEmbedder(inner, path)
    assert cached.embed_documents(["ab", "c", "ab"]) == [[2.0, 1.0], [1.0, 1.0], [2.0, 1.0]]
    assert cached.embed_query("ab") == [0.0, 2.0]
    assert inner.calls == 3
    cached.save()
    again = lme.CachedEmbedder(CountingEmbedder(), path)
    assert again.embed_documents(["c"]) == [[1.0, 1.0]] and again.provider.calls == 0
