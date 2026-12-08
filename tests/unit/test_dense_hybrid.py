from collections.abc import Sequence

import numpy as np

from verbatim.retrieval.base import Result
from verbatim.retrieval.bm25 import BM25
from verbatim.retrieval.chunking import Chunk
from verbatim.retrieval.dense import Dense
from verbatim.retrieval.embedding import Vectors
from verbatim.retrieval.hybrid import Hybrid, Reranked

WORDS = ["apple", "banana", "cherry", "date"]


class FakeEmbedder:
    """One dimension per word, so similarity is the share of words two texts have in common."""

    name = "fake"

    def _vector(self, text: str) -> Vectors:
        v = np.array([float(w in text.casefold().split()) for w in WORDS], dtype=np.float32)
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def embed_passages(self, texts: Sequence[str]) -> Vectors:
        return np.stack([self._vector(t) for t in texts])

    def embed_query(self, text: str) -> Vectors:
        return self._vector(text)


class LengthScorer:
    """Prefers the chunk with the longest text, whatever the query says."""

    name = "length"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(len(t)) for t in texts]


def chunk(act: str, ref: str, text: str) -> Chunk:
    return Chunk(act, ref, "ctx", text)


CHUNKS = [
    chunk("ai-act", "A", "apple banana"),
    chunk("ai-act", "B", "cherry"),
    chunk("gdpr", "C", "apple"),
    chunk("gdpr", "D", "date"),
]


def refs(results: list[Result]) -> list[str]:
    return [r.chunk.ref for r in results]


def test_dense_orders_by_cosine_similarity() -> None:
    results = Dense(CHUNKS, FakeEmbedder()).search("apple", k=3)
    assert refs(results)[0] == "C"  # exactly the query
    assert refs(results)[1] == "A"


def test_dense_act_filter_and_k() -> None:
    dense = Dense(CHUNKS, FakeEmbedder())
    assert refs(dense.search("apple", k=5, act="ai-act")) == ["A", "B"]
    assert len(dense.search("apple", k=1)) == 1


def test_dense_without_chunks() -> None:
    assert Dense([], FakeEmbedder()).search("apple", k=3) == []


def test_hybrid_rewards_chunks_found_by_both_parts() -> None:
    # BM25 finds only "apple" chunks (A and C), dense ranks C above A. Fusion keeps both on top.
    hybrid = Hybrid([BM25(CHUNKS), Dense(CHUNKS, FakeEmbedder())])
    assert set(refs(hybrid.search("apple", k=2))) == {"A", "C"}


def test_hybrid_contains_a_chunk_only_one_part_finds() -> None:
    class Fixed:
        def search(self, query: str, k: int, act: str | None = None) -> list[Result]:
            return [Result(CHUNKS[3], 1.0)]

    results = Hybrid([BM25(CHUNKS), Fixed()]).search("apple", k=5)
    assert "D" in refs(results)


def test_hybrid_scores_follow_reciprocal_rank_fusion() -> None:
    class Fixed:
        def search(self, query: str, k: int, act: str | None = None) -> list[Result]:
            return [Result(CHUNKS[0], 1.0), Result(CHUNKS[1], 0.5)]

    (top, second) = Hybrid([Fixed(), Fixed()]).search("x", k=2)
    assert top.score == 2 / 61
    assert second.score == 2 / 62


def test_reranker_reorders_the_candidates() -> None:
    class Fixed:
        def search(self, query: str, k: int, act: str | None = None) -> list[Result]:
            return [Result(c, 1.0) for c in (CHUNKS[1], CHUNKS[2], CHUNKS[0])][:k]

    assert refs(Reranked(Fixed(), LengthScorer()).search("q", k=3)) == ["A", "B", "C"]


def test_reranker_only_sees_the_candidates() -> None:
    class Fixed:
        def search(self, query: str, k: int, act: str | None = None) -> list[Result]:
            return [Result(c, 1.0) for c in (CHUNKS[1], CHUNKS[2], CHUNKS[0])][:k]

    # A is the longest chunk but ranks third, so with two candidates it never gets scored.
    assert refs(Reranked(Fixed(), LengthScorer(), candidates=2).search("q", k=1)) == ["B"]


def test_reranker_without_results() -> None:
    assert Reranked(BM25([]), LengthScorer()).search("q", k=3) == []
