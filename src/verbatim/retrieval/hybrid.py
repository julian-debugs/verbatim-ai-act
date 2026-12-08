"""Hybrid search by reciprocal rank fusion, and reranking with a cross-encoder."""

from collections.abc import Sequence

from verbatim.retrieval.base import Result, Retriever
from verbatim.retrieval.embedding import Scorer

RRF_K = 60  # the constant of the original reciprocal rank fusion paper
DEPTH = 50  # how many results of each part enter the fusion


class Hybrid:
    """Fuse the rankings of several retrievers: score = sum over rankings of 1 / (60 + rank)."""

    def __init__(self, parts: Sequence[Retriever], depth: int = DEPTH) -> None:
        self._parts = parts
        self._depth = depth

    def search(self, query: str, k: int, act: str | None = None) -> list[Result]:
        scores: dict[str, float] = {}
        first: dict[str, Result] = {}
        for part in self._parts:
            for rank, result in enumerate(part.search(query, self._depth, act), 1):
                scores[result.chunk.id] = scores.get(result.chunk.id, 0.0) + 1 / (RRF_K + rank)
                first.setdefault(result.chunk.id, result)
        # Ties keep the order in which a chunk was first seen, so a run is reproducible.
        ranked = sorted(scores, key=lambda i: -scores[i])
        return [Result(first[i].chunk, scores[i]) for i in ranked[:k]]


class Reranked:
    """Rescore the best `candidates` results of another retriever with a cross-encoder."""

    def __init__(self, base: Retriever, scorer: Scorer, candidates: int = 30) -> None:
        self._base = base
        self._scorer = scorer
        self._candidates = candidates

    def search(self, query: str, k: int, act: str | None = None) -> list[Result]:
        found = self._base.search(query, max(self._candidates, k), act)
        if not found:
            return []
        scores = self._scorer.score(query, [r.chunk.index_text for r in found])
        rescored = [Result(r.chunk, s) for r, s in zip(found, scores, strict=True)]
        rescored.sort(key=lambda r: -r.score)
        return rescored[:k]
