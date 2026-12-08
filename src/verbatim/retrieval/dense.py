"""Dense search: cosine similarity between the query and every chunk (ADR 0005)."""

import numpy as np

from verbatim.retrieval.base import Result
from verbatim.retrieval.chunking import Chunk
from verbatim.retrieval.embedding import Embedder


class Dense:
    def __init__(self, chunks: list[Chunk], embedder: Embedder) -> None:
        self._chunks = chunks
        self._embedder = embedder
        self._vectors = embedder.embed_passages([c.index_text for c in chunks]) if chunks else None

    def search(self, query: str, k: int, act: str | None = None) -> list[Result]:
        if self._vectors is None:
            return []
        scores = self._vectors @ self._embedder.embed_query(query)
        # A stable sort keeps corpus order among equal scores.
        order: list[int] = np.argsort(-scores, kind="stable").tolist()
        results = [Result(self._chunks[i], float(scores[i])) for i in order]
        return [r for r in results if act is None or r.chunk.act == act][:k]
