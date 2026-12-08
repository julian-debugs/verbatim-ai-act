"""BM25, the lexical reference variant. No stemming and no stop word list, on purpose: the
baseline should be easy to explain."""

import math
import re
from collections import Counter

from verbatim.retrieval.base import Result
from verbatim.retrieval.chunking import Chunk

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.casefold())


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self._chunks = chunks
        self._k1 = k1
        self._b = b
        self._counts = [Counter(tokenize(c.index_text)) for c in chunks]
        self._lengths = [sum(c.values()) for c in self._counts]
        self._average = sum(self._lengths) / len(chunks) if chunks else 0.0
        document_frequency: Counter[str] = Counter()
        for counts in self._counts:
            document_frequency.update(counts.keys())
        n = len(chunks)
        self._idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5))
            for term, df in document_frequency.items()
        }

    def _score(self, terms: list[str], i: int) -> float:
        counts, length = self._counts[i], self._lengths[i]
        score = 0.0
        for term in terms:
            tf = counts.get(term, 0)
            if tf:
                norm = tf + self._k1 * (1 - self._b + self._b * length / self._average)
                score += self._idf[term] * tf * (self._k1 + 1) / norm
        return score

    def search(self, query: str, k: int, act: str | None = None) -> list[Result]:
        terms = sorted(set(tokenize(query)))
        scored = [
            Result(chunk, self._score(terms, i))
            for i, chunk in enumerate(self._chunks)
            if act is None or chunk.act == act
        ]
        # Ties keep corpus order, so a run is reproducible.
        scored.sort(key=lambda r: -r.score)
        return [r for r in scored[:k] if r.score > 0]
