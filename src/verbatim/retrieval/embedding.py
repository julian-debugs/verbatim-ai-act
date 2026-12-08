"""Local models behind the dense and reranking variants (ADR 0006 and 0007).

The protocols keep the search code independent of fastembed, so tests run with small fakes.
fastembed is imported when a model is created, because importing it takes a moment.
"""

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
CACHE_DIR = Path(".cache/embeddings")

Vectors = NDArray[np.float32]


class Embedder(Protocol):
    name: str

    def embed_passages(self, texts: Sequence[str]) -> Vectors:
        """One unit-length row per text."""
        ...

    def embed_query(self, text: str) -> Vectors:
        """One unit-length vector."""
        ...


class Scorer(Protocol):
    name: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """A relevance score per text, higher is better."""
        ...


def _normalise(vectors: Vectors) -> Vectors:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return (vectors / np.where(norms == 0, 1, norms)).astype(np.float32)


class FastEmbedder:
    """bge-small-en-v1.5 through fastembed, with passage vectors cached on disk by text."""

    def __init__(self, model: str = EMBEDDING_MODEL, cache_dir: Path | None = CACHE_DIR) -> None:
        from fastembed import TextEmbedding

        self.name = model
        self._model = TextEmbedding(model)
        self._cache_dir = cache_dir

    def _cache_path(self) -> Path | None:
        if self._cache_dir is None:
            return None
        return self._cache_dir / (self.name.replace("/", "--") + ".npz")

    def embed_passages(self, texts: Sequence[str]) -> Vectors:
        keys = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
        path = self._cache_path()
        cached: dict[str, Vectors] = {}
        if path is not None and path.exists():
            with np.load(path) as stored:
                cached = {k: stored[k] for k in stored.files}
        missing = [i for i, k in enumerate(keys) if k not in cached]
        if missing:
            fresh = list(self._model.embed([texts[i] for i in missing]))
            for i, vector in zip(missing, fresh, strict=True):
                cached[keys[i]] = _normalise(np.asarray(vector, dtype=np.float32))
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, **cached)  # pyright: ignore[reportArgumentType]
        return np.stack([cached[k] for k in keys])

    def embed_query(self, text: str) -> Vectors:
        vector = next(iter(self._model.query_embed([text])))
        return _normalise(np.asarray(vector, dtype=np.float32))


class FastEmbedScorer:
    """A cross-encoder through fastembed."""

    def __init__(self, model: str = RERANKER_MODEL) -> None:
        from fastembed.rerank.cross_encoder import (  # pyright: ignore[reportMissingTypeStubs]
            TextCrossEncoder,
        )

        self.name = model
        self._model = TextCrossEncoder(model)

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, list(texts))]
