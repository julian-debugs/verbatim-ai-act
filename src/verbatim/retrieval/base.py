"""The interface every search variant implements."""

from dataclasses import dataclass
from typing import Protocol

from verbatim.retrieval.chunking import Chunk


@dataclass(frozen=True, slots=True)
class Result:
    chunk: Chunk
    score: float


class Retriever(Protocol):
    def search(self, query: str, k: int, act: str | None = None) -> list[Result]:
        """The `k` best chunks, best first, optionally only those of one act."""
        ...
