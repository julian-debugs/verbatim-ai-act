"""Deterministic retrieval metrics against the gold references.

A chunk covers a gold reference if both name the same provision, if the chunk lies inside the
gold reference ("Art. 5(1)(a)" inside "Art. 5(1)"), or if the gold reference lies inside the
chunk ("Art. 5(1)(a)" inside the chunk "Art. 5(1)"). The last case does not apply to chunks
that hold only the text directly under an article or annex, or only the heading of an annex
section, because their text does not include the provisions below them.

Relevance is binary. A chunk earns a gain only for the first time it covers a gold reference,
so a second chunk of the same provision adds nothing and nDCG stays within 0 to 1. The ideal
ranking has one chunk per gold reference.
"""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

from verbatim.evaluation.testset import GoldRef
from verbatim.retrieval.chunking import Chunk

# Chunks that do not include the provisions below their reference.
_SHALLOW = re.compile(r"^(Art\. [^\s(,]+|Annex [^\s(,]+(, Section \S+)?)$")


def _inside(inner: str, outer: str) -> bool:
    """True if `inner` equals `outer` or is a part of it, at a boundary of the reference."""
    return inner == outer or (inner.startswith(outer) and inner[len(outer)] in "(," and bool(outer))


def covers(chunk: Chunk, gold: GoldRef) -> bool:
    if chunk.act != gold.act:
        return False
    if _inside(chunk.ref, gold.ref):
        return True
    return not _SHALLOW.match(chunk.ref) and _inside(gold.ref, chunk.ref)


def _first_covered(chunks: Sequence[Chunk], gold: Sequence[GoldRef]) -> list[int | None]:
    """For each gold reference the 1-based rank of the first chunk covering it."""
    return [next((r for r, c in enumerate(chunks, 1) if covers(c, g)), None) for g in gold]


@dataclass(frozen=True, slots=True)
class QuestionScores:
    recall: float
    reciprocal_rank: float
    ndcg: float


def score_question(ranked: Sequence[Chunk], gold: Sequence[GoldRef], k: int) -> QuestionScores:
    """Scores of one ranking for one answerable question, cut at rank `k`."""
    top = ranked[:k]
    first = [r for r in _first_covered(top, gold) if r is not None]
    recall = len(first) / len(gold)
    reciprocal_rank = 1 / min(first) if first else 0.0
    # Each gold reference is credited once, to the first chunk that covers it.
    gains = [0.0] * len(top)
    seen: set[int] = set()
    for rank, chunk in enumerate(top):
        new = [i for i, g in enumerate(gold) if i not in seen and covers(chunk, g)]
        if new:
            gains[rank] = 1.0
            seen.update(new)
    dcg = sum(g / math.log2(rank + 2) for rank, g in enumerate(gains))
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(gold))))
    return QuestionScores(recall, reciprocal_rank, dcg / ideal)
