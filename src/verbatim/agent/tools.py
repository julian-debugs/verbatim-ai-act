"""The four tools of the agent. Each returns text for the model and the passages it found.

The passages are the only sources the final answer may quote. A tool that fails explains why in
plain words, so the model can correct itself.
"""

from collections.abc import Callable
from dataclasses import dataclass

from verbatim.agent.dates import DateError, application_dates, format_date
from verbatim.agent.risk import classify
from verbatim.answering.pipeline import SOURCES, Model
from verbatim.evaluation.testset import ACTS, Corpus, GoldRef
from verbatim.retrieval.base import Retriever
from verbatim.retrieval.chunking import ACT_NAMES, Chunk, render_blocks

MAX_WORDS = 1500  # of one article, so that a result stays a reasonable part of the prompt
TOOLS = ("search_law", "get_article", "check_date", "classify_risk")


@dataclass(frozen=True, slots=True)
class ToolResult:
    ok: bool
    text: str
    sources: tuple[Chunk, ...] = ()


def _failure(text: str) -> ToolResult:
    return ToolResult(False, text)


def _cut(text: str, max_words: int) -> tuple[str, bool]:
    """The longest run of whole lines within `max_words` words."""
    kept: list[str] = []
    words = 0
    for line in text.split("\n"):
        words += len(line.split())
        if words > max_words and kept:
            return "\n".join(kept), True
        kept.append(line)
    return text, False


class Toolbox:
    def __init__(
        self,
        corpus: Corpus,
        retriever: Callable[[str], Retriever],
        model: Model,
        *,
        max_words: int = MAX_WORDS,
    ) -> None:
        self._corpus = corpus
        self._retriever = retriever
        self._model = model
        self._max_words = max_words

    def search_law(self, query: str, act: str, as_of: str) -> ToolResult:
        if not query.strip():
            return _failure("search_law needs a query")
        if act != "any" and act not in ACTS:
            return _failure(f"act must be one of {', '.join(ACTS)} or any")
        found = self._retriever(as_of).search(query, SOURCES, None if act == "any" else act)
        chunks = tuple(r.chunk for r in found)
        if not chunks:
            return _failure("the search found nothing")
        listing = "\n".join(f"- {c.act} {c.ref}" for c in chunks)
        return ToolResult(True, f"{len(chunks)} passages found:\n{listing}", chunks)

    def get_article(self, act: str, ref: str, as_of: str) -> ToolResult:
        if act not in ACTS:
            return _failure(f"act must be one of {', '.join(ACTS)}")
        if not ref.strip():
            return _failure("get_article needs a reference such as Art. 5 or Art. 5(1)")
        gold = self._corpus.spelling(GoldRef(act, ref), as_of)
        if problem := self._corpus.problem(gold, as_of):
            return _failure(problem)
        hit = self._corpus.lookup(gold, as_of)
        text, cut = _cut(render_blocks(hit.blocks), self._max_words)
        chunk = Chunk(act, gold.ref, f"{ACT_NAMES[act]}, {gold.ref}", text)
        note = f" The text was cut at {self._max_words} words, ask for a point." if cut else ""
        return ToolResult(True, f"Text of {act} {gold.ref}.{note}", (chunk,))

    def check_date(self, act: str, ref: str, as_of: str) -> ToolResult:
        try:
            entries = application_dates(self._corpus, act, ref, as_of)
        except DateError as error:
            return _failure(f"{error}. check_date takes an article reference such as Art. 5(1)")
        lines: list[str] = []
        chunks: dict[str, Chunk] = {}
        for e in entries:
            applies = e.date.isoformat() <= as_of
            when = "applies since" if applies else "not yet applicable, applies from"
            scope = "part of it: " if e.partial else ""
            lines.append(
                f"- {scope}{e.condition}: {when} {format_date(e.date)} ({e.clause}), as of {as_of}"
            )
            if e.clause not in chunks:
                hit = self._corpus.lookup(GoldRef(act, e.clause), as_of)
                context = f"{ACT_NAMES[act]}, {e.clause}"
                chunks[e.clause] = Chunk(act, e.clause, context, render_blocks(hit.blocks))
        header = f"Application of {act} {ref}:"
        if any(e.partial for e in entries):
            header += " the dates depend on the point, ask for it for an exact date."
        return ToolResult(True, "\n".join([header, *lines]), tuple(chunks.values()))

    def classify_risk(self, description: str, as_of: str) -> ToolResult:
        if not description.strip():
            return _failure("classify_risk needs a description of the use")
        result = classify(description, as_of, self._corpus, self._model)
        if result.risk_class == "unclear":
            return ToolResult(True, "Risk class: unclear. No passage could be verified as basis.")
        chunks = tuple(
            Chunk(
                c.citation.act,
                c.citation.ref,
                f"{ACT_NAMES[c.citation.act]}, {c.citation.ref}",
                c.citation.quote,
            )
            for _, c in result.basis
        )
        reasons = "\n".join(
            f'- {reason} ({c.citation.act} {c.citation.ref}: "{c.citation.quote}")'
            for reason, c in result.basis
        )
        text = f"Risk class: {result.risk_class}. Basis, quotes verified:\n{reasons}"
        return ToolResult(True, text, chunks)
