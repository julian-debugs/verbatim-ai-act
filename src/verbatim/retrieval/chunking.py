"""Split the corpus into chunks along the legal structure.

An article chunk is one paragraph (the first level of the path) with all its points. Text that
stands directly under the article is a chunk of its own. An annex chunk is one top-level point,
or one point of a section for annexes organised in sections ("Section A"). A recital is one
chunk. Every chunk knows the reference it was cut from and carries its article title and
chapter as context, which the search variants index together with the text.

The search models read at most 512 tokens and cut off the rest. A chunk of an article or an
annex that is longer than `MAX_WORDS` is therefore split at the next level of the structure,
for example Art. 5(1) at its points, and each part repeats the lead-in. Text without a deeper
level stays whole, and so does a recital, which has no structure to split at (ADR 0009).
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from verbatim.ingestion.models import (
    Annex,
    Article,
    Block,
    Document,
    annex_ref,
    article_ref,
    recital_ref,
)

ACT_NAMES = {"ai-act": "AI Act", "gdpr": "GDPR"}
# Counted over context and text. In the corpus every chunk up to this length stays below 440
# tokens of the embedding model, which leaves room for the question when reranking.
MAX_WORDS = 350


@dataclass(frozen=True, slots=True)
class Chunk:
    act: str
    ref: str
    context: str
    text: str

    @property
    def id(self) -> str:
        return f"{self.act} {self.ref}"

    @property
    def index_text(self) -> str:
        """What the search variants index: the context followed by the text."""
        return f"{self.context}\n{self.text}"


def select_documents(documents: Iterable[Document], as_of: str) -> list[Document]:
    """The texts in force on `as_of`: per act the latest consolidated text and the recitals.

    Recitals exist only in the Official Journal, so each act contributes up to two documents.
    """
    selected: list[Document] = []
    for act in sorted({d.act for d in documents}):
        in_force = [d for d in documents if d.act == act and d.version_date <= as_of]
        for status in ("consolidated", "official-journal"):
            candidates = [d for d in in_force if d.status == status]
            if candidates:
                selected.append(max(candidates, key=lambda d: d.version_date))
    return selected


def render_blocks(blocks: Iterable[Block]) -> str:
    """The blocks as lines, each with its label such as (1)(a)."""
    lines: list[str] = []
    for block in blocks:
        label = "".join(f"({p})" for p in block.path)
        lines.append(f"{label} {block.text}".strip())
    return "\n".join(lines)


def _article_key(block: Block) -> tuple[str, ...]:
    return block.path[:1]


def _annex_key(block: Block) -> tuple[str, ...]:
    return block.path[:2] if block.path and block.path[0].startswith("Section ") else block.path[:1]


def _group(
    blocks: tuple[Block, ...], key: Callable[[Block], tuple[str, ...]]
) -> dict[tuple[str, ...], list[Block]]:
    groups: dict[tuple[str, ...], list[Block]] = {}
    for block in blocks:
        groups.setdefault(key(block), []).append(block)
    return groups


def _split(
    act: str,
    number: str,
    key: tuple[str, ...],
    blocks: list[Block],
    context: str,
    ref: Callable[[str, tuple[str, ...]], str],
    max_words: int,
) -> Iterable[Chunk]:
    """One chunk for `blocks`, or the chunks of its parts if it is too long."""
    text = render_blocks(blocks)
    parts: dict[tuple[str, ...], list[Block]] = {}
    for block in blocks:
        if len(block.path) > len(key):
            parts.setdefault(block.path[: len(key) + 1], []).append(block)
    if len(f"{context}\n{text}".split()) <= max_words or not parts:
        yield Chunk(act, ref(number, key), context, text)
        return
    lead_in = [b for b in blocks if len(b.path) <= len(key)]
    for part_key, part in parts.items():
        yield from _split(act, number, part_key, lead_in + part, context, ref, max_words)


def _article_chunks(act: str, article: Article, max_words: int) -> Iterable[Chunk]:
    context = f"{ACT_NAMES[act]}, Article {article.number} {article.title}"
    if article.chapter:
        context += f" (Chapter {article.chapter} {article.chapter_title})"
    for key, blocks in _group(article.blocks, _article_key).items():
        yield from _split(act, article.number, key, blocks, context, article_ref, max_words)


def _annex_chunks(act: str, annex: Annex, max_words: int) -> Iterable[Chunk]:
    context = f"{ACT_NAMES[act]}, Annex {annex.number} {annex.title}"
    for key, blocks in _group(annex.blocks, _annex_key).items():
        yield from _split(act, annex.number, key, blocks, context, annex_ref, max_words)


def chunk_document(
    doc: Document, *, structure: bool = True, recitals: bool = True, max_words: int = MAX_WORDS
) -> list[Chunk]:
    """The chunks of one document. `structure` selects articles and annexes."""
    chunks: list[Chunk] = []
    if structure:
        for article in doc.articles:
            chunks.extend(_article_chunks(doc.act, article, max_words))
        for annex in doc.annexes:
            chunks.extend(_annex_chunks(doc.act, annex, max_words))
    if recitals:
        for recital in doc.recitals:
            context = f"{ACT_NAMES[doc.act]}, Recital {recital.number}"
            chunks.append(Chunk(doc.act, recital_ref(recital.number), context, recital.text))
    return chunks


def build_chunks(documents: Iterable[Document], as_of: str) -> list[Chunk]:
    """All chunks of the texts in force on `as_of`, articles and annexes from the consolidated
    text and recitals from the Official Journal."""
    chunks: list[Chunk] = []
    for doc in select_documents(list(documents), as_of):
        consolidated = doc.status == "consolidated"
        chunks.extend(chunk_document(doc, structure=consolidated, recitals=not consolidated))
    return chunks
