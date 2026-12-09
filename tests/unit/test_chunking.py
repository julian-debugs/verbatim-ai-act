from pathlib import Path

from verbatim.ingestion.models import Annex, Article, Block, Document, Recital, load_document
from verbatim.retrieval.chunking import (
    MAX_WORDS,
    Chunk,
    build_chunks,
    chunk_document,
    select_documents,
)

# Chunks over the limit that have no deeper level to split at: several paragraphs share one
# path, so the data cannot tell them apart. Measured on the texts in force on 2026-11-27.
UNSPLITTABLE = {
    "ai-act Art. 26(10)",
    "ai-act Art. 43(3)",
    *(f"ai-act Art. 75a(4)({letter})" for letter in "abcde"),
    "ai-act Annex I, Section A",
    "ai-act Annex I, Section B",
    *(f"ai-act Annex VII, point 4({letter})" for letter in "abc"),
}


def _doc(status: str, date: str, *, act: str = "ai-act", **parts: tuple[object, ...]) -> Document:
    return Document(
        act=act,
        celex="x",
        version_date=date,
        status=status,
        language="en",
        url="u",
        articles=parts.get("articles", ()),  # pyright: ignore[reportArgumentType]
        annexes=parts.get("annexes", ()),  # pyright: ignore[reportArgumentType]
        recitals=parts.get("recitals", ()),  # pyright: ignore[reportArgumentType]
    )


ARTICLE = Article(
    number="5",
    title="Prohibited practices",
    chapter="II",
    chapter_title="PROHIBITED",
    section=None,
    section_title=None,
    blocks=(
        Block((), "Intro."),
        Block(("1",), "The following are prohibited:"),
        Block(("1", "a"), "first practice"),
        Block(("1", "b"), "second practice"),
        Block(("2",), "Second paragraph."),
    ),
)
ANNEX = Annex(
    number="VIII",
    title="Information",
    blocks=(
        Block(("Section A",), "Section A — title"),
        Block(("Section A", "1"), "one"),
        Block(("Section A", "2"), "two"),
        Block(("Section B", "1"), "other"),
    ),
)
PLAIN_ANNEX = Annex(
    number="III", title="High risk", blocks=(Block(("1",), "a"), Block(("2",), "b"))
)


def test_article_is_cut_per_paragraph_with_points_attached() -> None:
    chunks = chunk_document(_doc("consolidated", "2026-07-27", articles=(ARTICLE,)))
    assert [c.ref for c in chunks] == ["Art. 5", "Art. 5(1)", "Art. 5(2)"]
    assert chunks[1].text == (
        "(1) The following are prohibited:\n(1)(a) first practice\n(1)(b) second practice"
    )
    assert chunks[0].text == "Intro."


def test_context_names_act_article_and_chapter() -> None:
    chunk = chunk_document(_doc("consolidated", "2026-07-27", articles=(ARTICLE,)))[1]
    assert chunk.context == "AI Act, Article 5 Prohibited practices (Chapter II PROHIBITED)"
    assert chunk.index_text.startswith(chunk.context)
    assert chunk.id == "ai-act Art. 5(1)"


def test_annex_with_sections_is_cut_per_point_of_the_section() -> None:
    chunks = chunk_document(_doc("consolidated", "2026-07-27", annexes=(ANNEX, PLAIN_ANNEX)))
    assert [c.ref for c in chunks] == [
        "Annex VIII, Section A",
        "Annex VIII, Section A, point 1",
        "Annex VIII, Section A, point 2",
        "Annex VIII, Section B, point 1",
        "Annex III, point 1",
        "Annex III, point 2",
    ]


def test_recital_is_one_chunk() -> None:
    doc = _doc("official-journal", "2024-07-12", recitals=(Recital("7", "text"),))
    (chunk,) = chunk_document(doc)
    assert (chunk.ref, chunk.text, chunk.context) == ("Recital 7", "text", "AI Act, Recital 7")


def test_no_text_is_lost() -> None:
    doc = _doc("consolidated", "2026-07-27", articles=(ARTICLE,), annexes=(ANNEX,))
    chunks = chunk_document(doc)
    joined = "\n".join(c.text for c in chunks)
    for block in (*ARTICLE.blocks, *ANNEX.blocks):
        assert block.text in joined
    assert sum(c.text.count("\n") + 1 for c in chunks) == len(ARTICLE.blocks) + len(ANNEX.blocks)


def test_select_documents_takes_latest_text_in_force() -> None:
    old = _doc("consolidated", "2025-01-01")
    new = _doc("consolidated", "2026-07-27")
    future = _doc("consolidated", "2027-01-01")
    journal = _doc("official-journal", "2024-07-12")
    gdpr = _doc("consolidated", "2016-05-04", act="gdpr")
    selected = select_documents([old, new, future, journal, gdpr], "2026-11-27")
    assert selected == [new, journal, gdpr]


def test_build_chunks_takes_articles_from_consolidated_and_recitals_from_journal() -> None:
    consolidated = _doc(
        "consolidated", "2026-07-27", articles=(ARTICLE,), recitals=(Recital("1", "no"),)
    )
    journal = _doc(
        "official-journal", "2024-07-12", articles=(ARTICLE,), recitals=(Recital("1", "yes"),)
    )
    chunks = build_chunks([consolidated, journal], "2026-11-27")
    assert [c.ref for c in chunks] == ["Art. 5", "Art. 5(1)", "Art. 5(2)", "Recital 1"]
    assert chunks[-1].text == "yes"


# --- Splitting long chunks -----------------------------------------------------------------

WORDS = "one two three four five six"  # six words


def _long_article(*blocks: Block) -> Article:
    return Article("7", "Long", None, None, None, None, blocks)


def _cut(article: Article, max_words: int) -> list[Chunk]:
    doc = _doc("consolidated", "2026-07-27", articles=(article,))
    return chunk_document(doc, max_words=max_words)


def test_a_long_paragraph_is_split_at_its_points_and_keeps_the_lead_in() -> None:
    article = _long_article(
        Block(("1",), "Lead-in:"),
        Block(("1", "a"), WORDS),
        Block(("1", "b"), WORDS),
    )
    chunks = _cut(article, max_words=15)
    assert [c.ref for c in chunks] == ["Art. 7(1)(a)", "Art. 7(1)(b)"]
    assert chunks[1].text == f"(1) Lead-in:\n(1)(b) {WORDS}"
    assert all(c.context == chunks[0].context for c in chunks)


def test_a_paragraph_within_the_limit_stays_whole() -> None:
    article = _long_article(Block(("1",), "Lead-in:"), Block(("1", "a"), WORDS))
    assert [c.ref for c in _cut(article, max_words=100)] == ["Art. 7(1)"]


def test_the_limit_counts_the_context_too() -> None:
    article = _long_article(Block(("1",), "Lead-in:"), Block(("1", "a"), WORDS))
    # "AI Act, Article 7 Long" adds 5 words to the 8 words of the text.
    assert [c.ref for c in _cut(article, max_words=12)] == ["Art. 7(1)(a)"]


def test_splitting_goes_down_until_the_parts_fit() -> None:
    article = _long_article(
        Block(("1",), "Lead-in:"),
        Block(("1", "a"), "Point:"),
        Block(("1", "a", "i"), WORDS),
        Block(("1", "a", "ii"), WORDS),
        Block(("1", "b"), "short"),
    )
    chunks = _cut(article, max_words=19)
    assert [c.ref for c in chunks] == ["Art. 7(1)(a)(i)", "Art. 7(1)(a)(ii)", "Art. 7(1)(b)"]
    assert chunks[0].text == f"(1) Lead-in:\n(1)(a) Point:\n(1)(a)(i) {WORDS}"


def test_text_without_a_deeper_level_is_not_split() -> None:
    article = _long_article(Block(("1",), WORDS * 5))
    assert [c.ref for c in _cut(article, max_words=10)] == ["Art. 7(1)"]


def test_an_annex_point_is_split_inside_its_section() -> None:
    annex = Annex(
        "IX",
        "Long",
        (
            Block(("Section A", "1"), "Lead-in:"),
            Block(("Section A", "1", "a"), WORDS),
            Block(("Section A", "1", "b"), WORDS),
        ),
    )
    doc = _doc("consolidated", "2026-07-27", annexes=(annex,))
    chunks = chunk_document(doc, max_words=15)
    assert [c.ref for c in chunks] == [
        "Annex IX, Section A, point 1(a)",
        "Annex IX, Section A, point 1(b)",
    ]


def test_a_recital_is_never_split() -> None:
    doc = _doc("official-journal", "2024-07-12", recitals=(Recital("7", WORDS * 20),))
    assert [c.ref for c in chunk_document(doc, max_words=10)] == ["Recital 7"]


def test_the_real_corpus_has_unique_chunk_ids_and_no_splittable_chunk_over_the_limit() -> None:
    documents = [load_document(p) for p in sorted(Path("data/processed").glob("*.json"))]
    chunks = build_chunks(documents, "2026-11-27")
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))
    too_long = [c for c in chunks if len(c.index_text.split()) > MAX_WORDS]
    # What remains is text with no deeper level, and the recitals (ADR 0009).
    assert {c.id for c in too_long if "Recital" not in c.ref} <= UNSPLITTABLE
