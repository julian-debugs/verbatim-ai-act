from verbatim.ingestion.models import Annex, Article, Block, Document, Recital
from verbatim.retrieval.chunking import build_chunks, chunk_document, select_documents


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
