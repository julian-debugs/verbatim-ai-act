import datetime
from pathlib import Path

import pytest

from verbatim.agent.dates import RULES, DateError, Rule, application_dates, format_date
from verbatim.evaluation.testset import Corpus, GoldRef

NOW = "2026-11-27"  # the Digital Omnibus is in force
BEFORE = "2026-01-01"  # the original text applies


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    return Corpus.load(Path(__file__).parents[2] / "data" / "processed")


def _dates(
    corpus: Corpus, ref: str, as_of: str = NOW, act: str = "ai-act"
) -> set[tuple[str, str, bool]]:
    return {
        (e.clause, e.date.isoformat(), e.partial)
        for e in application_dates(corpus, act, ref, as_of)
    }


@pytest.mark.parametrize(
    ("ref", "expected"),
    [
        ("Art. 5(1)(a)", {("Art. 113(a)", "2025-02-02", False)}),
        ("Art. 5(1)(ba)", {("Art. 113(a)", "2026-12-02", False)}),
        ("Art. 5(1b)", {("Art. 113(a)", "2026-12-02", False)}),
        ("Art. 5(2)", {("Art. 113(a)", "2025-02-02", False)}),
        ("Art. 5", {("Art. 113(a)", "2025-02-02", True), ("Art. 113(a)", "2026-12-02", True)}),
        ("Art. 5(1)", {("Art. 113(a)", "2025-02-02", True), ("Art. 113(a)", "2026-12-02", True)}),
        ("Art. 3(1)", {("Art. 113(a)", "2025-02-02", False)}),
        ("Art. 53(1)", {("Art. 113(b)", "2025-08-02", False)}),
        ("Art. 78(1)", {("Art. 113(b)", "2025-08-02", False)}),
        ("Art. 70(1)", {("Art. 113(b)", "2025-08-02", False)}),
        ("Art. 102", {("Art. 113(d)", "2026-07-27", False)}),
        ("Art. 9(1)", {("Art. 113(c)", "2027-12-02", False), ("Art. 113(c)", "2028-08-02", False)}),
        ("Art. 6(1)", {("Art. 113(c)", "2027-12-02", False), ("Art. 113(c)", "2028-08-02", False)}),
        ("Art. 6(5)", {("Art. 113", "2026-08-02", False)}),
        ("Art. 101", {("Art. 113", "2026-08-02", False)}),
        ("Art. 50(1)", {("Art. 113", "2026-08-02", False)}),
    ],
)
def test_dates_after_the_omnibus(corpus: Corpus, ref: str, expected: set[tuple[str, str, bool]]):
    assert _dates(corpus, ref) == expected


@pytest.mark.parametrize(
    ("ref", "expected"),
    [
        ("Art. 5(1)(a)", {("Art. 113(a)", "2025-02-02", False)}),
        ("Art. 6(1)", {("Art. 113(c)", "2027-08-02", False)}),
        ("Art. 9(1)", {("Art. 113", "2026-08-02", False), ("Art. 113(c)", "2027-08-02", False)}),
        ("Art. 101", {("Art. 113", "2026-08-02", False)}),
        ("Art. 53(1)", {("Art. 113(b)", "2025-08-02", False)}),
    ],
)
def test_dates_before_the_omnibus(corpus: Corpus, ref: str, expected: set[tuple[str, str, bool]]):
    assert _dates(corpus, ref, BEFORE) == expected


def test_the_gdpr_applies_from_one_date(corpus: Corpus) -> None:
    assert _dates(corpus, "Art. 6(1)", act="gdpr") == {("Art. 99(2)", "2018-05-25", False)}


def test_reference_spelling_is_tolerated(corpus: Corpus) -> None:
    assert _dates(corpus, "art.  5(1)(BA)") == _dates(corpus, "Art. 5(1)(ba)")


@pytest.mark.parametrize("ref", ["Annex III", "Recital 3", "Art. 999", "something", ""])
def test_rejects_what_is_not_an_article_of_the_text(corpus: Corpus, ref: str) -> None:
    with pytest.raises(DateError):
        application_dates(corpus, "ai-act", ref, NOW)


def test_a_provision_that_does_not_exist_yet_is_rejected(corpus: Corpus) -> None:
    with pytest.raises(DateError):
        application_dates(corpus, "ai-act", "Art. 5(1)(ba)", BEFORE)


@pytest.mark.parametrize("rule", RULES, ids=lambda r: f"{r.act} {r.version} {r.clause} {r.date}")
def test_every_date_of_the_table_stands_in_its_clause(corpus: Corpus, rule: Rule) -> None:
    as_of = NOW if rule.version == "consolidated" else BEFORE
    if rule.act == "gdpr":
        as_of = NOW
    text = " ".join(b.text for b in corpus.lookup(GoldRef(rule.act, rule.clause), as_of).blocks)
    assert format_date(rule.date) in text


def test_format_date() -> None:
    assert format_date(datetime.date(2026, 12, 2)) == "2 December 2026"
