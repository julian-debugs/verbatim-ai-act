"""When does a provision of the AI Act or the GDPR apply?

The answer comes from Article 113 of the AI Act (Article 99 of the GDPR) and from nothing
else. The table below says which clause governs which provisions. It is written by hand and
checked by tests: every date must stand in its clause of the corpus. The Digital Omnibus changed
Article 113 on 27 July 2026, so the table has one set of rules for the consolidated text and one
for the original text, and the as-of date of the question selects the set.

A provision can have more than one date. Chapter III Sections 1 to 3 apply from 2 December 2027
for Annex III systems and from 2 August 2028 for Annex I systems, and every date is returned
together with its condition. A clause that covers only a part of the provision asked about is
marked `partial`. Ask for the point itself, for example Art. 5(1)(ba), to get the exact date.
"""

import datetime
import re
from collections.abc import Callable
from dataclasses import dataclass

from verbatim.evaluation.testset import Corpus, GoldRef
from verbatim.ingestion.models import Document

Path = tuple[str, ...]


class DateError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Provision:
    number: str
    path: Path
    chapter: str | None
    section: str | None


@dataclass(frozen=True, slots=True)
class DateEntry:
    clause: str  # where the date stands, for example "Art. 113(a)"
    date: datetime.date
    condition: str
    partial: bool


# "all": the clause governs the whole provision. "part": only a part of it.
Match = str | None


@dataclass(frozen=True, slots=True)
class Rule:
    act: str
    version: str  # "consolidated" or "official-journal", the kind of text the rule is read from
    clause: str
    date: datetime.date
    condition: str
    matches: Callable[[Provision], Match]


def _within(path: Path, outer: Path) -> bool:
    return path[: len(outer)] == outer


def _scope(provision: Provision, exceptions: tuple[Path, ...]) -> Match:
    """ "all" unless an exception lies inside or equals the provision. Used for article 5."""
    if any(_within(provision.path, e) for e in exceptions):
        return None
    return "part" if any(_within(e, provision.path) for e in exceptions) else "all"


def _only(provision: Provision, parts: tuple[Path, ...]) -> Match:
    """The opposite of `_scope`: the clause governs only these parts of article 5."""
    if any(_within(provision.path, p) for p in parts):
        return "all"
    return "part" if any(_within(p, provision.path) for p in parts) else None


_ART5_LATE: tuple[Path, ...] = (("1", "ba"), ("1", "bb"), ("1a",), ("1b",))


def _chapters_one_two(p: Provision) -> Match:
    if p.chapter not in ("I", "II"):
        return None
    return _scope(p, _ART5_LATE) if p.number == "5" else "all"


def _art5_late(p: Provision) -> Match:
    return _only(p, _ART5_LATE) if p.number == "5" else None


def _later_chapters(p: Provision) -> Match:
    """Chapter III Section 4, Chapters V, VII and XII and Article 78, except Article 101."""
    if p.number == "101":
        return None
    in_scope = (
        (p.chapter == "III" and p.section == "4")
        or p.chapter in ("V", "VII", "XII")
        or p.number == "78"
    )
    return "all" if in_scope else None


def _high_risk_chapter(p: Provision) -> Match:
    """Chapter III Sections 1 to 3, except Article 6(5)."""
    if p.chapter != "III" or p.section not in ("1", "2", "3"):
        return None
    if p.number == "6" and _within(p.path, ("5",)):
        return None
    return "part" if p.number == "6" and p.path == () else "all"


def _omnibus_articles(p: Provision) -> Match:
    return "all" if p.number.isdigit() and 102 <= int(p.number) <= 110 else None


def _not_in_a_clause(p: Provision) -> Match:
    """What no other clause names applies from the general date."""
    return "general"


def _high_risk_original(p: Provision, *, article_6_1: bool) -> Match:
    """Original text: Article 6(1) and "the corresponding obligations" apply a year later."""
    if p.chapter != "III" or p.section not in ("1", "2", "3"):
        return None
    inside = p.number == "6" and _within(p.path, ("1",))
    if inside:
        return "all" if article_6_1 else None
    return "all"


def _date(year: int, month: int, day: int) -> datetime.date:
    return datetime.date(year, month, day)


AI = "ai-act"
NEW = "consolidated"
OLD = "official-journal"
GENERAL = "AI systems and provisions that no other clause names"
LATER = "Chapter III Section 4 and Chapters V, VII, XII"
RULES: tuple[Rule, ...] = (
    # The consolidated text, including the Digital Omnibus.
    Rule(AI, NEW, "Art. 113(a)", _date(2025, 2, 2), "Chapters I and II", _chapters_one_two),
    Rule(
        AI,
        NEW,
        "Art. 113(a)",
        _date(2026, 12, 2),
        "Art. 5(1) points (ba) and (bb), Art. 5(1a) and (1b)",
        _art5_late,
    ),
    Rule(AI, NEW, "Art. 113(b)", _date(2025, 8, 2), LATER, _later_chapters),
    Rule(
        AI,
        NEW,
        "Art. 113(c)",
        _date(2027, 12, 2),
        "high-risk AI systems under Art. 6(2) and Annex III",
        _high_risk_chapter,
    ),
    Rule(
        AI,
        NEW,
        "Art. 113(c)",
        _date(2028, 8, 2),
        "high-risk AI systems under Art. 6(1) and Annex I",
        _high_risk_chapter,
    ),
    Rule(AI, NEW, "Art. 113(d)", _date(2026, 7, 27), "Articles 102 to 110", _omnibus_articles),
    Rule(AI, NEW, "Art. 113", _date(2026, 8, 2), GENERAL, _not_in_a_clause),
    # The original text of 2024.
    Rule(AI, OLD, "Art. 113(a)", _date(2025, 2, 2), "Chapters I and II", _chapters_one_two),
    Rule(AI, OLD, "Art. 113(b)", _date(2025, 8, 2), LATER, _later_chapters),
    Rule(
        AI,
        OLD,
        "Art. 113(c)",
        _date(2027, 8, 2),
        "Art. 6(1) and the corresponding obligations",
        lambda p: _high_risk_original(p, article_6_1=True),
    ),
    Rule(
        AI,
        OLD,
        "Art. 113",
        _date(2026, 8, 2),
        "high-risk AI systems under Art. 6(2) and Annex III",
        lambda p: _high_risk_original(p, article_6_1=False),
    ),
    Rule(AI, OLD, "Art. 113", _date(2026, 8, 2), GENERAL, _not_in_a_clause),
    # The GDPR has one date for everything.
    Rule("gdpr", NEW, "Art. 99(2)", _date(2018, 5, 25), "the whole Regulation", lambda p: "all"),
)

_REFERENCE = re.compile(r"^Art\. (\d+[a-z]?)((?:\([^()]+\))*)$")


def format_date(date: datetime.date) -> str:
    return f"{date.day} {date:%B} {date.year}"


def _provision(document: Document, number: str, labels: str) -> Provision:
    article = document.article(number)
    path = tuple(re.findall(r"\(([^()]+)\)", labels))
    return Provision(number, path, article.chapter, article.section)


def application_dates(corpus: Corpus, act: str, ref: str, as_of: str) -> list[DateEntry]:
    """Every date from which `ref` applies, with the clause it stands in."""
    ref_spelled = corpus.spelling(GoldRef(act, ref), as_of)
    match = _REFERENCE.match(ref_spelled.ref)
    if not match:
        raise DateError(f"{ref!r} is not an article reference like Art. 5(1)")
    if problem := corpus.problem(ref_spelled, as_of):
        raise DateError(problem)
    document = corpus.document(ref_spelled, as_of)
    if document is None:
        raise DateError(f"no {act} text in force on {as_of}")
    provision = _provision(document, match.group(1), match.group(2))
    version = NEW if document.status == "consolidated" else OLD
    rules = [r for r in RULES if r.act == act and r.version == version]
    entries: list[DateEntry] = []
    for rule in rules:
        if rule.matches is _not_in_a_clause:
            continue
        kind = rule.matches(provision)
        if kind:
            entries.append(DateEntry(rule.clause, rule.date, rule.condition, kind == "part"))
    if not entries:
        for rule in rules:
            if rule.matches is _not_in_a_clause:
                entries.append(DateEntry(rule.clause, rule.date, rule.condition, False))
    return entries
