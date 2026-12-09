"""Deterministic metrics of an answer against the gold references.

Judged by the cited references alone, without a language model. A cited reference covers a gold
reference if both name the same provision or one lies inside the other. Unlike a chunk, a
cited article counts as a whole, as it does for the validator, so "Art. 5" covers "Art. 5(1)".
Citing a whole article therefore earns recall for everything below it and costs nothing in
precision. The metric does not reward pointing at the exact passage.

- citation recall: the share of gold references that a citation covers.
- citation precision: the share of cited references that cover a gold reference.
- abstention: an unanswerable question should be refused and an answerable one answered.

Whether the statements are right is not measured here. That needs the judge of phase 6.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from verbatim.evaluation.testset import GoldRef, Question


@dataclass(frozen=True, slots=True)
class AnswerScores:
    citation_recall: float | None  # None: nothing to recall (not answerable)
    citation_precision: float | None  # None: nothing was cited
    abstention_correct: bool


def _inside(inner: str, outer: str) -> bool:
    return inner == outer or (inner.startswith(outer) and inner[len(outer)] in "(,")


def covers(cited: tuple[str, str], gold: GoldRef) -> bool:
    act, ref = cited
    return act == gold.act and (_inside(ref, gold.ref) or _inside(gold.ref, ref))


def score_answer(
    cited: Sequence[tuple[str, str]],
    gold: Sequence[GoldRef],
    *,
    answerable: bool,
    abstained: bool,
) -> AnswerScores:
    if not answerable:
        return AnswerScores(None, None, abstained)
    if abstained:
        return AnswerScores(0.0, None, False)
    refs = list(dict.fromkeys(cited))
    recall = sum(any(covers(c, g) for c in refs) for g in gold) / len(gold)
    precision = sum(any(covers(c, g) for g in gold) for c in refs) / len(refs) if refs else None
    return AnswerScores(recall, precision, True)


def cited_refs(row: dict[str, Any]) -> list[tuple[str, str]]:
    """The distinct (act, reference) pairs cited in a stored answer, in order."""
    refs = [
        (c["citation"]["act"], c["citation"]["ref"])
        for statement in row["statements"]
        for c in statement["citations"]
    ]
    return list(dict.fromkeys(refs))


def score_row(row: dict[str, Any], question: Question) -> AnswerScores:
    return score_answer(
        cited_refs(row),
        question.gold_refs,
        answerable=question.answerable,
        abstained=row["abstention"] is not None,
    )


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarise(rows: list[dict[str, Any]], questions: list[Question]) -> dict[str, float | None]:
    by_id = {q.id: q for q in questions}
    scores = [score_row(row, by_id[row["id"]]) for row in rows]
    valid = sum(len(s["citations"]) for row in rows for s in row["statements"])
    rejected = sum(len(row["rejected"]) for row in rows)
    return {
        "questions": len(rows),
        "citation_recall": _mean(
            [s.citation_recall for s in scores if s.citation_recall is not None]
        ),
        "citation_precision": _mean(
            [s.citation_precision for s in scores if s.citation_precision is not None]
        ),
        "abstention_accuracy": _mean([float(s.abstention_correct) for s in scores]),
        "citations_valid": valid,
        "citations_proposed": valid + rejected,
    }


def _cell(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def render_comparison(
    rows_by_name: dict[str, list[dict[str, Any]]], questions: list[Question]
) -> str:
    """A table with one line per question and run, then the means."""
    by_id = {q.id: q for q in questions}
    lines = ["question  run        recall  precision  abstention  steps"]
    for q in questions:
        for name, rows in rows_by_name.items():
            row = next((r for r in rows if r["id"] == q.id), None)
            if row is None:
                continue
            s = score_row(row, by_id[q.id])
            steps = len(row["steps"]) if "steps" in row else "-"
            right = "right" if s.abstention_correct else "wrong"
            lines.append(
                f"{q.id:9} {name:10} {_cell(s.citation_recall):>6}  "
                f"{_cell(s.citation_precision):>9}  {right:>10}  {steps}"
            )
    for name, rows in rows_by_name.items():
        m = summarise(rows, questions)
        lines.append(
            f"mean      {name:10} {_cell(m['citation_recall']):>6}  "
            f"{_cell(m['citation_precision']):>9}  {_cell(m['abstention_accuracy']):>10}"
        )
    return "\n".join(lines)
