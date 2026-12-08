import json
from pathlib import Path

import pytest

from verbatim.evaluation.retrieval_eval import (
    corpus_versions,
    render_results,
    run_variant,
    write_run,
)
from verbatim.evaluation.stats import bootstrap_ci
from verbatim.evaluation.testset import GoldRef, Question
from verbatim.ingestion.models import Article, Block, Document
from verbatim.retrieval.bm25 import BM25

DOC = Document(
    act="ai-act",
    celex="x",
    version_date="2026-07-27",
    status="consolidated",
    language="en",
    url="u",
    articles=(
        Article("1", "Subject", None, None, None, None, (Block(("1",), "purpose of the act"),)),
        Article("2", "Scope", None, None, None, None, (Block(("1",), "applies to providers"),)),
    ),
    annexes=(),
    recitals=(),
)


def question(qid: str, text: str, refs: tuple[str, ...], answerable: bool = True) -> Question:
    return Question(
        id=qid,
        question=text,
        category="fact_lookup",
        answerable=answerable,
        as_of="2026-11-27",
        gold_refs=tuple(GoldRef("ai-act", r) for r in refs),
        answer_points=("p",),
        notes="",
    )


def test_run_scores_answerable_questions_and_skips_the_rest() -> None:
    questions = [
        question("q1", "who are providers", ("Art. 2(1)",)),
        question("q2", "anything", (), answerable=False),
    ]
    (run,) = run_variant(BM25, questions, [DOC])
    assert run.id == "q1"
    assert run.ranking == ["ai-act Art. 2(1)"]
    assert run.metrics["recall@1"] == 1.0
    assert run.metrics["mrr@10"] == 1.0


def test_report_lists_every_variant_and_question() -> None:
    runs = run_variant(BM25, [question("q1", "providers", ("Art. 2(1)",))], [DOC])
    text = render_results({"bm25": ("V1 BM25", runs)})
    assert "| V1 BM25 |" in text
    assert "| q1 | fact_lookup |" in text
    assert "1.00 [1.00, 1.00]" in text


def test_bootstrap_interval_is_reproducible_and_contains_the_mean() -> None:
    values = [0.0, 1.0, 1.0, 0.5, 0.0, 1.0]
    low, high = bootstrap_ci(values)
    assert (low, high) == bootstrap_ci(values)
    assert low <= sum(values) / len(values) <= high


def test_bootstrap_of_constant_values_is_a_point() -> None:
    assert bootstrap_ci([0.5] * 4) == (0.5, 0.5)


def test_bootstrap_needs_values() -> None:
    with pytest.raises(ValueError):
        bootstrap_ci([])


def test_run_file_records_models_and_corpus_versions(tmp_path: Path) -> None:
    questions = [question("q1", "providers", ("Art. 2(1)",))]
    runs = run_variant(BM25, questions, [DOC])
    path = tmp_path / "run.json"
    write_run(
        path,
        "dense",
        "V2",
        runs,
        models={"embedding": "m"},
        corpus=corpus_versions([DOC], questions),
    )
    data = json.loads(path.read_text())
    assert data["models"] == {"embedding": "m"}
    assert data["corpus"] == [
        {
            "as_of": "2026-11-27",
            "celex": "x",
            "version_date": "2026-07-27",
            "status": "consolidated",
        }
    ]
