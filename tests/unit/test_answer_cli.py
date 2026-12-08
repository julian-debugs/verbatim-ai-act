from pathlib import Path

from verbatim.answering import cli
from verbatim.answering.pipeline import Answer, SourceRef


def test_the_batch_run_reads_only_the_dev_split() -> None:
    assert Path("eval/testset/dev.jsonl") == cli.DEV


def test_own_questions_are_not_cached_in_the_repository() -> None:
    assert cli.ASK_CACHE.parts[0] == ".cache"


def test_summary_counts_citations_and_abstentions() -> None:
    source = SourceRef("gdpr", "Art. 1", "https://example.org")
    answers = [Answer("q", "2026-11-27", (), (), (source,), "no_sources", None, None)]
    summary = cli.summarise(answers)
    assert summary == {
        "questions": 1,
        "abstentions": 1,
        "citations_proposed": 0,
        "citations_valid": 0,
    }
