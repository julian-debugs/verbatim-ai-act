import json
from pathlib import Path
from typing import Any

import pytest

from verbatim.answering.pipeline import CHECK_NOTE, DISCLAIMER, answer_question, render
from verbatim.evaluation.testset import Corpus
from verbatim.llm.client import Completion
from verbatim.retrieval.base import Result
from verbatim.retrieval.chunking import Chunk

AS_OF = "2026-11-27"
QUOTE = "a machine-based system that is designed to operate with varying levels of autonomy"
CHUNK = Chunk("ai-act", "Art. 3(1)", "AI Act, Article 3 Definitions", f"(1) ... {QUOTE} ...")


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    return Corpus.load(Path(__file__).parents[2] / "data" / "processed")


class FakeRetriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks

    def search(self, query: str, k: int, act: str | None = None) -> list[Result]:
        return [Result(c, 1.0) for c in self._chunks[:k]]


class FakeModel:
    def __init__(self, content: str, finish_reason: str = "stop") -> None:
        self._content = content
        self._finish_reason = finish_reason
        self.messages: list[dict[str, str]] = []

    def complete(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> Completion:
        self.messages = messages
        return Completion(self._content, "fake", "fake-model", self._finish_reason)


def _draft(*quotes: str, answerable: bool = True) -> str:
    statements = [
        {
            "text": f"Statement {i}.",
            "citations": [{"act": "ai-act", "ref": "Art. 3(1)", "quote": q}],
        }
        for i, q in enumerate(quotes)
    ]
    return json.dumps({"answerable": answerable, "statements": statements})


def test_keeps_only_statements_with_a_valid_citation(corpus: Corpus) -> None:
    model = FakeModel(_draft(QUOTE, "an invented quote that is not there"))
    answer = answer_question("What?", AS_OF, FakeRetriever([CHUNK]), model, corpus)
    assert answer.abstention is None
    assert [s.text for s in answer.statements] == ["Statement 0."]
    assert [r.statement for r in answer.rejected] == ["Statement 1."]


def test_the_prompt_holds_question_date_and_sources(corpus: Corpus) -> None:
    model = FakeModel(_draft(QUOTE))
    answer_question("What is it?", AS_OF, FakeRetriever([CHUNK]), model, corpus)
    prompt = model.messages[-1]["content"]
    assert "What is it?" in prompt and AS_OF in prompt
    assert 'act="ai-act" ref="Art. 3(1)"' in prompt and QUOTE in prompt


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (_draft(QUOTE, answerable=False), "model_abstained"),
        (_draft("an invented quote that is not there"), "no_valid_citation"),
        (_draft(), "no_valid_citation"),
        ("not json", "invalid_output"),
    ],
)
def test_abstains(corpus: Corpus, content: str, reason: str) -> None:
    answer = answer_question("What?", AS_OF, FakeRetriever([CHUNK]), FakeModel(content), corpus)
    assert answer.abstention == reason
    assert answer.statements == ()


def test_abstains_without_asking_the_model_when_nothing_is_found(corpus: Corpus) -> None:
    model = FakeModel(_draft(QUOTE))
    answer = answer_question("What?", AS_OF, FakeRetriever([]), model, corpus)
    assert answer.abstention == "no_sources"
    assert model.messages == []


@pytest.mark.parametrize("content", [_draft(QUOTE), _draft(answerable=False), "not json"])
def test_every_rendered_answer_has_sources_and_a_disclaimer(corpus: Corpus, content: str) -> None:
    answer = answer_question("What?", AS_OF, FakeRetriever([CHUNK]), FakeModel(content), corpus)
    text = render(answer)
    assert "ai-act Art. 3(1)" in text
    assert "https://" in text
    assert DISCLAIMER in text
    assert (CHECK_NOTE in text) == bool(answer.statements)


def test_names_a_cut_off_answer(corpus: Corpus) -> None:
    model = FakeModel('{"answerable": true, "statem', finish_reason="length")
    answer = answer_question("What?", AS_OF, FakeRetriever([CHUNK]), model, corpus)
    assert answer.abstention == "cut_off"
