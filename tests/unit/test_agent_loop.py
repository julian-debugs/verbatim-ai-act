import json
from pathlib import Path
from typing import Any

import pytest

from verbatim.agent.loop import ACTION_SCHEMA, InvalidActionError, parse_action, run_agent
from verbatim.agent.tools import Toolbox
from verbatim.answering.pipeline import DISCLAIMER
from verbatim.evaluation.testset import Corpus
from verbatim.llm.client import Completion, Messages
from verbatim.retrieval.base import Result
from verbatim.retrieval.chunking import Chunk

AS_OF = "2026-11-27"
QUOTE = "a machine-based system that is designed to operate with varying levels of autonomy"
CHUNK = Chunk("ai-act", "Art. 3(1)", "AI Act, Article 3 Definitions", f"(1) ... {QUOTE} ...")


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    return Corpus.load(Path(__file__).parents[2] / "data" / "processed")


class FakeRetriever:
    def search(self, query: str, k: int, act: str | None = None) -> list[Result]:
        return [Result(CHUNK, 1.0)]


class FakeModel:
    def __init__(self, *contents: str) -> None:
        self._contents = list(contents)
        self.calls: list[tuple[Messages, dict[str, Any]]] = []

    def complete(self, messages: Messages, schema: dict[str, Any]) -> Completion:
        self.calls.append((list(messages), schema))  # a copy: the loop goes on appending
        return Completion(self._contents.pop(0), "fake", "fake-model", "stop")


def _action(tool: str, query: str = "", act: str = "any", ref: str = "") -> str:
    return json.dumps({"tool": tool, "query": query, "act": act, "ref": ref, "description": ""})


def _answer(quote: str = QUOTE) -> str:
    statement = {
        "text": "An AI system is machine-based.",
        "citations": [{"act": "ai-act", "ref": "Art. 3(1)", "quote": quote}],
    }
    return json.dumps({"answerable": True, "statements": [statement]})


def _run(corpus: Corpus, model: FakeModel):  # noqa: ANN202
    toolbox = Toolbox(corpus, lambda as_of: FakeRetriever(), model)
    return run_agent("What is an AI system?", AS_OF, toolbox, model, corpus)


def test_parse_action() -> None:
    action = parse_action(_action("get_article", act="ai-act", ref="Art. 5"))
    assert (action.tool, action.act, action.ref) == ("get_article", "ai-act", "Art. 5")


@pytest.mark.parametrize(
    "content",
    [
        "no json",
        "[]",
        json.dumps({"tool": "delete_everything"}),
        json.dumps({"tool": "finish"}),
        json.dumps({"tool": "finish", "query": 1, "act": "any", "ref": "", "description": ""}),
    ],
)
def test_parse_action_rejects_other_content(content: str) -> None:
    with pytest.raises(InvalidActionError):
        parse_action(content)


def test_searches_then_finishes_with_a_checked_answer(corpus: Corpus) -> None:
    model = FakeModel(_action("search_law", "AI system"), _action("finish"), _answer())
    run = _run(corpus, model)
    assert run.answer.abstention is None
    assert [s.text for s in run.answer.statements] == ["An AI system is machine-based."]
    assert [(s.tool, s.ok) for s in run.steps] == [("search_law", True)]
    assert model.calls[0][1] == ACTION_SCHEMA and model.calls[1][1] == ACTION_SCHEMA
    final_prompt = model.calls[2][0][-1]["content"]
    assert 'act="ai-act" ref="Art. 3(1)"' in final_prompt and QUOTE in final_prompt


def test_the_model_sees_what_a_tool_returned(corpus: Corpus) -> None:
    model = FakeModel(_action("search_law", "AI system"), _action("finish"), _answer())
    _run(corpus, model)
    second_step = model.calls[1][0]
    assert second_step[-2]["role"] == "assistant"
    assert "Art. 3(1)" in second_step[-1]["content"]


def test_an_invalid_action_costs_a_step_and_the_run_goes_on(corpus: Corpus) -> None:
    model = FakeModel("garbage", _action("search_law", "AI system"), _action("finish"), _answer())
    run = _run(corpus, model)
    assert [(s.tool, s.ok) for s in run.steps] == [("invalid", False), ("search_law", True)]
    assert run.answer.abstention is None


def test_the_same_call_twice_is_refused(corpus: Corpus) -> None:
    same = _action("search_law", "AI system")
    model = FakeModel(same, same, _action("finish"), _answer())
    run = _run(corpus, model)
    assert [s.ok for s in run.steps] == [True, False]


def test_stops_after_the_step_limit_without_a_final_call(corpus: Corpus) -> None:
    model = FakeModel(*(_action("search_law", f"query {i}") for i in range(7)))
    run = _run(corpus, model)
    assert run.answer.abstention == "step_limit"
    assert len(run.steps) == 6 and len(model.calls) == 7
    assert run.answer.statements == ()


def test_finishing_without_any_source_is_an_abstention(corpus: Corpus) -> None:
    model = FakeModel(_action("finish"))
    run = _run(corpus, model)
    assert run.answer.abstention == "no_sources"
    assert len(model.calls) == 1


def test_a_manipulated_citation_is_rejected_in_the_final_answer(corpus: Corpus) -> None:
    manipulated = _answer(QUOTE.replace("varying", "no"))
    model = FakeModel(_action("search_law", "AI system"), _action("finish"), manipulated)
    run = _run(corpus, model)
    assert run.answer.abstention == "no_valid_citation"
    assert len(run.answer.rejected) == 1


def test_the_rendered_run_shows_the_steps_the_sources_and_the_disclaimer(corpus: Corpus) -> None:
    from verbatim.agent.loop import render_run

    model = FakeModel(_action("search_law", "AI system"), _action("finish"), _answer())
    text = render_run(_run(corpus, model))
    assert "search_law" in text and "ai-act Art. 3(1)" in text and DISCLAIMER in text
