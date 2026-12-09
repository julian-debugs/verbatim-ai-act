import json
from pathlib import Path
from typing import Any

import pytest

from verbatim.agent.tools import Toolbox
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
    def __init__(self) -> None:
        self.calls: list[tuple[str, int, str | None]] = []

    def search(self, query: str, k: int, act: str | None = None) -> list[Result]:
        self.calls.append((query, k, act))
        return [Result(CHUNK, 1.0)]


class FakeModel:
    def __init__(self, *contents: str) -> None:
        self._contents = list(contents)
        self.messages: list[Messages] = []

    def complete(self, messages: Messages, schema: dict[str, Any]) -> Completion:
        self.messages.append(messages)
        return Completion(self._contents.pop(0), "fake", "fake-model", "stop")


def _toolbox(
    corpus: Corpus, model: FakeModel | None = None, retriever: FakeRetriever | None = None
) -> Toolbox:
    found = retriever or FakeRetriever()
    return Toolbox(corpus, lambda as_of: found, model or FakeModel(), max_words=200)


def test_get_article_returns_the_text_of_a_reference(corpus: Corpus) -> None:
    result = _toolbox(corpus).get_article("ai-act", "Art. 3(1)", AS_OF)
    assert result.ok
    (source,) = result.sources
    assert (source.act, source.ref) == ("ai-act", "Art. 3(1)")
    assert QUOTE in source.text


def test_get_article_tolerates_spelling(corpus: Corpus) -> None:
    result = _toolbox(corpus).get_article("ai-act", "art.  3(1)", AS_OF)
    assert result.ok and result.sources[0].ref == "Art. 3(1)"


@pytest.mark.parametrize(
    ("act", "ref", "reason"),
    [
        ("ai-act", "Art. 999", "not found"),
        ("ai-act", "Art. 43(1)(a)", "ambiguous"),
        ("any", "Art. 5", "act"),
        ("ai-act", "", "reference"),
    ],
)
def test_get_article_explains_what_went_wrong(
    corpus: Corpus, act: str, ref: str, reason: str
) -> None:
    result = _toolbox(corpus).get_article(act, ref, AS_OF)
    assert not result.ok and reason in result.text and result.sources == ()


def test_get_article_cuts_long_text_and_says_so(corpus: Corpus) -> None:
    result = _toolbox(corpus).get_article("ai-act", "Art. 5", AS_OF)
    assert result.ok
    assert len(result.sources[0].text.split()) <= 200
    assert "cut" in result.text


def test_search_law_passes_the_act_filter_on(corpus: Corpus) -> None:
    retriever = FakeRetriever()
    toolbox = _toolbox(corpus, retriever=retriever)
    result = toolbox.search_law("definition", "gdpr", AS_OF)
    assert result.ok and result.sources == (CHUNK,)
    toolbox.search_law("definition", "any", AS_OF)
    assert [c[2] for c in retriever.calls] == ["gdpr", None]


def test_search_law_needs_a_query(corpus: Corpus) -> None:
    assert not _toolbox(corpus).search_law(" ", "any", AS_OF).ok


def test_check_date_reports_the_date_and_the_clause(corpus: Corpus) -> None:
    result = _toolbox(corpus).check_date("ai-act", "Art. 5(1)(ba)", AS_OF)
    assert result.ok
    assert "2 December 2026" in result.text and "not yet applicable" in result.text
    assert [(s.ref) for s in result.sources] == ["Art. 113(a)"]
    assert "2 December 2026" in result.sources[0].text


def test_check_date_says_when_a_date_has_passed(corpus: Corpus) -> None:
    result = _toolbox(corpus).check_date("ai-act", "Art. 5(1)(a)", AS_OF)
    assert "applies since 2 February 2025" in result.text


def test_check_date_explains_a_bad_reference(corpus: Corpus) -> None:
    result = _toolbox(corpus).check_date("ai-act", "Annex III", AS_OF)
    assert not result.ok and "article" in result.text


def _risk(klass: str, quote: str) -> str:
    statement = {
        "text": "Creditworthiness assessment is listed.",
        "citations": [{"act": "ai-act", "ref": "Annex III", "quote": quote}],
    }
    return json.dumps({"risk_class": klass, "statements": [statement]})


def test_classify_risk_returns_a_class_with_a_verified_quote(corpus: Corpus) -> None:
    quote = "AI systems intended to be used to evaluate the creditworthiness of natural persons"
    model = FakeModel(_risk("high_risk", quote))
    result = _toolbox(corpus, model).classify_risk("A bank scores customers", AS_OF)
    assert result.ok and "high_risk" in result.text
    assert [s.ref for s in result.sources] == ["Annex III"]
    assert quote in result.sources[0].text
    prompt = model.messages[0][-1]["content"]
    assert "A bank scores customers" in prompt and 'ref="Annex III"' in prompt


@pytest.mark.parametrize(
    "content", [_risk("high_risk", "an invented quote about nothing at all"), "not json"]
)
def test_classify_risk_says_unclear_without_a_verified_basis(corpus: Corpus, content: str) -> None:
    result = _toolbox(corpus, FakeModel(content)).classify_risk("A bank", AS_OF)
    assert result.ok and "unclear" in result.text and result.sources == ()


def test_classify_risk_needs_a_description(corpus: Corpus) -> None:
    assert not _toolbox(corpus).classify_risk(" ", AS_OF).ok
