from pathlib import Path

import pytest

from verbatim.evaluation.testset import Corpus
from verbatim.validation.citations import check_citation
from verbatim.validation.schema import Citation

AS_OF = "2026-11-27"
# Article 3(1) of the AI Act, as the corpus writes it.
QUOTE = "a machine-based system that is designed to operate with varying levels of autonomy"


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    return Corpus.load(Path(__file__).parents[2] / "data" / "processed")


def test_accepts_a_verbatim_quote(corpus: Corpus) -> None:
    result = check_citation(Citation("ai-act", "Art. 3(1)", QUOTE), corpus, AS_OF)
    assert result.problem is None
    assert result.url.startswith("https://")


def test_rejects_a_manipulated_quote(corpus: Corpus) -> None:
    manipulated = QUOTE.replace("varying", "unlimited")
    result = check_citation(Citation("ai-act", "Art. 3(1)", manipulated), corpus, AS_OF)
    assert result.problem == "quote is not in the cited text"


def test_rejects_a_real_quote_under_the_wrong_reference(corpus: Corpus) -> None:
    result = check_citation(Citation("ai-act", "Art. 3(2)", QUOTE), corpus, AS_OF)
    assert result.problem == "quote is not in the cited text"


@pytest.mark.parametrize(
    ("act", "ref"), [("ai-act", "Art. 999"), ("dsa", "Art. 3(1)"), ("gdpr", "somewhere")]
)
def test_rejects_a_reference_that_does_not_exist(corpus: Corpus, act: str, ref: str) -> None:
    result = check_citation(Citation(act, ref, QUOTE), corpus, AS_OF)
    assert result.problem is not None


def test_tolerates_typography_and_spacing_in_quote_and_reference(corpus: Corpus) -> None:
    quote = QUOTE.replace("-", "‑").replace(" system ", "  system\n")
    result = check_citation(Citation("ai-act", "art.  3(1)", quote), corpus, AS_OF)
    assert result.problem is None
    assert result.citation.ref == "Art. 3(1)"


def test_does_not_tolerate_a_change_of_case(corpus: Corpus) -> None:
    result = check_citation(Citation("ai-act", "Art. 3(1)", QUOTE.upper()), corpus, AS_OF)
    assert result.problem == "quote is not in the cited text"


@pytest.mark.parametrize("quote", ["", "a system", "achine-based system that is designed"])
def test_rejects_quotes_that_are_too_short_or_cut_inside_a_word(corpus: Corpus, quote: str) -> None:
    result = check_citation(Citation("ai-act", "Art. 3(1)", quote), corpus, AS_OF)
    assert result.problem is not None


def test_drops_the_label_the_prompt_prints_before_a_line(corpus: Corpus) -> None:
    citation = Citation("ai-act", "Art. 3", f"(1) 'AI system' means {QUOTE}")
    result = check_citation(citation, corpus, AS_OF)
    assert result.problem is None
    assert result.citation.quote.startswith("'AI system' means")


def test_keeps_a_label_that_does_not_belong_to_the_reference(corpus: Corpus) -> None:
    result = check_citation(Citation("ai-act", "Art. 3(1)", f"(7) {QUOTE}"), corpus, AS_OF)
    assert result.problem == "quote is not in the cited text"
