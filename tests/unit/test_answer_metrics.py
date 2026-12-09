from verbatim.evaluation.answer_metrics import AnswerScores, cited_refs, score_answer
from verbatim.evaluation.testset import GoldRef

GOLD = (GoldRef("ai-act", "Art. 5(1)"), GoldRef("ai-act", "Art. 113(a)"))


def test_recall_and_precision_follow_the_containment_rule() -> None:
    cited = [("ai-act", "Art. 5(1)(a)"), ("ai-act", "Art. 6(1)")]
    scores = score_answer(cited, GOLD, answerable=True, abstained=False)
    assert scores == AnswerScores(0.5, 0.5, True)


def test_a_whole_article_includes_what_is_below_it() -> None:
    # The validator reads "Art. 113" as the whole article, so it covers "Art. 113(a)".
    scores = score_answer([("ai-act", "Art. 113")], GOLD[1:], answerable=True, abstained=False)
    assert scores.citation_recall == 1.0 and scores.citation_precision == 1.0


def test_a_neighbouring_reference_does_not_count() -> None:
    cited = [("ai-act", "Art. 5(10)"), ("gdpr", "Art. 5(1)"), ("ai-act", "Art. 50")]
    scores = score_answer(cited, GOLD[:1], answerable=True, abstained=False)
    assert scores.citation_recall == 0.0 and scores.citation_precision == 0.0


def test_the_same_reference_cited_twice_counts_once() -> None:
    cited = [("ai-act", "Art. 5(1)"), ("ai-act", "Art. 5(1)")]
    scores = score_answer(cited, GOLD[:1], answerable=True, abstained=False)
    assert scores.citation_precision == 1.0


def test_an_abstention_on_an_answerable_question_scores_zero_recall() -> None:
    scores = score_answer([], GOLD, answerable=True, abstained=True)
    assert scores == AnswerScores(0.0, None, False)


def test_a_correct_abstention() -> None:
    assert score_answer([], (), answerable=False, abstained=True) == AnswerScores(None, None, True)


def test_cited_refs_reads_a_stored_answer() -> None:
    row = {
        "statements": [
            {"citations": [{"citation": {"act": "gdpr", "ref": "Art. 9(1)", "quote": "q"}}]},
            {"citations": [{"citation": {"act": "gdpr", "ref": "Art. 9(1)", "quote": "r"}}]},
        ]
    }
    assert cited_refs(row) == [("gdpr", "Art. 9(1)")]
