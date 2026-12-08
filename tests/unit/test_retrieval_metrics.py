import math

import pytest

from verbatim.evaluation.retrieval_metrics import covers, score_question
from verbatim.evaluation.testset import GoldRef
from verbatim.retrieval.chunking import Chunk


def chunk(ref: str, act: str = "ai-act") -> Chunk:
    return Chunk(act, ref, "ctx", "text")


def gold(ref: str, act: str = "ai-act") -> GoldRef:
    return GoldRef(act, ref)


@pytest.mark.parametrize(
    ("chunk_ref", "gold_ref", "expected"),
    [
        ("Art. 5(1)", "Art. 5(1)", True),
        ("Art. 5(1)", "Art. 5(1)(a)", True),  # gold lies inside the chunk
        ("Art. 5(1)(a)", "Art. 5(1)", True),  # chunk lies inside gold
        ("Art. 5(1)", "Art. 5", True),
        ("Art. 5(1)", "Art. 51", False),
        ("Art. 5(1)", "Art. 5(10)", False),
        ("Art. 5", "Art. 5(1)", False),  # text directly under the article does not hold (1)
        ("Annex III, point 5", "Annex III, point 5(b)", True),
        ("Annex III, point 5", "Annex III", True),
        ("Annex III, point 1", "Annex III, point 10", False),
        ("Annex III", "Annex III, point 5", False),
        ("Annex I, point 1", "Annex II, point 1", False),
        ("Annex VIII, Section A", "Annex VIII, Section A, point 6", False),
        ("Annex VIII, Section A, point 6", "Annex VIII, Section A", True),
        ("Recital 1", "Recital 10", False),
        ("Recital 10", "Recital 10", True),
    ],
)
def test_covers(chunk_ref: str, gold_ref: str, expected: bool) -> None:
    assert covers(chunk(chunk_ref), gold(gold_ref)) is expected


def test_covers_requires_the_same_act() -> None:
    assert not covers(chunk("Art. 6(1)", "gdpr"), gold("Art. 6(1)", "ai-act"))


def test_perfect_ranking() -> None:
    scores = score_question(
        [chunk("Art. 1(1)"), chunk("Art. 2(1)")], [gold("Art. 1(1)"), gold("Art. 2(1)")], 5
    )
    assert (scores.recall, scores.reciprocal_rank, scores.ndcg) == (1.0, 1.0, 1.0)


def test_miss() -> None:
    scores = score_question([chunk("Art. 9(1)")], [gold("Art. 1(1)")], 5)
    assert (scores.recall, scores.reciprocal_rank, scores.ndcg) == (0.0, 0.0, 0.0)


def test_rank_and_recall_depend_on_k() -> None:
    ranked = [chunk("Art. 9(1)"), chunk("Art. 8(1)"), chunk("Art. 1(1)")]
    assert score_question(ranked, [gold("Art. 1(1)")], 2).recall == 0.0
    scores = score_question(ranked, [gold("Art. 1(1)")], 3)
    assert scores.recall == 1.0
    assert scores.reciprocal_rank == pytest.approx(1 / 3)
    assert scores.ndcg == pytest.approx(1 / math.log2(4))


def test_partial_recall_over_several_gold_references() -> None:
    ranked = [chunk("Art. 1(1)"), chunk("Art. 9(1)")]
    scores = score_question(ranked, [gold("Art. 1(1)"), gold("Art. 2(1)")], 5)
    assert scores.recall == 0.5
    assert scores.ndcg == pytest.approx(1 / (1 + 1 / math.log2(3)))


def test_second_chunk_of_the_same_provision_adds_no_gain() -> None:
    ranked = [chunk("Art. 5(1)(a)"), chunk("Art. 5(1)(b)")]
    scores = score_question(ranked, [gold("Art. 5(1)")], 5)
    assert scores.ndcg == 1.0
