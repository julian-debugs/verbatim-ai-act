from verbatim.retrieval.bm25 import BM25, tokenize
from verbatim.retrieval.chunking import Chunk


def _chunk(act: str, ref: str, text: str) -> Chunk:
    return Chunk(act, ref, "ctx", text)


CHUNKS = [
    _chunk("ai-act", "Art. 1", "providers of high-risk systems"),
    _chunk("ai-act", "Art. 2", "biometric identification biometric categorisation"),
    _chunk("gdpr", "Art. 3", "biometric data is a special category"),
    _chunk("gdpr", "Art. 4", "nothing relevant here"),
]


def test_tokenize_lowercases_and_splits_on_punctuation() -> None:
    assert tokenize("High-risk AI, Art. 6(1)") == ["high", "risk", "ai", "art", "6", "1"]


def test_best_match_comes_first() -> None:
    results = BM25(CHUNKS).search("biometric identification", k=3)
    assert results[0].chunk.ref == "Art. 2"
    assert [r.chunk.ref for r in results] == ["Art. 2", "Art. 3"]


def test_chunks_without_any_query_term_are_not_returned() -> None:
    assert BM25(CHUNKS).search("zebra", k=5) == []


def test_k_limits_the_result() -> None:
    assert len(BM25(CHUNKS).search("biometric", k=1)) == 1


def test_act_filter() -> None:
    results = BM25(CHUNKS).search("biometric", k=5, act="gdpr")
    assert [r.chunk.ref for r in results] == ["Art. 3"]


def test_rarer_terms_weigh_more() -> None:
    chunks = [_chunk("ai-act", "A", "common rare"), _chunk("ai-act", "B", "common common")]
    assert BM25(chunks).search("common rare", k=2)[0].chunk.ref == "A"


def test_empty_index_returns_nothing() -> None:
    assert BM25([]).search("anything", k=3) == []
