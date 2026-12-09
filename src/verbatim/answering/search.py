"""The search the answering pipeline and the agent share."""

from verbatim.ingestion.models import Document
from verbatim.retrieval.base import Retriever
from verbatim.retrieval.bm25 import BM25
from verbatim.retrieval.chunking import build_chunks
from verbatim.retrieval.dense import Dense
from verbatim.retrieval.embedding import FastEmbedder, FastEmbedScorer
from verbatim.retrieval.hybrid import Hybrid, Reranked


def build_retriever(documents: list[Document], as_of: str) -> Retriever:
    """V4, the variant that did best on the dev questions."""
    chunks = build_chunks(documents, as_of)
    return Reranked(Hybrid([BM25(chunks), Dense(chunks, FastEmbedder())]), FastEmbedScorer())
