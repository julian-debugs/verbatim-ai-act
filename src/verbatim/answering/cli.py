"""Ask one question, or run the dev questions.

    python -m verbatim.answering.cli ask "QUESTION" [--as-of 2026-11-27]
    python -m verbatim.answering.cli run

`run` writes eval/runs/answers-dev.json. Only the dev split is read. The test split stays
closed until the final results.
"""

import argparse
import datetime
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

from verbatim.answering.pipeline import SOURCES, Answer, answer_question, render
from verbatim.config import ConfigError, load_providers
from verbatim.evaluation.retrieval_eval import corpus_versions
from verbatim.evaluation.testset import Corpus, load_testset
from verbatim.ingestion.models import Document, load_document
from verbatim.llm.cache import DiskCache
from verbatim.llm.client import ProviderError
from verbatim.llm.fallback import FallbackChain
from verbatim.retrieval.base import Retriever
from verbatim.retrieval.bm25 import BM25
from verbatim.retrieval.chunking import build_chunks
from verbatim.retrieval.dense import Dense
from verbatim.retrieval.embedding import (
    EMBEDDING_MODEL,
    RERANKER_MODEL,
    FastEmbedder,
    FastEmbedScorer,
)
from verbatim.retrieval.hybrid import Hybrid, Reranked

PROCESSED = Path("data/processed")
DEV = Path("eval/testset/dev.jsonl")
RUN = Path("eval/runs/answers-dev.json")
DEV_CACHE = Path("eval/runs/cache")  # committed, so a run can be replayed without a model
ASK_CACHE = Path(".cache/answers")  # ignored by git: own questions stay on this machine


def _retriever(documents: list[Document], as_of: str) -> Retriever:
    """V4, the variant that did best on the dev questions."""
    chunks = build_chunks(documents, as_of)
    return Reranked(Hybrid([BM25(chunks), Dense(chunks, FastEmbedder())]), FastEmbedScorer())


def summarise(answers: list[Answer]) -> dict[str, int]:
    valid = sum(len(s.citations) for a in answers for s in a.statements)
    rejected = sum(len(a.rejected) for a in answers)
    return {
        "questions": len(answers),
        "abstentions": sum(a.abstention is not None for a in answers),
        "citations_proposed": valid + rejected,
        "citations_valid": valid,
    }


def _run(documents: list[Document], corpus: Corpus, model: FallbackChain) -> None:
    retrievers: dict[str, Retriever] = {}
    answers: list[Answer] = []
    rows: list[dict[str, object]] = []
    questions = load_testset(DEV)
    for q in questions:
        if q.as_of not in retrievers:
            retrievers[q.as_of] = _retriever(documents, q.as_of)
        start = time.perf_counter()
        answer = answer_question(q.question, q.as_of, retrievers[q.as_of], model, corpus)
        seconds = round(time.perf_counter() - start, 1)
        answers.append(answer)
        # Times are printed and not stored, so a replay from the cache gives the same file.
        rows.append({"id": q.id, "category": q.category, **asdict(answer)})
        outcome = answer.abstention or f"{len(answer.statements)} statements"
        print(f"{q.id}: {outcome}, {len(answer.rejected)} rejected, {seconds} s", flush=True)
    summary = summarise(answers)
    data = {
        "split": "dev",
        "sources": SOURCES,
        "models": {"embedding": EMBEDDING_MODEL, "reranker": RERANKER_MODEL},
        "corpus": corpus_versions(documents, questions),
        "summary": summary,
        "questions": rows,
    }
    RUN.parent.mkdir(parents=True, exist_ok=True)
    RUN.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {RUN}: {summary}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--as-of", default=datetime.date.today().isoformat())
    commands.add_parser("run")
    args = parser.parse_args(argv)
    if args.command == "ask" and not args.question.strip():
        parser.error("the question is empty")

    try:
        cache = DiskCache(DEV_CACHE if args.command == "run" else ASK_CACHE)
        model = FallbackChain(load_providers(os.environ), cache=cache)
        documents = [load_document(p) for p in sorted(PROCESSED.glob("*.json"))]
        corpus = Corpus(documents)
        if args.command == "run":
            _run(documents, corpus, model)
        else:
            retriever = _retriever(documents, args.as_of)
            print(render(answer_question(args.question, args.as_of, retriever, model, corpus)))
    except (ConfigError, ProviderError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
