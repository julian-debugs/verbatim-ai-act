"""Ask the agent one question, or run it over the dev questions and compare with the baseline.

    python -m verbatim.agent.cli ask "QUESTION" [--as-of 2026-11-27]
    python -m verbatim.agent.cli run

`run` writes eval/runs/agent-dev.json. Only the dev split is read. The test split stays closed
until the final results. The baseline is the stored run of the plain pipeline
(eval/runs/answers-dev.json).
"""

import argparse
import datetime
import json
import os
import sys
import time
from dataclasses import asdict
from functools import cache
from pathlib import Path
from typing import Any

from verbatim.agent.loop import MAX_CALLS, AgentRun, render_run, run_agent
from verbatim.agent.tools import Toolbox
from verbatim.answering.search import build_retriever
from verbatim.config import ConfigError, load_providers
from verbatim.evaluation.answer_metrics import render_comparison, score_row, summarise
from verbatim.evaluation.retrieval_eval import corpus_versions
from verbatim.evaluation.testset import Corpus, Question, load_testset
from verbatim.ingestion.models import load_document
from verbatim.llm.cache import DiskCache
from verbatim.llm.client import ProviderError
from verbatim.llm.fallback import FallbackChain
from verbatim.retrieval.base import Retriever
from verbatim.retrieval.embedding import EMBEDDING_MODEL, RERANKER_MODEL

PROCESSED = Path("data/processed")
DEV = Path("eval/testset/dev.jsonl")
BASELINE = Path("eval/runs/answers-dev.json")
RUN = Path("eval/runs/agent-dev.json")
DEV_CACHE = Path("eval/runs/cache")  # committed, so a run can be replayed without a model
ASK_CACHE = Path(".cache/answers")  # ignored by git: own questions stay on this machine


def _setup(cache_dir: Path) -> tuple[Corpus, Toolbox, FallbackChain]:
    documents = [load_document(p) for p in sorted(PROCESSED.glob("*.json"))]
    corpus = Corpus(documents)
    model = FallbackChain(load_providers(os.environ), cache=DiskCache(cache_dir))

    @cache
    def retriever(as_of: str) -> Retriever:
        return build_retriever(documents, as_of)

    return corpus, Toolbox(corpus, retriever, model), model


def _row(question: Question, run: AgentRun) -> dict[str, Any]:
    row: dict[str, Any] = {"id": question.id, "category": question.category}
    row |= {"steps": [asdict(s) for s in run.steps], "model_calls": run.model_calls}
    return row | asdict(run.answer)


def _run() -> None:
    corpus, toolbox, model = _setup(DEV_CACHE)
    questions = load_testset(DEV)
    rows: list[dict[str, Any]] = []
    for q in questions:
        start = time.perf_counter()
        run = run_agent(q.question, q.as_of, toolbox, model, corpus)
        seconds = round(time.perf_counter() - start, 1)
        rows.append(_row(q, run))
        outcome = run.answer.abstention or f"{len(run.answer.statements)} statements"
        print(f"{q.id}: {len(run.steps)} tool calls, {outcome}, {seconds} s", flush=True)
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))["questions"]
    compared = {"baseline": baseline, "agent": rows}
    # Times are printed and not stored, so a replay from the cache gives the same file.
    by_id = {q.id: q for q in questions}
    for row in rows:
        row["metrics"] = {
            name: asdict(score_row(next(r for r in data if r["id"] == row["id"]), by_id[row["id"]]))
            for name, data in compared.items()
        }
    documents = [load_document(p) for p in sorted(PROCESSED.glob("*.json"))]
    data = {
        "split": "dev",
        "max_tool_calls": MAX_CALLS,
        "models": {"embedding": EMBEDDING_MODEL, "reranker": RERANKER_MODEL},
        "corpus": corpus_versions(documents, questions),
        "summary": {name: summarise(r, questions) for name, r in compared.items()},
        "questions": rows,
    }
    RUN.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(render_comparison(compared, questions))
    print(f"wrote {RUN}")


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
        if args.command == "run":
            _run()
        else:
            corpus, toolbox, model = _setup(ASK_CACHE)
            print(render_run(run_agent(args.question, args.as_of, toolbox, model, corpus)))
    except (ConfigError, ProviderError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
