"""Run the retrieval variants over the dev split and write the results.

    python -m verbatim.evaluation.retrieval_eval

Writes eval/runs/retrieval-<variant>.json and docs/results.md. Both are generated here and
never edited by hand. Only the dev split is read. The test split stays closed until the final
results.
"""

import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from verbatim.evaluation.retrieval_metrics import score_question
from verbatim.evaluation.stats import bootstrap_ci
from verbatim.evaluation.testset import Question, load_testset
from verbatim.ingestion.models import Document, load_document
from verbatim.retrieval.base import Retriever
from verbatim.retrieval.bm25 import BM25
from verbatim.retrieval.chunking import Chunk, build_chunks, select_documents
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
RUNS = Path("eval/runs")
RESULTS = Path("docs/results.md")
TOP = 10  # depth of the stored rankings and of MRR and nDCG
RECALL_AT = (1, 5, 10)

Factory = Callable[[list[Chunk]], Retriever]


@cache
def _embedder() -> FastEmbedder:
    return FastEmbedder()


@cache
def _scorer() -> FastEmbedScorer:
    return FastEmbedScorer()


def _dense(chunks: list[Chunk]) -> Retriever:
    return Dense(chunks, _embedder())


def _hybrid(chunks: list[Chunk]) -> Retriever:
    return Hybrid([BM25(chunks), _dense(chunks)])


def _reranked(chunks: list[Chunk]) -> Retriever:
    return Reranked(_hybrid(chunks), _scorer())


_EMBEDDING = {"embedding": EMBEDDING_MODEL}
_BOTH = {**_EMBEDDING, "reranker": RERANKER_MODEL}
VARIANTS: dict[str, tuple[str, Factory, dict[str, str]]] = {
    "bm25": ("V1 BM25", BM25, {}),
    "dense": ("V2 Dense", _dense, _EMBEDDING),
    "hybrid": ("V3 Hybrid", _hybrid, _EMBEDDING),
    "rerank": ("V4 Hybrid + reranker", _reranked, _BOTH),
}


@dataclass(frozen=True, slots=True)
class QuestionRun:
    id: str
    category: str
    ranking: list[str]
    metrics: dict[str, float]
    milliseconds: float


def _metric_names() -> list[str]:
    return [f"recall@{k}" for k in RECALL_AT] + [f"mrr@{TOP}", f"ndcg@{TOP}"]


def run_variant(
    factory: Factory, questions: list[Question], docs: list[Document]
) -> list[QuestionRun]:
    """Rank the chunks for every answerable question and score the ranking."""
    retrievers: dict[str, Retriever] = {}
    runs: list[QuestionRun] = []
    for q in questions:
        if not q.answerable:
            continue  # no gold references, nothing to measure
        if q.as_of not in retrievers:
            retrievers[q.as_of] = factory(build_chunks(docs, q.as_of))
        start = time.perf_counter()
        ranked = [r.chunk for r in retrievers[q.as_of].search(q.question, TOP)]
        milliseconds = (time.perf_counter() - start) * 1000
        metrics = {f"recall@{k}": score_question(ranked, q.gold_refs, k).recall for k in RECALL_AT}
        full = score_question(ranked, q.gold_refs, TOP)
        metrics[f"mrr@{TOP}"] = full.reciprocal_rank
        metrics[f"ndcg@{TOP}"] = full.ndcg
        runs.append(QuestionRun(q.id, q.category, [c.id for c in ranked], metrics, milliseconds))
    return runs


def _summary(runs: list[QuestionRun]) -> dict[str, tuple[float, float, float]]:
    """Mean and 95 percent bootstrap interval per metric."""
    summary: dict[str, tuple[float, float, float]] = {}
    for name in _metric_names():
        values = [r.metrics[name] for r in runs]
        low, high = bootstrap_ci(values)
        summary[name] = (sum(values) / len(values), low, high)
    return summary


def corpus_versions(documents: list[Document], questions: list[Question]) -> list[dict[str, str]]:
    """The texts the index was built from, for every as-of date among the answerable questions."""
    as_of_dates = sorted({q.as_of for q in questions if q.answerable})
    return [
        {"as_of": as_of, "celex": d.celex, "version_date": d.version_date, "status": d.status}
        for as_of in as_of_dates
        for d in select_documents(documents, as_of)
    ]


def write_run(
    path: Path,
    variant: str,
    label: str,
    runs: list[QuestionRun],
    *,
    models: dict[str, str],
    corpus: list[dict[str, str]],
) -> None:
    data = {
        "variant": variant,
        "label": label,
        "split": "dev",
        "models": models,
        "corpus": corpus,
        "questions": [
            {
                "id": r.id,
                "category": r.category,
                "metrics": r.metrics,
                "ms": round(r.milliseconds, 1),
                "ranking": r.ranking,
            }
            for r in runs
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


def render_results(results: dict[str, tuple[str, list[QuestionRun]]]) -> str:
    names = _metric_names()
    n = len(next(iter(results.values()))[1])
    lines = [
        "# Results",
        "",
        "Generated by `make eval-retrieval`. Do not edit by hand.",
        "",
        "## Retrieval on the dev split",
        "",
        f"{n} answerable questions. Each cell is the mean with a 95 percent bootstrap interval.",
        "With this few questions the intervals are wide and differences between variants are "
        "not reliable. The last column is the median search time per query on this machine, "
        "without building the index.",
        "",
        "| Variant | " + " | ".join(names) + " | ms/query |",
        "| --- |" + " --- |" * (len(names) + 1),
    ]
    for label, runs in results.values():
        summary = _summary(runs)
        cells = [f"{m:.2f} [{lo:.2f}, {hi:.2f}]" for m, lo, hi in (summary[x] for x in names)]
        median = sorted(r.milliseconds for r in runs)[len(runs) // 2]
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {median:.0f} |")
    lines += ["", "## Per question", ""]
    for label, runs in results.values():
        lines += [f"### {label}", "", "| Question | Category | " + " | ".join(names) + " |"]
        lines.append("| --- | --- |" + " --- |" * len(names))
        for r in runs:
            lines.append(
                f"| {r.id} | {r.category} | "
                + " | ".join(f"{r.metrics[x]:.2f}" for x in names)
                + " |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    documents = [load_document(p) for p in sorted(PROCESSED.glob("*.json"))]
    questions = load_testset(DEV)
    results: dict[str, tuple[str, list[QuestionRun]]] = {}
    corpus = corpus_versions(documents, questions)
    for variant, (label, factory, models) in VARIANTS.items():
        runs = run_variant(factory, questions, documents)
        write_run(
            RUNS / f"retrieval-{variant}.json", variant, label, runs, models=models, corpus=corpus
        )
        results[variant] = (label, runs)
    RESULTS.write_text(render_results(results), encoding="utf-8")
    print(f"wrote {RESULTS} and {len(results)} run files in {RUNS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
