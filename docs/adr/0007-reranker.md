# 0007 Cross-encoder reranker with ms-marco-MiniLM

- Status: accepted
- Date: 2026-12-08

## Context

Variant V4 reranks the hybrid result with a cross-encoder. The plan asks whether the reranker
is worth its latency, so a small model that runs on the CPU in a pull request is more useful
than the strongest one. Candidates must be available through fastembed (ADR 0006).

## Decision

- Rerank the top 30 candidates of the hybrid search with
  **Xenova/ms-marco-MiniLM-L-6-v2** and return the best `k`.

## Alternatives considered

| Option | Pros | Cons |
| --- | --- | --- |
| ms-marco-MiniLM-L-6-v2 | About 80 MB, fast on CPU, well known baseline | Trained on web search passages and not on legal text |
| BAAI/bge-reranker-base | Stronger in benchmarks | About 1 GB, several times slower, hurts the latency question |
| No reranker | Simplest | V4 would be missing from the ablation |

## Consequences

- The latency of reranking 30 candidates is measured and reported next to the quality gain.
- If the small model does not help on legal text, the larger one is tried as an extra
  variant before the conclusion is written down.
