# 0005 In-memory vector index for the retrieval baseline, Qdrant later

- Status: accepted
- Date: 2026-12-08

## Context

The plan names Qdrant in Docker, with pgvector as an alternative. The corpus has 1,551 chunks
(959 for the AI Act, 592 for the GDPR, counted for the texts in force on 2026-11-27) and the
embeddings are computed once. Phase 3 only measures retrieval quality
on a handful of dev questions. Pull requests run in CI without Docker services. Phase 7 starts
the service stack with Compose.

## Decision

- Keep the dense vectors in a NumPy array and search them by exact cosine similarity.
- Put every search variant behind the `Retriever` protocol, so the index can be swapped for
  Qdrant in phase 7 without touching the evaluation.
- Cache the embeddings on disk, keyed by model and chunk text, so a repeated run needs no model.

## Alternatives considered

| Option | Pros | Cons |
| --- | --- | --- |
| NumPy array with exact search | No service, deterministic, exact results, trivial in CI | Does not scale beyond a few hundred thousand chunks, no server-side BM25 |
| Qdrant in Docker | Production setup, dense and sparse search in one place | Needs Docker in every eval run and in CI, adds a client dependency, approximate search could blur small differences |
| pgvector | One database for everything | Needs Postgres, no native BM25, same CI cost as Qdrant |

## Consequences

- `make eval-retrieval` runs anywhere without a service.
- Exact search means differences between variants come from the method and not from the index.
- Qdrant is revisited in phase 7 with its own ADR. The numbers measured here show whether the
  swap changes anything.
