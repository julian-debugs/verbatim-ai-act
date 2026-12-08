# 0006 Local embeddings with fastembed and bge-small-en-v1.5

- Status: accepted
- Date: 2026-12-08

## Context

The dense variant needs an embedding model that runs on the CPU for free and reproducibly. The
corpus is English for now, and German is an optional later extension. The cross-encoder for
reranking (see ADR 0007) must run through the same library, otherwise two heavy stacks end up
in the lockfile.

## Decision

- Add **fastembed** as a dependency. It runs ONNX models through `onnxruntime` and needs
  `numpy`, `tokenizers` and `huggingface-hub`, but not PyTorch.
- Embed with **BAAI/bge-small-en-v1.5** (384 dimensions, about 130 MB, MIT licence). Queries
  use the model's query instruction, passages do not.
- Pin the model name in code and record it in every run file.

## Alternatives considered

| Option | Pros | Cons |
| --- | --- | --- |
| fastembed with bge-small-en-v1.5 | Small, fast on CPU, no PyTorch, embeddings and reranker in one library | English only |
| sentence-transformers | Largest model choice | Pulls in PyTorch (several GB), slow CI install |
| multilingual-e5-small | Covers German | Larger vocabulary, weaker on English legal text in public benchmarks, not needed yet |
| A hosted embedding API | No local model | Needs keys and costs, results depend on a provider |

## Consequences

- One new top-level dependency, with `onnxruntime` and `numpy` as the heavy parts.
- The first run downloads the model from Hugging Face. Later runs use the local cache.
- If German questions are added, the embedding model is revisited in a new ADR and the
  variants are measured again.
