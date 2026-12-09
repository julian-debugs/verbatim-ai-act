# verbatim-ai-act

[![CI](https://github.com/julian-debugs/verbatim-ai-act/actions/workflows/ci.yml/badge.svg)](https://github.com/julian-debugs/verbatim-ai-act/actions/workflows/ci.yml)

An EU AI Act and GDPR assistant that proves every citation.

> **Not legal advice.** This is a research tool. Answers cite the legal text, but they do not
> replace advice from a qualified lawyer.

## Results

*Coming in phase 6. Numbers with confidence intervals per variant.*

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/julian-debugs/verbatim-ai-act.git && cd verbatim-ai-act
make install   # creates .venv from uv.lock and installs git hooks
make test      # lint, type check, tests
make eval-retrieval   # compare the search variants on the dev split, writes docs/results.md
```

Answers need a language model, by default a local [Ollama](https://ollama.com) server:

```bash
ollama pull qwen3.5:4b
make ask Q='What is an AI system?'   # answer with checked citations
make answers                         # the dev questions, cached answers are reused
make ask-agent Q='Since when do the prohibitions in Article 5 apply?'   # the agent with tools
make agent-eval                      # the agent on the dev questions, compared with the pipeline
```

## Architecture

A question goes through search (hybrid with reranker), a language model that drafts statements
with quotes, and a validator that keeps a statement only if at least one quote appears word for
word in the cited provision. If nothing passes, the assistant abstains. The validator proves that
a quote is in the law, not that it supports the statement.

The agent adds four tools in front of the same validator: search, the exact text of a provision,
the application dates of a provision (a table checked against Article 113, before and after the
Digital Omnibus) and a risk class with verified quotes. It stops after six tool calls. On the dev
questions it does not yet beat the plain pipeline, see the notes on phase 5 in
[docs/plan.md](docs/plan.md), which also holds the target design.

## How the evaluation works

The gold test set is created before the system exists. It is labelled twice and split into dev and
test. Part of the labels were drafted with a language model, as recorded in the guide. See the [labelling guide](eval/testset/labeling-guide.md).

Retrieval is measured deterministically against the gold references (recall@k, MRR and nDCG,
with bootstrap intervals) for BM25, dense, hybrid and reranked search. The current numbers are
in [docs/results.md](docs/results.md). They come from only 7 answerable dev questions, so the
intervals are wide and the ranking of the variants is a first impression and not a finding.

*Answer metrics, judge and its calibration are coming in phase 6.*

## Error analysis and limits

*Coming in phases 6 and 9.*

## Reproducing the results

*Coming in phase 8: cached answers and the nightly run.*

## Decisions

Architecture decision records live in [docs/adr](docs/adr):

- [0001 Topic choice](docs/adr/0001-topic-choice.md)
- [0002 Python tooling](docs/adr/0002-python-tooling.md)
- [0003 Corpus version](docs/adr/0003-corpus-version.md)
- [0004 HTML parser](docs/adr/0004-html-parser.md)
- [0005 In-memory vector index](docs/adr/0005-vector-index.md)
- [0006 Embeddings with fastembed](docs/adr/0006-embeddings-with-fastembed.md)
- [0007 Reranker](docs/adr/0007-reranker.md)
- [0008 Language model access](docs/adr/0008-llm-access.md)
- [0009 Chunk size](docs/adr/0009-chunk-size.md)
- [0010 Agent as a state machine](docs/adr/0010-agent-state-machine.md)

## Licence and data sources

Code under the [MIT licence](LICENSE).

The corpus is built from [EUR-Lex](https://eur-lex.europa.eu) (© European Union, reuse under
Decision 2011/833/EU):

| Act | Articles and annexes | Recitals |
| --- | --- | --- |
| AI Act, Regulation (EU) 2024/1689 | Consolidated text of 27 July 2026, including the Digital Omnibus (Regulation (EU) 2026/1744) | Official Journal |
| GDPR, Regulation (EU) 2016/679 | Consolidated text including the 2018 corrigendum | Official Journal |

Consolidated texts are a documentation tool without legal effect. Only the Official Journal is
authentic. See [ADR 0003](docs/adr/0003-corpus-version.md),
[data licences](docs/data-licenses.md) and the
[Omnibus status note](data/status/digital-omnibus.md).

```bash
make corpus   # download the sources (checked by sha256) and rebuild data/processed
```
