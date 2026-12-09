# 0009 Split long chunks at the legal structure, limit 350 words

- Status: accepted
- Date: 2026-12-09

## Context

The embedding model (ADR 0006) and the reranker (ADR 0007) read at most 512 tokens and cut off
the rest without a warning. Chunks of one paragraph or one annex point exceeded that limit in
35 of 1,551 cases (2.3 percent, 2.7 percent of all chunk text): 16 article paragraphs, 4 annex
points and 15 recitals. Among the dev questions this concerned one gold chunk, Art. 5(1) of
q001, of which 44 percent was visible. BM25 is not cut off, but length normalisation ranks very
long chunks low.

## Decision

- Split an article or annex chunk that is longer than **350 words**, counted over context and
  text, at the next level of the legal structure. Art. 5(1) becomes Art. 5(1)(a), (b) and so
  on. Repeat for parts that are still too long.
- Every part repeats the lead-in, the text above the split level, so a point is never read
  without the sentence that introduces it.
- Count words and not model tokens, so chunking does not depend on a model. In the corpus every
  chunk up to 350 words has at most 433 tokens of the embedding model, which leaves room for
  the question when reranking.
- Leave recitals whole. They have no structure to split at, are not binding and never are the
  only gold reference of a question.

## Alternatives considered

| Option | Pros | Cons |
| --- | --- | --- |
| Split at the legal structure | Parts keep a citable reference, gold references still match | Some text has no deeper level |
| Fixed windows with overlap | Always fits | Parts have no reference, this is variant V5 of the plan |
| Split recitals at sentences | Removes the last cut-offs | Invents a structure the text does not have |
| A model with a longer input | No splitting | Larger model, slower, replaces ADR 0006 |
| Leave as is | Nothing to do | Long enumerations such as Art. 5(1) are partly invisible |

## Consequences

- 1,711 chunks for the texts in force on 2026-11-27. 27 chunks stay over 512 tokens
  (5,511 tokens beyond the limit became 3,345): the 15 recitals and 12 chunks where several
  paragraphs share one path, so the data has no deeper level. A test lists the 12.
- The retrieval numbers changed. On the 7 dev questions only q001 is affected, for example the
  MRR of the reranked variant went from 0.11 to 0.50. The change is an observation and not a
  proven gain.
- Splitting does not make an enumeration complete in an answer. Art. 5(1) has eight parts and
  the answer sees only the best few.
- Recitals remain a known limit. It matters if a later question depends on the end of a long
  recital.
