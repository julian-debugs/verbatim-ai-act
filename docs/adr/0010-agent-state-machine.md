# 0010 Agent as a small state machine without a framework

- Status: accepted
- Date: 2026-12-09

## Context

Phase 5 needs an agent that looks things up in several steps: search, read one provision,
look up an application date, classify a described use. The plan names LangGraph or a lean
custom state machine. The model is a small local one (ADR 0008), and small models are often
unreliable with the native tool call interface of a provider.

## Decision

- Write the loop in about 150 lines of project code. No new dependency.
- The model chooses every step as JSON under a fixed schema (tool and arguments). The loop
  does not use the tool call interface of any provider, so every provider behaves the same.
- At most 6 tool calls. The model then has to finish. If it does not, the result is
  "no reliable answer" with the reason `step_limit`. A repeated call is refused and counts.
- The final answer is written in a separate step from the passages the tools returned and goes
  through the validator of phase 4. The agent cannot cite anything the validator does not
  find word for word in the law.
- `check_date` is deterministic. A hand-written table says which clause of Article 113 governs
  which provisions, and a test checks that every date stands in its clause.
- `classify_risk` is a separate model call over Article 5(1), Article 6, Annex III and
  Article 50 in full. A class stands only with at least one verified quote, otherwise it is
  "unclear".

## Alternatives considered

| Option | Pros | Cons |
| --- | --- | --- |
| Own loop with schema-constrained steps | No dependency, every step visible and cached, provider independent | No ready-made graph features such as persistence |
| LangGraph | Established, state graph and tracing integrations | Large dependency, hides the prompt of each step, still needs the tool schema work |
| Native tool calls of the provider | Less prompt text | Unreliable on small models, differs per provider |
| `classify_risk` as retrieval only | No extra model call, nothing to be wrong about | The agent model still has to decide the class from many passages |

## Consequences

- Every step is a cached model call, so a run can be replayed without a model.
- The step limit and the schema keep a weak model from looping, but they do not make its
  choices good. Whether the agent beats the plain pipeline is measured on the dev questions.
- The date table is a content decision of the maintainer. It covers article references of the
  AI Act and the GDPR. It does not cover annex references, and a provision with several dates
  returns all of them with their conditions.
- The risk class is a reading of the text and not a legal conclusion. It is measured on one
  dev question until the test set grows in phase 6.
