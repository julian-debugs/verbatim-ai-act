# 0008 Language model access with the standard library

- Status: accepted
- Date: 2026-12-08

## Context

Answers need a language model. The project has to run without costs, providers must be
swappable and free tiers change often. The providers in the plan and a local Ollama server
speak the OpenAI chat completions format. Only one request type is needed: a non-streaming
completion with a JSON schema for the answer.

## Decision

- Call `/chat/completions` with `urllib` from the standard library. No new dependency.
- Use a local **Ollama** server with `qwen3.5:4b` by default. Online providers are configured
  through environment variables and form a fallback chain. The chain moves on after a rate
  limit, a server error or no response, and stops on any other error.
- Do not follow redirects, and keep keys and response bodies out of error messages.
- Cache completions on disk, keyed by provider, model, prompt and parameters. The cache of the
  dev run is committed. Own questions are cached outside the repository.
- Parse the answer strictly in the project's own code, because providers differ in how closely
  they follow a schema.

## Alternatives considered

| Option | Pros | Cons |
| --- | --- | --- |
| `urllib` | No dependency, every request and error visible, small | No retries or streaming, own error mapping |
| `openai` client | Widely used, retries and typed responses | Several new dependencies for one request type |
| LiteLLM | Fallback and many providers built in | Large dependency, hides what the fallback does |
| A hosted model as default | Better answers, faster | Needs a key, limits and data terms of a provider |

## Consequences

- A run needs no key. The first one needs Ollama with the model pulled, later ones replay the
  cache.
- The small local model is slow (up to a few minutes per question on a laptop) and weak. Its
  answers are a baseline and not a measure of what the pipeline can do with a stronger model.
- Temperature 0 does not make the local model fully deterministic. Reproducibility comes from
  the cache.
- The online providers are configured but have not been run against their real services.
