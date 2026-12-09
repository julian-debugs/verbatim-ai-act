"""The RAG baseline: search, let a model draft statements, keep what the validator accepts.

Source references and the disclaimer are added here and never depend on the model.
"""

from dataclasses import dataclass
from typing import Any, Protocol

from verbatim.answering.prompt import build_messages
from verbatim.evaluation.testset import Corpus, GoldRef
from verbatim.llm.client import Completion, Messages
from verbatim.retrieval.base import Retriever
from verbatim.retrieval.chunking import Chunk
from verbatim.validation.citations import CheckedCitation, check_citation
from verbatim.validation.schema import ANSWER_SCHEMA, InvalidAnswerError, parse_draft

SOURCES = 8  # chunks shown to the model
DISCLAIMER = "This is not legal advice. Check the cited text and ask a qualified lawyer."
CHECK_NOTE = (
    "Checked: each quote is in the cited text. Not checked: that it supports the statement."
)
ABSTENTIONS = {
    "no_sources": "The search found no matching passage.",
    "model_abstained": "The passages found give no basis for an answer.",
    "no_valid_citation": "No statement had a citation that matches the legal text.",
    "invalid_output": "The model did not return a readable answer.",
    "step_limit": "The agent used all its steps without reaching an answer.",
    "cut_off": "The answer of the model exceeded the length limit.",
}


class Model(Protocol):
    def complete(self, messages: Messages, schema: dict[str, Any]) -> Completion: ...


@dataclass(frozen=True, slots=True)
class SourceRef:
    act: str
    ref: str
    url: str


@dataclass(frozen=True, slots=True)
class CheckedStatement:
    text: str
    citations: tuple[CheckedCitation, ...]  # only those that passed


@dataclass(frozen=True, slots=True)
class Rejection:
    statement: str
    citation: CheckedCitation


@dataclass(frozen=True, slots=True)
class Answer:
    question: str
    as_of: str
    statements: tuple[CheckedStatement, ...]
    rejected: tuple[Rejection, ...]
    sources: tuple[SourceRef, ...]  # what the search showed the model
    abstention: str | None  # a key of ABSTENTIONS
    provider: str | None
    model: str | None


def source_refs(chunks: list[Chunk], corpus: Corpus, as_of: str) -> tuple[SourceRef, ...]:
    return tuple(
        SourceRef(c.act, c.ref, corpus.lookup(GoldRef(c.act, c.ref), as_of).url) for c in chunks
    )


def answer_question(
    question: str, as_of: str, retriever: Retriever, model: Model, corpus: Corpus
) -> Answer:
    chunks = [r.chunk for r in retriever.search(question, SOURCES)]
    return finish_answer(question, as_of, chunks, model, corpus)


def finish_answer(
    question: str,
    as_of: str,
    chunks: list[Chunk],
    model: Model,
    corpus: Corpus,
    notes: tuple[str, ...] = (),
) -> Answer:
    """Let the model draft statements from `chunks` and keep what the validator accepts."""
    sources = source_refs(chunks, corpus, as_of)
    if not chunks:
        return Answer(question, as_of, (), (), sources, "no_sources", None, None)

    completion = model.complete(build_messages(question, as_of, chunks, notes), ANSWER_SCHEMA)
    statements: list[CheckedStatement] = []
    rejected: list[Rejection] = []
    abstention: str | None = None
    try:
        draft = parse_draft(completion.content)
    except InvalidAnswerError:
        abstention = "cut_off" if completion.finish_reason == "length" else "invalid_output"
    else:
        if not draft.answerable:
            abstention = "model_abstained"
        else:
            for statement in draft.statements:
                checked = [check_citation(c, corpus, as_of) for c in statement.citations]
                rejected += [Rejection(statement.text, c) for c in checked if c.problem]
                if valid := tuple(c for c in checked if not c.problem):
                    statements.append(CheckedStatement(statement.text, valid))
            if not statements:
                abstention = "no_valid_citation"
    return Answer(
        question,
        as_of,
        tuple(statements),
        tuple(rejected),
        sources,
        abstention,
        completion.provider,
        completion.model,
    )


def render(answer: Answer) -> str:
    lines = [f"Question: {answer.question}", f"Legal status as of {answer.as_of}", ""]
    if answer.abstention:
        lines.append(f"No reliable answer. {ABSTENTIONS[answer.abstention]}")
    for statement in answer.statements:
        lines.append(f"- {statement.text}")
        for checked in statement.citations:
            c = checked.citation
            lines.append(f'    {c.act} {c.ref}: "{c.quote}"')
            lines.append(f"    {checked.url}")
    if answer.statements:
        lines += ["", CHECK_NOTE]
    if answer.rejected:
        lines += ["", f"{len(answer.rejected)} citation(s) failed the check and were removed."]
    lines += ["", "Passages searched:"]
    lines += [f"  {s.act} {s.ref}  {s.url}" for s in answer.sources] or ["  none"]
    lines += ["", DISCLAIMER]
    return "\n".join(lines)
