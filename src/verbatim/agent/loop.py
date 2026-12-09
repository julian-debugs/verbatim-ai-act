"""The agent loop: pick a tool, read the result, repeat, then answer from what was found.

The model chooses every step as JSON under a fixed schema, so the loop does not depend on the
tool call interface of a provider. After at most `MAX_CALLS` tool calls the model has to
finish. The final answer goes through the same validator as the plain pipeline. An agent that
does not finish in time gives no answer.
"""

import json
from dataclasses import dataclass
from typing import Any

from verbatim.agent.prompt import SYSTEM, observation, question_message
from verbatim.agent.tools import TOOLS, Toolbox, ToolResult
from verbatim.answering.pipeline import (
    Answer,
    Model,
    finish_answer,
    render,
    source_refs,
)
from verbatim.evaluation.testset import ACTS, Corpus
from verbatim.llm.client import Messages
from verbatim.retrieval.chunking import Chunk

MAX_CALLS = 6
ACTIONS = (*TOOLS, "finish")
ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tool": {"type": "string", "enum": list(ACTIONS)},
        "query": {"type": "string"},
        "act": {"type": "string", "enum": [*ACTS, "any"]},
        "ref": {"type": "string"},
        "description": {"type": "string"},
    },
    "required": ["tool", "query", "act", "ref", "description"],
    "additionalProperties": False,
}


class InvalidActionError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Action:
    tool: str
    query: str
    act: str
    ref: str
    description: str


@dataclass(frozen=True, slots=True)
class Step:
    tool: str
    arguments: dict[str, str]
    ok: bool


@dataclass(frozen=True, slots=True)
class AgentRun:
    answer: Answer
    steps: tuple[Step, ...]  # the tool calls, in order
    model_calls: int


def parse_action(content: str) -> Action:
    try:
        data: Any = json.loads(content)
    except json.JSONDecodeError:
        raise InvalidActionError("the action is not JSON") from None
    if not isinstance(data, dict):
        raise InvalidActionError("the action is not an object")
    fields: dict[str, Any] = data  # pyright: ignore[reportUnknownVariableType]
    values: dict[str, str] = {}
    for key in ACTION_SCHEMA["required"]:
        if not isinstance(fields.get(key), str):
            raise InvalidActionError(f"{key} is missing or not a string")
        values[key] = fields[key]
    if values["tool"] not in ACTIONS:
        raise InvalidActionError(f"unknown tool {values['tool']!r}")
    return Action(**values)


def _arguments(action: Action) -> dict[str, str]:
    arguments = {"query": action.query, "act": action.act, "ref": action.ref}
    arguments["description"] = action.description
    return {k: v for k, v in arguments.items() if v and v != "any"}


def _call(toolbox: Toolbox, action: Action, as_of: str) -> ToolResult:
    match action.tool:
        case "search_law":
            return toolbox.search_law(action.query, action.act, as_of)
        case "get_article":
            return toolbox.get_article(action.act, action.ref, as_of)
        case "check_date":
            return toolbox.check_date(action.act, action.ref, as_of)
        case _:
            return toolbox.classify_risk(action.description, as_of)


def run_agent(
    question: str, as_of: str, toolbox: Toolbox, model: Model, corpus: Corpus
) -> AgentRun:
    messages: Messages = [
        {"role": "system", "content": SYSTEM.format(max_calls=MAX_CALLS)},
        {"role": "user", "content": question_message(question, as_of)},
    ]
    steps: list[Step] = []
    seen: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
    sources: list[Chunk] = []
    notes: list[str] = []
    model_calls = 0
    for _ in range(MAX_CALLS + 1):
        completion = model.complete(messages, ACTION_SCHEMA)
        model_calls += 1
        messages.append({"role": "assistant", "content": completion.content})
        try:
            action = parse_action(completion.content)
        except InvalidActionError as error:
            steps.append(Step("invalid", {}, False))
            messages.append({"role": "user", "content": f"Invalid action: {error}. Try again."})
            continue
        if action.tool == "finish":
            if not sources:
                answer = Answer(question, as_of, (), (), (), "no_sources", None, None)
                return AgentRun(answer, tuple(steps), model_calls)
            answer = finish_answer(question, as_of, sources, model, corpus, tuple(notes))
            return AgentRun(answer, tuple(steps), model_calls + 1)
        if len(steps) >= MAX_CALLS:
            break  # a seventh tool call is not carried out
        arguments = _arguments(action)
        key = (action.tool, tuple(sorted(arguments.items())))
        if key in seen:
            steps.append(Step(action.tool, arguments, False))
            text = "Result: you already made this call. Use another tool or finish."
            messages.append({"role": "user", "content": text})
            continue
        seen.add(key)
        result = _call(toolbox, action, as_of)
        steps.append(Step(action.tool, arguments, result.ok))
        if result.ok:
            sources += [c for c in result.sources if c not in sources]
            if action.tool in ("check_date", "classify_risk"):
                notes.append(result.text.split("\n")[0])
        text = observation(action.tool, result.text, result.sources)
        messages.append({"role": "user", "content": text})
    answer = Answer(
        question, as_of, (), (), source_refs(sources, corpus, as_of), "step_limit", None, None
    )
    return AgentRun(answer, tuple(steps), model_calls)


def render_run(run: AgentRun) -> str:
    lines = ["Steps:"]
    for step in run.steps:
        shown = ", ".join(f"{k}={v!r}" for k, v in step.arguments.items())
        lines.append(f"  {step.tool}({shown}){'' if step.ok else '  [failed]'}")
    return "\n".join(lines) + "\n\n" + render(run.answer)
