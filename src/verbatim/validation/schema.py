"""The structured answer a model has to return: statements, each with its citations."""

import json
from dataclasses import dataclass
from typing import Any

from verbatim.evaluation.testset import ACTS


class InvalidAnswerError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Citation:
    act: str
    ref: str
    quote: str


@dataclass(frozen=True, slots=True)
class Statement:
    text: str
    citations: tuple[Citation, ...]


@dataclass(frozen=True, slots=True)
class Draft:
    """What the model claims, before any check."""

    answerable: bool
    statements: tuple[Statement, ...]


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


_STRING = {"type": "string"}
_ACT = {"type": "string", "enum": list(ACTS)}
_CITATION = _object({"act": _ACT, "ref": _STRING, "quote": _STRING})
ANSWER_SCHEMA = _object(
    {
        "answerable": {"type": "boolean"},
        "statements": {
            "type": "array",
            "items": _object({"text": _STRING, "citations": {"type": "array", "items": _CITATION}}),
        },
    }
)


def _get[T](data: Any, key: str, kind: type[T]) -> T:
    if not isinstance(data, dict) or not isinstance(value := data.get(key), kind):  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        raise InvalidAnswerError(f"{key} is missing or not a {kind.__name__}")
    return value


def parse_draft(content: str) -> Draft:
    """Parse the model output. Providers differ in how strictly they follow a schema."""
    try:
        data: Any = json.loads(content)
    except json.JSONDecodeError as error:
        raise InvalidAnswerError(f"not JSON: {error}") from None
    statements = tuple(
        Statement(
            _get(s, "text", str),
            tuple(
                Citation(_get(c, "act", str), _get(c, "ref", str), _get(c, "quote", str))
                for c in _get(s, "citations", list)  # pyright: ignore[reportUnknownVariableType]
            ),
        )
        for s in _get(data, "statements", list)  # pyright: ignore[reportUnknownVariableType]
    )
    return Draft(_get(data, "answerable", bool), statements)
