import json
from pathlib import Path
from typing import Any

import pytest

from verbatim.llm.cache import DiskCache
from verbatim.llm.client import (
    Completion,
    Provider,
    ProviderError,
    ProviderUnavailableError,
    complete,
)
from verbatim.llm.fallback import FallbackChain

MESSAGES = [{"role": "user", "content": "hi"}]
SCHEMA: dict[str, Any] = {"type": "object"}
FIRST = Provider("first", "https://first.example/v1", "model-a", api_key="secret-key")
SECOND = Provider("second", "http://localhost:1/v1", "model-b", extra={"presence_penalty": 0})


def _reply(content: str, finish: str = "stop") -> bytes:
    choice = {"message": {"content": content}, "finish_reason": finish}
    return json.dumps({"choices": [choice]}).encode()


class FakeTransport:
    def __init__(self, replies: dict[str, tuple[int, bytes]]) -> None:
        self.replies = replies
        self.requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def __call__(
        self, url: str, headers: dict[str, str], body: bytes, timeout: float
    ) -> tuple[int, bytes]:
        self.requests.append((url, headers, json.loads(body)))
        for part, reply in self.replies.items():
            if part in url:
                return reply
        raise ProviderUnavailableError("connection refused")


def test_sends_an_openai_compatible_request() -> None:
    transport = FakeTransport({"first": (200, _reply("ok"))})
    completion = complete(FIRST, MESSAGES, SCHEMA, transport=transport)
    assert completion == Completion("ok", "first", "model-a", "stop")
    url, headers, body = transport.requests[0]
    assert url == "https://first.example/v1/chat/completions"
    assert headers["Authorization"] == "Bearer secret-key"
    assert body["temperature"] == 0
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA


def test_sends_no_authorization_without_a_key_and_adds_provider_parameters() -> None:
    transport = FakeTransport({"localhost": (200, _reply("ok"))})
    complete(SECOND, MESSAGES, SCHEMA, transport=transport)
    _, headers, body = transport.requests[0]
    assert "Authorization" not in headers
    assert body["presence_penalty"] == 0


def test_the_key_appears_in_neither_repr_nor_errors() -> None:
    transport = FakeTransport({"first": (401, b"bad key secret-key")})
    with pytest.raises(ProviderError) as error:
        complete(FIRST, MESSAGES, SCHEMA, transport=transport)
    assert "secret-key" not in str(error.value)
    assert "secret-key" not in repr(FIRST)


@pytest.mark.parametrize("status", [429, 500, 503])
def test_falls_back_on_rate_limits_and_server_errors(status: int) -> None:
    transport = FakeTransport({"first": (status, b""), "localhost": (200, _reply("ok"))})
    chain = FallbackChain([FIRST, SECOND], transport=transport)
    assert chain.complete(MESSAGES, SCHEMA).provider == "second"


def test_does_not_fall_back_on_a_configuration_error() -> None:
    transport = FakeTransport({"first": (401, b""), "localhost": (200, _reply("ok"))})
    with pytest.raises(ProviderError):
        FallbackChain([FIRST, SECOND], transport=transport).complete(MESSAGES, SCHEMA)


def test_reports_when_every_provider_fails() -> None:
    with pytest.raises(ProviderError, match="first.*second"):
        FallbackChain([FIRST, SECOND], transport=FakeTransport({})).complete(MESSAGES, SCHEMA)


def test_a_cached_answer_needs_no_provider(tmp_path: Path) -> None:
    online = FakeTransport({"first": (200, _reply("ok"))})
    FallbackChain([FIRST], cache=DiskCache(tmp_path), transport=online).complete(MESSAGES, SCHEMA)
    offline = FakeTransport({})
    chain = FallbackChain([FIRST], cache=DiskCache(tmp_path), transport=offline)
    assert chain.complete(MESSAGES, SCHEMA).content == "ok"
    assert offline.requests == []
    assert "secret-key" not in next(tmp_path.glob("*.json")).read_text()


def test_the_cache_key_covers_model_prompt_and_parameters(tmp_path: Path) -> None:
    transport = FakeTransport({"first": (200, _reply("ok"))})
    cache = DiskCache(tmp_path)
    other_model = Provider("first", FIRST.base_url, "model-z")
    FallbackChain([FIRST], cache=cache, transport=transport).complete(MESSAGES, SCHEMA)
    FallbackChain([other_model], cache=cache, transport=transport).complete(MESSAGES, SCHEMA)
    chain = FallbackChain([FIRST], cache=cache, transport=transport)
    chain.complete([{"role": "user", "content": "other"}], SCHEMA)
    chain.complete(MESSAGES, {"type": "array"})
    assert len(transport.requests) == 4


def test_an_unfinished_answer_is_not_cached(tmp_path: Path) -> None:
    transport = FakeTransport({"first": (200, _reply("cut", "length"))})
    chain = FallbackChain([FIRST], cache=DiskCache(tmp_path), transport=transport)
    chain.complete(MESSAGES, SCHEMA)
    assert list(tmp_path.glob("*.json")) == []
