"""One chat completion over the OpenAI-compatible interface, with the standard library.

Redirects are not followed, so an API key never travels to another host. Error messages hold
the provider and the status code only, never the request or the response body.
"""

import http.client
import json
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

MAX_TOKENS = 4000
TIMEOUT_SECONDS = 600.0  # a local model on a laptop can take minutes

Messages = list[dict[str, str]]
# (url, headers, body, timeout) -> (status code, response body)
Transport = Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]]


class ProviderError(Exception):
    """The request failed and another provider would not fix the cause."""


class ProviderUnavailableError(ProviderError):
    """Rate limit, server error or no connection: the next provider may answer."""


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    extra: Mapping[str, Any] = field(default_factory=dict[str, Any])  # provider specific


@dataclass(frozen=True, slots=True)
class Completion:
    content: str
    provider: str
    model: str
    finish_reason: str


def request_body(provider: Provider, messages: Messages, schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": provider.model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": schema, "strict": True},
        },
        **provider.extra,
    }


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _http_post(url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.build_opener(_NoRedirect).open(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, b""
    except (OSError, http.client.HTTPException) as error:
        raise ProviderUnavailableError(f"no response ({type(error).__name__})") from None


def complete(
    provider: Provider,
    messages: Messages,
    schema: dict[str, Any],
    *,
    transport: Transport = _http_post,
) -> Completion:
    headers = {"Content-Type": "application/json", "User-Agent": "verbatim"}
    if provider.api_key:
        headers["Authorization"] = f"Bearer {provider.api_key}"
    url = f"{provider.base_url.rstrip('/')}/chat/completions"
    body = json.dumps(request_body(provider, messages, schema)).encode()
    status, response = transport(url, headers, body, TIMEOUT_SECONDS)
    if status == 429 or status >= 500:
        raise ProviderUnavailableError(f"HTTP {status}")
    if status != 200:
        raise ProviderError(f"{provider.name}: HTTP {status}")
    try:
        choice = json.loads(response)["choices"][0]
        content = choice["message"]["content"]
        finish = str(choice.get("finish_reason"))
    except (ValueError, LookupError, TypeError, AttributeError):
        raise ProviderError(f"{provider.name}: unexpected response format") from None
    return Completion(str(content or ""), provider.name, provider.model, finish)
