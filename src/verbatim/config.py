"""Configuration from environment variables.

VERBATIM_PROVIDERS       comma separated chain, tried in order (default "ollama")
VERBATIM_<NAME>_MODEL    model of a provider, required for the online providers
<NAME>_API_KEY           key of an online provider
VERBATIM_OLLAMA_URL      base URL of a local Ollama server
"""

from collections.abc import Mapping
from typing import Any

from verbatim.llm.client import Provider

ONLINE_URLS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "groq": "https://api.groq.com/openai/v1",
    "mistral": "https://api.mistral.ai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}
OLLAMA_URL = "http://localhost:11434/v1"
OLLAMA_MODEL = "qwen3.5:4b"
# The local model thinks at length by default, and its presence penalty of 1.5 discourages
# repeating words, which works against quoting verbatim.
OLLAMA_EXTRA: Mapping[str, Any] = {"reasoning_effort": "none", "presence_penalty": 0}


class ConfigError(ValueError):
    pass


def _provider(name: str, env: Mapping[str, str]) -> Provider:
    model = env.get(f"VERBATIM_{name.upper()}_MODEL")
    if name == "ollama":
        url = env.get("VERBATIM_OLLAMA_URL", OLLAMA_URL)
        return Provider(name, url, model or OLLAMA_MODEL, extra=OLLAMA_EXTRA)
    if name not in ONLINE_URLS:
        known = ", ".join(["ollama", *ONLINE_URLS])
        raise ConfigError(f"unknown provider {name!r}, known are {known}")
    key = env.get(f"{name.upper()}_API_KEY")
    if not model or not key:
        raise ConfigError(f"{name} needs VERBATIM_{name.upper()}_MODEL and {name.upper()}_API_KEY")
    return Provider(name, ONLINE_URLS[name], model, api_key=key)


def load_providers(env: Mapping[str, str]) -> list[Provider]:
    names = [n.strip() for n in env.get("VERBATIM_PROVIDERS", "ollama").split(",") if n.strip()]
    if not names:
        raise ConfigError("VERBATIM_PROVIDERS names no provider")
    return [_provider(name, env) for name in names]
