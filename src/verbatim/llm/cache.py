"""Answers on disk, keyed by provider, model, prompt and parameters.

A repeated run costs nothing and gives the same answers, also without the provider. The key
is built from the request body, which never contains the API key.
"""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from verbatim.llm.client import Completion, Messages, Provider, request_body


class DiskCache:
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def _path(self, provider: Provider, messages: Messages, schema: dict[str, Any]) -> Path:
        key = {"provider": provider.name, "body": request_body(provider, messages, schema)}
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        return self._directory / f"{digest}.json"

    def get(
        self, provider: Provider, messages: Messages, schema: dict[str, Any]
    ) -> Completion | None:
        path = self._path(provider, messages, schema)
        if not path.exists():
            return None
        return Completion(**json.loads(path.read_text(encoding="utf-8")))

    def put(
        self,
        provider: Provider,
        messages: Messages,
        schema: dict[str, Any],
        completion: Completion,
    ) -> None:
        path = self._path(provider, messages, schema)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(asdict(completion), ensure_ascii=False, indent=1)
        path.write_text(text + "\n", encoding="utf-8")
