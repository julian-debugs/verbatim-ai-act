"""Try the providers in order until one answers."""

from collections.abc import Sequence
from typing import Any

from verbatim.llm import client
from verbatim.llm.cache import DiskCache
from verbatim.llm.client import (
    Completion,
    Messages,
    Provider,
    ProviderError,
    ProviderUnavailableError,
    Transport,
)


class FallbackChain:
    def __init__(
        self,
        providers: Sequence[Provider],
        *,
        cache: DiskCache | None = None,
        transport: Transport | None = None,
    ) -> None:
        self._providers = providers
        self._cache = cache
        self._transport = transport

    def _call(self, provider: Provider, messages: Messages, schema: dict[str, Any]) -> Completion:
        if self._transport is None:
            return client.complete(provider, messages, schema)
        return client.complete(provider, messages, schema, transport=self._transport)

    def complete(self, messages: Messages, schema: dict[str, Any]) -> Completion:
        failures: list[str] = []
        for provider in self._providers:
            if self._cache and (cached := self._cache.get(provider, messages, schema)):
                return cached
            try:
                completion = self._call(provider, messages, schema)
            except ProviderUnavailableError as error:
                failures.append(f"{provider.name}: {error}")
                continue
            # A cut-off answer is not worth replaying.
            if self._cache and completion.finish_reason == "stop":
                self._cache.put(provider, messages, schema, completion)
            return completion
        raise ProviderError("no provider answered. " + "; ".join(failures))
