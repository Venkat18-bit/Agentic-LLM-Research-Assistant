"""One-entry process memory cache; no filesystem persistence or model imports."""

from __future__ import annotations

from typing import Callable, TypeVar, cast

from agentic_llm_research_assistant.models.timing import span

T = TypeVar("T")


class DocumentCache:
    """Access only under the API inference lock; publish successful preparation."""

    def __init__(self) -> None:
        self._key: tuple[str, str] | None = None
        self._document: object | None = None

    def get(self, key: tuple[str, str], prepare: Callable[[], T]) -> T:
        if self._key == key:
            with span("document_cache_hit"):
                return cast(T, self._document)
        with span("document_cache_miss"):
            pass
        document = prepare()
        self._key, self._document = key, document
        return document
