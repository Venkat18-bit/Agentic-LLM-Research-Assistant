"""Opt-in process model reuse without retaining request data or importing ML."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from threading import Lock
from typing import Callable, Iterator, TypeVar, cast

from agentic_llm_research_assistant.models.timing import span

T = TypeVar("T")


class ModelCache:
    """Hold model instances only; failed loads are not cached."""

    def __init__(self) -> None:
        self._models: dict[str, object] = {}
        self._configurations: dict[str, object] = {}
        self._lock = Lock()

    def get(self, key: str, loader: Callable[[], T], *, configuration: object = None) -> T:
        """Load a model once, with thread-safe publication after success."""
        with self._lock:
            if key in self._models and self._configurations[key] != configuration:
                raise RuntimeError("Cached model configuration mismatch; use a fresh process.")
            if key not in self._models:
                stage = {"minilm": "model_load_minilm",
                         "cross_encoder": "model_load_cross_encoder",
                         "qwen": "model_load_qwen"}.get(key)
                with span(stage) if stage is not None else nullcontext():
                    self._models[key] = loader()
                    self._configurations[key] = configuration
            return cast(T, self._models[key])


_active_cache: ContextVar[ModelCache | None] = ContextVar("model_cache", default=None)


def get_model(key: str, loader: Callable[[], T], *, configuration: object = None) -> T:
    """Use the API cache when active; keep CLI loading behavior unchanged."""
    cache = _active_cache.get()
    return loader() if cache is None else cache.get(key, loader, configuration=configuration)


@contextmanager
def use_model_cache(cache: ModelCache) -> Iterator[None]:
    """Scope model reuse to an invocation; LangGraph propagates this context."""
    token = _active_cache.set(cache)
    try:
        yield
    finally:
        _active_cache.reset(token)
