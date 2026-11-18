"""Opt-in request timing with fixed labels and numeric data only."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter
from typing import Iterator, Literal

Stage = Literal[
    "pdf_parse_chunk", "document_embedding", "query_embedding", "retrieval_fusion",
    "cross_encoder_reranking", "qwen_generation", "model_load_minilm",
    "model_load_cross_encoder", "model_load_qwen",
    "document_cache_hit", "document_cache_miss",
]


@dataclass
class RequestTimings:
    """Retain numbers only, never request content or paths."""

    started: float = field(default_factory=perf_counter)
    upload_finished: bool = False
    events: list[tuple[str, int, float, int]] = field(default_factory=list)


_request: ContextVar[RequestTimings | None] = ContextVar("qa_timings", default=None)
_attempt: ContextVar[int] = ContextVar("qa_timing_attempt", default=0)
_logger = logging.getLogger("uvicorn.error")


@contextmanager
def attempt(number: int) -> Iterator[None]:
    """Label retrieval and generation spans with a bounded workflow attempt."""
    token = _attempt.set(number)
    try:
        yield
    finally:
        _attempt.reset(token)


@contextmanager
def span(stage: Stage, count: int = 1) -> Iterator[None]:
    """Measure a stage only while an API timing request is active."""
    recorder = _request.get()
    if recorder is None:
        yield
        return
    started = perf_counter()
    try:
        yield
    finally:
        recorder.events.append((stage, _attempt.get(), perf_counter() - started, count))


def finish_upload(byte_count: int = 0) -> None:
    """Include multipart parsing and copying in upload elapsed time."""
    recorder = _request.get()
    if recorder is not None and not recorder.upload_finished:
        recorder.events.append(("upload_handling", 0,
                                perf_counter() - recorder.started, byte_count))
        recorder.upload_finished = True


@contextmanager
def request_timing() -> Iterator[None]:
    """Collect stage events and log durations/counts even when a request fails."""
    recorder = RequestTimings()
    token = _request.set(recorder)
    try:
        yield
    finally:
        finish_upload()
        recorder.events.append(("total_ask", 0, perf_counter() - recorder.started, 1))
        _request.reset(token)
        for stage, number, seconds, count in recorder.events:
            _logger.info(
                "pdf_qa_timing stage=%s attempt=%d duration_seconds=%.6f count=%d",
                stage, number, seconds, count,
            )
