"""Opt-in QA stage outcomes; never accept free-form content for logging."""

from __future__ import annotations

import logging
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

_context: ContextVar[tuple[str, int] | None] = ContextVar("qa_trace", default=None)
_logger = logging.getLogger("uvicorn.error")
_OUTCOMES = {
    "retrieval": {"started", "empty", "evidence"},
    "selection": {"selected", "none", "invalid"},
    "selection_fallback": {"selected", "none"},
    "shortlist": {"counts", "eligible"},
    "drafting": {"answer", "abstained"},
    "citation": {"passed", "failed"},
    "support": {"SUPPORTED", "UNSUPPORTED", "UNCERTAIN"},
    "fallback": {"yes", "no"},
}


@contextmanager
def trace_attempt(method: str, number: int) -> Iterator[None]:
    """Enable only for the two known workflow methods; reset even on errors."""
    active = (os.environ.get("PDF_QA_TRACE") == "1"
              and method in {"hybrid_reranked", "semantic"} and number in {1, 2})
    token = _context.set((method, number) if active else None)
    try:
        yield
    finally:
        _context.reset(token)


def trace_event(
    stage: str, outcome: str, *, source_id: str | None = None,
    page_number: int | None = None, chunk_number: int | None = None,
    retrieved_count: int | None = None, shortlisted_count: int | None = None,
) -> None:
    """Emit allowlisted labels and validated citation coordinates only.

    Invalid diagnostic fields are silently omitted, without changing QA behavior.
    Raw model output, filenames, prompts, and exceptions never enter log records.
    """
    context = _context.get()
    if context is None or outcome not in _OUTCOMES.get(stage, set()):
        return
    method, number = context
    if stage == "shortlist" and outcome == "counts":
        if (type(retrieved_count) is not int or type(shortlisted_count) is not int
                or not 0 <= shortlisted_count <= retrieved_count):
            return
        _logger.info(
            "pdf_qa_trace method=%s attempt=%d stage=shortlist outcome=counts "
            "retrieved_count=%d shortlisted_count=%d",
            method, number, retrieved_count, shortlisted_count,
        )
    elif ((stage in {"selection", "selection_fallback"} and outcome == "selected")
          or (stage == "shortlist" and outcome == "eligible")):
        if (not isinstance(source_id, str) or not re.fullmatch(r"S[1-9][0-9]*", source_id)
                or type(page_number) is not int or page_number <= 0
                or type(chunk_number) is not int or chunk_number <= 0):
            return
        _logger.info(
            "pdf_qa_trace method=%s attempt=%d stage=%s outcome=%s "
            "source_id=%s page=%d chunk=%d",
            method, number, stage, outcome, source_id, page_number, chunk_number,
        )
    else:
        _logger.info(
            "pdf_qa_trace method=%s attempt=%d stage=%s outcome=%s",
            method, number, stage, outcome,
        )
