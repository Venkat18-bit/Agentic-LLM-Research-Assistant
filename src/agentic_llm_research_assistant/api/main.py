"""Local, single-process PDF QA API; launch on loopback with one worker."""

from __future__ import annotations

import tempfile
import os
import hashlib
from contextvars import ContextVar
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from agentic_llm_research_assistant.models.runtime import ModelCache, use_model_cache
from agentic_llm_research_assistant.models.timing import finish_upload, request_timing
from agentic_llm_research_assistant.api.document_cache import DocumentCache

from agentic_llm_research_assistant.rag.pdf_loader import PDFLoadError

if TYPE_CHECKING:
    from agentic_llm_research_assistant.agents.pdf_workflow import WorkflowResult

MAX_PDF_BYTES: int = 10 * 1024 * 1024
_inference_lock = Lock()
_model_cache = ModelCache()
_document_cache = DocumentCache()
_uploaded_identity: ContextVar[tuple[str, str] | None] = ContextVar(
    "uploaded_identity", default=None
)

class TimingMiddleware:
    """Measure /ask through response completion without reading/logging content."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (scope["type"] == "http" and scope["path"] == "/ask"
                and os.environ.get("PDF_QA_TIMING") == "1"):
            with request_timing():
                await self.app(scope, receive, send)
        else:
            await self.app(scope, receive, send)


app = FastAPI(title="Local PDF Research Assistant", version="0.1.0")
app.add_middleware(TimingMiddleware)


class Citation(BaseModel):
    """Validated source reference; filename is the original upload basename."""

    source_id: str
    filename: str
    page_number: int
    chunk_number: int


class AskResponse(BaseModel):
    """QA outcome, distinct from unexpected model or service errors."""

    status: Literal["answered", "insufficient_evidence"]
    answer: str
    citations: list[Citation]
    fallback_used: bool


def run_pdf_workflow(path: Path, question: str) -> WorkflowResult:
    """Import the real local graph only when a validated upload needs QA."""
    from agentic_llm_research_assistant.agents.pdf_workflow import run_pdf_workflow as run

    with use_model_cache(_model_cache):
        key = _uploaded_identity.get()
        if os.environ.get("PDF_QA_DOCUMENT_CACHE") == "1" and key is not None:
            from agentic_llm_research_assistant.rag.prepared_document import prepare_document

            prepared = _document_cache.get(key, lambda: prepare_document(path))
            return run(path, question, top_k=5, prepared=prepared)
        return run(path, question, top_k=5)


@app.get("/health")
def health() -> dict[str, str]:
    """Report service liveness without importing or loading ML models."""
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(
    pdf: Annotated[UploadFile, File(description="PDF, at most 10 MiB")],
    question: Annotated[str, Form(description="Nonblank question about the PDF")],
) -> AskResponse:
    """Run blocking disk/PDF/model work in FastAPI's sync endpoint thread pool.

    A nonblocking process-local lock rejects concurrent inference with 409. Use
    one server worker and avoid running a separate GPU CLI job simultaneously.
    """
    try:
        if not question.strip():
            raise HTTPException(422, "Question must contain non-whitespace text.")
        label = (pdf.filename or "uploaded.pdf").replace("\\", "/").rsplit("/", 1)[-1]
        if not label or label in {".", ".."}:
            label = "uploaded.pdf"
        # Generated directory and fixed internal basename; never use client
        # filenames to construct a filesystem path.
        with tempfile.TemporaryDirectory(prefix="pdf-qa-") as directory:
            path = Path(directory) / "upload.pdf"
            size = 0
            header = b""
            digest = hashlib.sha256() if os.environ.get("PDF_QA_DOCUMENT_CACHE") == "1" else None
            with path.open("wb") as destination:
                while block := pdf.file.read(64 * 1024):
                    size += len(block)
                    if size > MAX_PDF_BYTES:
                        raise HTTPException(413, "PDF exceeds the 10 MiB limit.")
                    if len(header) < 1024:
                        header += block[:1024 - len(header)]
                    if digest is not None:
                        digest.update(block)
                    destination.write(block)
            finish_upload(size)
            if size == 0:
                raise HTTPException(422, "PDF upload is empty.")
            if b"%PDF-" not in header:
                raise HTTPException(422, "Upload is not a readable PDF.")
            if not _inference_lock.acquire(blocking=False):
                raise HTTPException(409, "An inference request is already running; try again later.")
            try:
                token = _uploaded_identity.set((digest.hexdigest(), label) if digest else None)
                try:
                    result = run_pdf_workflow(path, question.strip())
                finally:
                    _uploaded_identity.reset(token)
            except PDFLoadError as exc:
                # Do not leak generated temporary paths or document contents.
                raise HTTPException(422, "PDF is unreadable, malformed, or encrypted.") from exc
            except Exception as exc:
                raise HTTPException(500, "Local QA workflow failed; check model cache and runtime.") from exc
            finally:
                _inference_lock.release()
            return AskResponse(
                status="answered" if result.answer.citations else "insufficient_evidence",
                answer=result.answer.text,
                citations=[Citation(
                    source_id=source_id, filename=label,
                    page_number=chunk.page_number, chunk_number=chunk.chunk_number,
                ) for source_id, chunk in result.answer.citations.items()],
                fallback_used=result.fallback_used,
            )
    finally:
        pdf.file.close()
