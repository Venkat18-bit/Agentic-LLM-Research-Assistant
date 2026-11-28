"""Memory-only localhost API client; never log request or response content."""

from __future__ import annotations

import os
from collections.abc import MutableMapping
from typing import Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

DEFAULT_API_URL = "http://127.0.0.1:8000"
MAX_PDF_BYTES = 10 * 1024 * 1024


class FrontendError(ValueError):
    """Safe, user-facing validation or service error without private values."""


def validate_api_url(value: str) -> str:
    """Allow loopback, or the exact Compose service name with explicit opt-in."""
    hosts = {"127.0.0.1", "localhost", "::1"}
    if os.environ.get("PDF_QA_ALLOW_DOCKER_BACKEND") == "1":
        hosts.add("backend")
    try:
        url = urlsplit(value)
        port = url.port
        valid = (
            url.scheme == "http" and url.hostname in hosts
            and not url.username and not url.password and not url.query
            and not url.fragment and url.path in {"", "/"}
            and (port is None or 1 <= port <= 65535)
        )
    except ValueError:
        valid = False
    if not valid:
        raise FrontendError("API URL must be an allowed local HTTP origin.")
    return value.rstrip("/")


class Source(BaseModel):
    """Citation fields accepted from the existing backend schema."""

    model_config = ConfigDict(strict=True, extra="forbid")
    source_id: str = Field(pattern=r"^S[1-9][0-9]*$")
    filename: str = Field(min_length=1)
    page_number: int = Field(gt=0)
    chunk_number: int = Field(gt=0)

    @model_validator(mode="after")
    def basename_only(self) -> Source:
        if any(char in self.filename for char in ("/", "\\", "\r", "\n", "\x00")):
            raise ValueError("Expected a filename label")
        return self


class Answer(BaseModel):
    """Strictly validate the API contract before displaying a response."""

    model_config = ConfigDict(strict=True, extra="forbid")
    status: Literal["answered", "insufficient_evidence"]
    answer: str = Field(min_length=1)
    citations: list[Source]
    fallback_used: bool

    @model_validator(mode="after")
    def consistent(self) -> Answer:
        if not self.answer.strip() or (self.status == "answered") != bool(self.citations):
            raise ValueError("Inconsistent answer status")
        ids = [source.source_id for source in self.citations]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate source IDs")
        return self


def validate_pdf(filename: str, data: bytes) -> str:
    """Validate without parsing or persisting; backend handles PDF readability."""
    if len(data) > MAX_PDF_BYTES:
        raise FrontendError("PDF exceeds the 10 MiB limit. Choose a smaller file.")
    if not data:
        raise FrontendError("The PDF is empty. Choose a nonempty PDF.")
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    if not name.lower().endswith(".pdf") or b"%PDF-" not in data[:1024]:
        raise FrontendError("Choose a readable PDF file.")
    return name


def remember_upload(
    state: MutableMapping, filename: str | None, data: bytes | None,
) -> None:
    """Keep one upload per Streamlit session; clear stale output on replacement."""
    state["result"] = None
    state["pdf"] = None
    if filename is not None and data is not None:
        state["pdf"] = (validate_pdf(filename, data), data)


def ask_pdf(
    upload: tuple[str, bytes] | None, question: str,
    api_url: str = DEFAULT_API_URL,
) -> Answer:
    """Send multipart bytes once; suppress private server/transport error details."""
    if upload is None:
        raise FrontendError("Upload a PDF before asking a question.")
    if not question.strip():
        raise FrontendError("Enter a nonblank question.")
    filename, data = upload
    filename = validate_pdf(filename, data)
    origin = validate_api_url(api_url)
    try:
        # No proxy/environment credentials, redirects, retries, or file writes.
        with httpx.Client(
            trust_env=False, follow_redirects=False,
            timeout=httpx.Timeout(180.0, connect=3.0, write=30.0, pool=3.0),
        ) as client:
            response = client.post(
                origin + "/ask", data={"question": question.strip()},
                files={"pdf": (filename, data, "application/pdf")},
            )
    except httpx.TimeoutException:
        raise FrontendError(
            "The request timed out. The API may still be processing; wait before retrying."
        ) from None
    except httpx.RequestError:
        raise FrontendError("API server unavailable. Start the local FastAPI server and retry.") from None
    errors = {
        409: "The API is busy with another question. Wait and try again.",
        413: "PDF exceeds the API's 10 MiB upload limit.",
        422: "The API could not read the PDF or accept the question. Check both inputs.",
    }
    if response.status_code in errors:
        raise FrontendError(errors[response.status_code])
    if response.status_code >= 500:
        raise FrontendError("The local QA service failed. Check its runtime and model cache.")
    if response.status_code != 200:
        raise FrontendError("Invalid API response. Check the local API configuration.")
    try:
        return Answer.model_validate(response.json())
    except (ValueError, ValidationError):
        raise FrontendError("Invalid API response: expected a valid answer and citation schema.") from None
