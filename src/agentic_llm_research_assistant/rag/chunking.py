"""Split extracted pages into overlapping word windows with page provenance."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from agentic_llm_research_assistant.rag.pdf_loader import PDFPageRecord


@dataclass(frozen=True)
class TextChunk:
    """One page-local chunk; page and chunk numbers are both 1-based."""

    source_filename: str
    page_number: int
    chunk_number: int
    text: str


def chunk_pages(
    pages: Iterable[PDFPageRecord],
    chunk_size: int = 200,
    overlap: int = 40,
) -> list[TextChunk]:
    """Return whitespace-split chunks, preserving source page numbers and order.

    Chunk numbers restart at 1 for each page. Whitespace is normalized to single
    spaces, empty pages produce no chunks, and a window reaching the page's end
    is the final window even if some of its words overlap the preceding window.

    Raises:
        ValueError: Chunk size is not positive or overlap is outside [0, size).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least zero and smaller than chunk_size")

    chunks: list[TextChunk] = []
    step = chunk_size - overlap
    for page in pages:
        words = page.text.split()
        for chunk_number, start in enumerate(range(0, len(words), step), start=1):
            end = min(start + chunk_size, len(words))
            chunks.append(
                TextChunk(
                    source_filename=page.source_filename,
                    page_number=page.page_number,
                    chunk_number=chunk_number,
                    text=" ".join(words[start:end]),
                )
            )
            if end == len(words):
                break
    return chunks
