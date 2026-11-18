"""Inspect extracted PDF pages without OCR, retrieval, or model inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    """Print a local PDF's text-page count and at most three short previews."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, type=Path, help="Local PDF path.")
    parser.add_argument(
        "--chunks", action="store_true", help="Preview page-local word chunks."
    )
    args = parser.parse_args()

    # Support direct execution from the checkout without an editable install.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    try:
        from agentic_llm_research_assistant.rag.chunking import chunk_pages
        from agentic_llm_research_assistant.rag.pdf_loader import (
            PDFLoadError,
            load_pdf_pages,
        )
    except ImportError as exc:
        print(f"Error: PDF loader dependency unavailable: {exc}", file=sys.stderr)
        print("Install pypdf using the README instructions.", file=sys.stderr)
        return 1

    try:
        records = load_pdf_pages(args.pdf)
    except PDFLoadError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Filename: {args.pdf.name}")
    print(f"Pages with extractable text: {len(records)}")
    if not records:
        print("No extractable text found. Scanned PDFs may require OCR.")
    if args.chunks:
        chunks = chunk_pages(records)
        print(f"Total chunks: {len(chunks)}")
        for chunk in chunks[:3]:
            suffix = "..." if len(chunk.text) > 240 else ""
            print(
                f"Source: {chunk.source_filename} | PDF page {chunk.page_number} | "
                f"Chunk {chunk.chunk_number}: {chunk.text[:240]}{suffix}"
            )
        return 0
    for record in records[:3]:
        preview = " ".join(record.text.split())
        suffix = "..." if len(preview) > 240 else ""
        print(f"PDF page {record.page_number}: {preview[:240]}{suffix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
