"""Search PDF chunks with BM25, CPU semantic retrieval, or hybrid RRF."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    """Load, chunk, and rank a local PDF, printing source metadata for each hit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, type=Path, help="Local PDF path.")
    parser.add_argument("--query", required=True, help="Keyword search query.")
    parser.add_argument("--top-k", type=int, default=5, help="Maximum hits (default: 5).")
    parser.add_argument(
        "--method", choices=("bm25", "semantic", "hybrid"), default="bm25",
        help="Search method (default: bm25).",
    )
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top-k must be positive")

    # Match the checkout import convention used by inspect_pdf.py.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    try:
        if args.method == "hybrid":
            from agentic_llm_research_assistant.rag.hybrid_retriever import search_chunks
        elif args.method == "semantic":
            from agentic_llm_research_assistant.rag.semantic_retriever import search_chunks
        else:
            from agentic_llm_research_assistant.rag.bm25_retriever import search_chunks
        from agentic_llm_research_assistant.rag.chunking import chunk_pages
        from agentic_llm_research_assistant.rag.pdf_loader import (
            load_pdf_pages,
        )
    except ImportError as exc:
        print(f"Error: Search dependency unavailable: {exc}", file=sys.stderr)
        return 1

    try:
        hits = search_chunks(
            chunk_pages(load_pdf_pages(args.pdf)), args.query, top_k=args.top_k
        )
    except Exception as exc:
        print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if not hits:
        if args.method == "bm25":
            print("No matches found: no chunk shares a keyword with the query.")
        else:
            print("No matches found: the query is blank or the PDF has no text chunks.")
    score_label = {
        "bm25": "Score", "semantic": "Cosine similarity", "hybrid": "RRF score"
    }[args.method]
    for rank, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        preview = " ".join(chunk.text.split())
        suffix = "..." if len(preview) > 240 else ""
        print(
            f"Rank {rank} | {score_label}: {hit.score:.6f} | "
            f"Source: {chunk.source_filename} | "
            f"PDF page {chunk.page_number} | Chunk {chunk.chunk_number}"
        )
        print(f"  {preview[:240]}{suffix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
