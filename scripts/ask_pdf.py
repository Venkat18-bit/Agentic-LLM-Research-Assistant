"""Answer a local PDF question from retrieved passages with source citations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agentic_llm_research_assistant.rag.question_answering import PDFAnswer


def _print_answer(result: PDFAnswer) -> None:
    """Keep answer and source rendering identical in both execution modes."""
    print(result.text)
    if result.citations:
        print("\nSources:")
        for source_id, chunk in result.citations.items():
            print(f"[{source_id}] {chunk.source_filename} | PDF page {chunk.page_number} "
                  f"| Chunk {chunk.chunk_number}")


def main() -> int:
    """Retrieve evidence, validate generated source IDs, and print their mapping."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, type=Path, help="Local PDF path.")
    parser.add_argument("--question", required=True, help="Question about the PDF.")
    parser.add_argument("--method", choices=("bm25", "semantic", "hybrid", "hybrid_reranked"),
                        default="hybrid", help="Retrieval method (default: hybrid); ignored with --workflow.")
    parser.add_argument(
        "--workflow", action="store_true",
        help="Use LangGraph: hybrid_reranked then one semantic fallback; overrides --method.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Evidence chunks (default: 5).")
    parser.add_argument(
        "--debug", action="store_true",
        help="Print rejected model continuation to stderr on citation failure.",
    )
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top-k must be positive")
    if not args.question.strip():
        parser.error("--question must contain non-whitespace text")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    try:
        if args.workflow:
            from agentic_llm_research_assistant.agents.pdf_workflow import run_pdf_workflow

            workflow = run_pdf_workflow(args.pdf, args.question, top_k=args.top_k)
            if args.debug:
                print("Retrieval methods: " + " -> ".join(workflow.methods), file=sys.stderr)
                print(f"Fallback used: {'yes' if workflow.fallback_used else 'no'}",
                      file=sys.stderr)
                for raw in workflow.rejected_outputs:
                    print("--- Rejected model output (unvalidated) ---", file=sys.stderr)
                    print(raw, file=sys.stderr)
                    print("--- End rejected model output ---", file=sys.stderr)
            _print_answer(workflow.answer)
            return 0
        if args.method == "hybrid_reranked":
            from agentic_llm_research_assistant.rag.hybrid_reranked_retriever import (
                search_chunks,
            )
        elif args.method == "hybrid":
            from agentic_llm_research_assistant.rag.hybrid_retriever import search_chunks
        elif args.method == "semantic":
            from agentic_llm_research_assistant.rag.semantic_retriever import search_chunks
        else:
            from agentic_llm_research_assistant.rag.bm25_retriever import search_chunks
        from agentic_llm_research_assistant.rag.chunking import chunk_pages
        from agentic_llm_research_assistant.rag.pdf_loader import load_pdf_pages
        from agentic_llm_research_assistant.rag.question_answering import (
            CitationError,
            answer_from_chunks,
        )

        hits = search_chunks(
            chunk_pages(load_pdf_pages(args.pdf)), args.question, top_k=args.top_k
        )
        try:
            result = answer_from_chunks(args.question, [hit.chunk for hit in hits])
        except CitationError as exc:
            if args.debug and exc.rejected_output is not None:
                print("--- Rejected model output (unvalidated) ---", file=sys.stderr)
                print(exc.rejected_output, file=sys.stderr)
                print("--- End rejected model output ---", file=sys.stderr)
            raise
    except Exception as exc:
        print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    # Never display an unvalidated generated answer.
    _print_answer(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
