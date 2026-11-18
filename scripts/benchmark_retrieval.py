"""Compare BM25, semantic, and hybrid top-five retrieval against evidence labels."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    """Load one corpus and reuse both indexes for every benchmark question."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, type=Path, help="Local labeled PDF.")
    parser.add_argument("--questions", required=True, type=Path, help="Question JSON file.")
    parser.add_argument(
        "--rerank", action="store_true",
        help="Also evaluate CPU cross-encoder reranking of 20 hybrid candidates.",
    )
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    try:
        from agentic_llm_research_assistant.evaluation.retrieval import (
            first_supporting_rank, load_questions, summarize,
        )
        from agentic_llm_research_assistant.rag.bm25_retriever import BM25Index
        from agentic_llm_research_assistant.rag.chunking import chunk_pages
        from agentic_llm_research_assistant.rag.hybrid_retriever import fuse_rankings
        from agentic_llm_research_assistant.rag.pdf_loader import load_pdf_pages
        from agentic_llm_research_assistant.rag.semantic_retriever import SemanticIndex

        questions = load_questions(args.questions)
        chunks = chunk_pages(load_pdf_pages(args.pdf))
        available = {(chunk.page_number, chunk.chunk_number) for chunk in chunks}
        for case in questions:
            if not case.evidence <= available:
                raise ValueError(f"Evidence locations absent from PDF: {case.evidence - available}")
        bm25, semantic = BM25Index(chunks), SemanticIndex(chunks)
        ranks: dict[str, list[int | None]] = {name: [] for name in ["bm25", "semantic", "hybrid"]}
        reranker = None
        if args.rerank:
            from agentic_llm_research_assistant.rag.reranking import CrossEncoderReranker
            from agentic_llm_research_assistant.rag.hybrid_reranked_retriever import (
                rerank_hybrid,
            )

            reranker = CrossEncoderReranker()
            ranks["hybrid_reranked"] = []
        for number, case in enumerate(questions, start=1):
            # Hybrid top_k=5 requires max(20, 5)=20 candidates per retriever.
            bm25_hits = bm25.search(case.question, top_k=20)
            semantic_hits = semantic.search(case.question, top_k=20)
            reranked = None
            if reranker is not None:
                reranked = rerank_hybrid(
                    chunks, case.question, bm25_hits, semantic_hits, reranker, top_k=5
                )
                fused = reranked.candidates
            else:
                fused = fuse_rankings(chunks, bm25_hits, semantic_hits, top_k=5)
            rankings = {
                "bm25": bm25_hits[:5],
                "semantic": semantic_hits[:5],
                "hybrid": fused[:5],
            }
            print(f"\nQuestion {number}: {case.question}")
            if reranker is not None:
                candidate_hit = any(
                    (hit.chunk.page_number, hit.chunk.chunk_number) in case.evidence
                    for hit in fused
                )
                print("  Accepted evidence in fused top 20 before reranking: "
                      + ("yes" if candidate_hit else "no (candidate miss)"))
                assert reranked is not None
                rankings["hybrid_reranked"] = reranked.hits
            for method, hits in rankings.items():
                rank = first_supporting_rank((hit.chunk for hit in hits), case.evidence)
                ranks[method].append(rank)
                print(f"  {method}: {rank if rank is not None else 'miss'}")
        print("\nMethod     Hit@5    MRR@5")
        for method, method_ranks in ranks.items():
            hit_rate, mrr = summarize(method_ranks)
            print(f"{method:<10} {hit_rate:.4f}   {mrr:.4f}")
    except Exception as exc:
        print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
