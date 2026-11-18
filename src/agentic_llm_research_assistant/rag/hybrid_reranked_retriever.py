"""Shared fused-candidate selection and reranking for benchmarking and PDF QA."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from agentic_llm_research_assistant.models.timing import span

from agentic_llm_research_assistant.rag.bm25_retriever import BM25Index, BM25Result
from agentic_llm_research_assistant.rag.chunking import TextChunk
from agentic_llm_research_assistant.rag.hybrid_retriever import HybridResult, fuse_rankings
from agentic_llm_research_assistant.rag.reranking import CrossEncoderReranker, RerankedResult
from agentic_llm_research_assistant.rag.semantic_retriever import SemanticIndex, SemanticResult


@dataclass(frozen=True)
class RerankedRetrieval:
    """Fused candidates for diagnostics and final reranked evidence."""

    candidates: list[HybridResult]
    hits: list[RerankedResult]


def rerank_hybrid(
    chunks: Iterable[TextChunk], question: str,
    bm25_hits: Iterable[BM25Result], semantic_hits: Iterable[SemanticResult],
    reranker: CrossEncoderReranker, top_k: int = 5,
) -> RerankedRetrieval:
    """Fuse up to 20 candidates, then score and select evidence identically."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    with span("retrieval_fusion"):
        candidates = fuse_rankings(chunks, bm25_hits, semantic_hits, top_k=20)
    return RerankedRetrieval(
        candidates, reranker.rerank(question, candidates, top_k=top_k)
    )


def search_chunks(
    chunks: Iterable[TextChunk], query: str, top_k: int = 5
) -> list[RerankedResult]:
    """Retrieve from cached MiniLM and rerank; empty inputs skip model loading.

    Candidate depth is fixed at 20 per retriever and 20 after fusion, matching
    the benchmark. Requests above 20 return at most those 20 fused candidates.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not query.strip():
        return []
    originals: dict[tuple[str, int, int], TextChunk] = {}
    for chunk in chunks:
        originals.setdefault(
            (chunk.source_filename, chunk.page_number, chunk.chunk_number), chunk
        )
    corpus = list(originals.values())
    if not corpus:
        return []
    with span("retrieval_fusion", count=len(corpus)):
        bm25 = BM25Index(corpus)
    semantic = SemanticIndex(corpus)
    with span("retrieval_fusion", count=len(corpus)):
        bm25_hits = bm25.search(query, top_k=20)
    semantic_hits = semantic.search(query, top_k=20)
    return rerank_hybrid(
        corpus, query, bm25_hits, semantic_hits,
        CrossEncoderReranker(), top_k=top_k,
    ).hits
