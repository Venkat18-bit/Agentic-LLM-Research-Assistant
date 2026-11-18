"""Reciprocal Rank Fusion of BM25 and semantic chunk rankings."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from agentic_llm_research_assistant.rag import bm25_retriever, semantic_retriever
from agentic_llm_research_assistant.rag.chunking import TextChunk


@dataclass(frozen=True)
class HybridResult:
    """An original chunk paired with its fused reciprocal-rank score."""

    chunk: TextChunk
    score: float


def search_chunks(
    chunks: Iterable[TextChunk], query: str, top_k: int = 5
) -> list[HybridResult]:
    """Fuse up to max(20, top_k) candidates per retriever with RRF constant 60.

    Each list contributes 1 / (60 + rank), using 1-based ranks, at most once per
    citation key. Missing chunks contribute zero. Raw retriever scores are unused.
    Ties follow PDF page and page-local chunk order for the single-PDF corpus.
    Original corpus records are retained, deduplicated by filename/page/chunk.
    Blank queries and empty corpora return before either retriever is invoked.

    Raises:
        ValueError: top_k is nonpositive.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not query.strip():
        return []

    originals: dict[tuple[str, int, int], TextChunk] = {}
    for chunk in chunks:
        key = (chunk.source_filename, chunk.page_number, chunk.chunk_number)
        originals.setdefault(key, chunk)
    if not originals:
        return []

    corpus = list(originals.values())
    candidate_count = max(20, top_k)
    rankings = (
        bm25_retriever.search_chunks(corpus, query, top_k=candidate_count),
        semantic_retriever.search_chunks(corpus, query, top_k=candidate_count),
    )
    return fuse_rankings(corpus, rankings[0], rankings[1], top_k=top_k)


def fuse_rankings(
    chunks: Iterable[TextChunk],
    bm25_hits: Iterable[bm25_retriever.BM25Result],
    semantic_hits: Iterable[semantic_retriever.SemanticResult],
    top_k: int = 5,
) -> list[HybridResult]:
    """Apply the shared RRF rules to precomputed rankings without retrieval."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    originals: dict[tuple[str, int, int], TextChunk] = {}
    for chunk in chunks:
        originals.setdefault(
            (chunk.source_filename, chunk.page_number, chunk.chunk_number), chunk
        )
    rankings = (bm25_hits, semantic_hits)
    scores: dict[tuple[str, int, int], float] = {}
    for ranking in rankings:
        seen: set[tuple[str, int, int]] = set()
        for rank, hit in enumerate(ranking, start=1):
            chunk = hit.chunk
            key = (chunk.source_filename, chunk.page_number, chunk.chunk_number)
            if key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)

    ordered = sorted(scores, key=lambda key: (-scores[key], key[1], key[2]))
    return [HybridResult(originals[key], scores[key]) for key in ordered[:top_k]]
