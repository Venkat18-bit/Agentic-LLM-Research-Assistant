"""Question-independent PDF preparation reusable by the opt-in API cache."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from agentic_llm_research_assistant.models.timing import span
from agentic_llm_research_assistant.rag.bm25_retriever import BM25Index
from agentic_llm_research_assistant.rag.chunking import TextChunk, chunk_pages
from agentic_llm_research_assistant.rag.hybrid_reranked_retriever import rerank_hybrid
from agentic_llm_research_assistant.rag.pdf_loader import load_pdf_pages
from agentic_llm_research_assistant.rag.reranking import CrossEncoderReranker, RerankedResult
from agentic_llm_research_assistant.rag.semantic_retriever import SemanticIndex


@dataclass
class PreparedDocument:
    """Chunks and indexes only: never cache questions, rankings, or answers."""

    chunks: list[TextChunk]
    bm25: BM25Index
    semantic: SemanticIndex

    def search_reranked(self, question: str, top_k: int) -> list[RerankedResult]:
        with span("retrieval_fusion", count=len(self.chunks)):
            bm25_hits = self.bm25.search(question, top_k=20)
        semantic_hits = self.semantic.search(question, top_k=20)
        return rerank_hybrid(
            self.chunks, question, bm25_hits, semantic_hits,
            CrossEncoderReranker(), top_k=top_k,
        ).hits


def prepare_document(path: str | Path) -> PreparedDocument:
    """Parse/chunk and build both indexes once, without retaining the file path."""
    with span("pdf_parse_chunk"):
        chunks = chunk_pages(load_pdf_pages(path))
    with span("retrieval_fusion", count=len(chunks)):
        bm25 = BM25Index(chunks)
    return PreparedDocument(chunks, bm25, SemanticIndex(chunks))
