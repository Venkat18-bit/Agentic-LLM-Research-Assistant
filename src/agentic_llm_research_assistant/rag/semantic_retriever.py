"""CPU MiniLM embeddings and in-memory FAISS cosine similarity search."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import faiss
import numpy as np

from agentic_llm_research_assistant.models.runtime import get_model
from agentic_llm_research_assistant.models.timing import span

from agentic_llm_research_assistant.rag.chunking import TextChunk

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

MODEL_ID: str = "sentence-transformers/all-MiniLM-L6-v2"
CACHE_DIR: Path = Path(__file__).resolve().parents[3] / "hf_cache"


@dataclass(frozen=True)
class SemanticResult:
    """An original chunk and its cosine similarity to the query."""

    chunk: TextChunk
    score: float


def _create_model(local_files_only: bool = False) -> SentenceTransformer:
    """Construct CPU MiniLM with the caller's existing cache policy."""
    from sentence_transformers import SentenceTransformer

    kwargs = {"local_files_only": True} if local_files_only else {}
    return SentenceTransformer(
        MODEL_ID, device="cpu", cache_folder=str(CACHE_DIR), trust_remote_code=False,
        **kwargs,
    )


def _load_model(local_files_only: bool = False) -> SentenceTransformer:
    """Reuse the active API MiniLM across primary and fallback retrieval."""
    return get_model("minilm", lambda: _create_model(local_files_only))


class SemanticIndex:
    """Reusable CPU MiniLM/FAISS index; cached-only loading for benchmarks."""

    def __init__(self, chunks: Iterable[TextChunk]) -> None:
        self.chunks = list(chunks)
        self.model: SentenceTransformer | None = None
        self.index: faiss.IndexFlatIP | None = None
        if not self.chunks:
            return
        self.model = _load_model(local_files_only=True)
        vectors = self._encode([chunk.text for chunk in self.chunks])
        with span("retrieval_fusion", count=len(self.chunks)):
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)

    def _encode(self, texts: list[str], *, query: bool = False) -> np.ndarray:
        assert self.model is not None
        with span("query_embedding" if query else "document_embedding", count=len(texts)):
            vectors = np.array(self.model.encode(
                texts, device="cpu", convert_to_numpy=True, normalize_embeddings=True,
                precision="float32", show_progress_bar=False,
            ), dtype=np.float32, order="C", copy=True)
        if (vectors.ndim != 2 or vectors.shape[0] != len(texts)
                or vectors.shape[1] == 0 or not np.isfinite(vectors).all()
                or np.any(np.linalg.norm(vectors, axis=1) == 0)):
            raise ValueError("Embeddings must be finite, nonzero vectors, one per input")
        faiss.normalize_L2(vectors)
        return vectors

    def search(self, query: str, top_k: int = 5) -> list[SemanticResult]:
        """Encode only the query and search the already-built FAISS index."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not query.strip() or self.index is None:
            return []
        vector = self._encode([query], query=True)
        with span("retrieval_fusion", count=len(self.chunks)):
            scores, indices = self.index.search(vector, min(top_k, len(self.chunks)))
        return [SemanticResult(self.chunks[int(i)], float(score))
                for score, i in zip(scores[0], indices[0])]


def search_chunks(
    chunks: Iterable[TextChunk], query: str, top_k: int = 5
) -> list[SemanticResult]:
    """Encode normalized float32 vectors and rank using FAISS IndexFlatIP.

    Empty corpora and whitespace-only queries return before loading MiniLM.
    Results retain the original chunk objects. No lexical overlap is required.
    Indexes and vectors are rebuilt per call and are never persisted.

    Raises:
        ValueError: top_k is nonpositive or embeddings are invalid.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not query.strip():
        return []
    original_chunks = list(chunks)
    if not original_chunks:
        return []

    model = _load_model()
    with span("document_embedding", count=len(original_chunks)):
        documents = model.encode(
            [chunk.text for chunk in original_chunks],
            device="cpu",
            convert_to_numpy=True,
            normalize_embeddings=True,
            precision="float32",
            show_progress_bar=False,
        )
    with span("query_embedding"):
        query_vector = model.encode(
            [query], device="cpu", convert_to_numpy=True,
            normalize_embeddings=True, precision="float32", show_progress_bar=False,
        )
    vectors = np.array(
        np.concatenate([documents, query_vector], axis=0),
        dtype=np.float32,
        order="C",
        copy=True,
    )
    if (
        vectors.ndim != 2
        or vectors.shape[0] != len(original_chunks) + 1
        or vectors.shape[1] == 0
        or not np.isfinite(vectors).all()
        or np.any(np.linalg.norm(vectors, axis=1) == 0)
    ):
        raise ValueError("Embeddings must be finite, nonzero vectors, one per input")
    # Ensure unit length after float32 conversion before inner-product search.
    faiss.normalize_L2(vectors)
    with span("retrieval_fusion", count=len(original_chunks)):
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors[:-1])
        scores, indices = index.search(vectors[-1:], min(top_k, len(original_chunks)))
    return [
        SemanticResult(chunk=original_chunks[int(i)], score=float(score))
        for score, i in zip(scores[0], indices[0])
    ]
