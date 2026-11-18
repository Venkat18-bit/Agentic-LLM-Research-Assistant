"""CPU MiniLM embeddings and in-memory FAISS cosine similarity search."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import faiss
import numpy as np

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


def _load_model() -> SentenceTransformer:
    """Load CPU MiniLM only when a nonempty semantic search requires it."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        MODEL_ID, device="cpu", cache_folder=str(CACHE_DIR), trust_remote_code=False
    )


class SemanticIndex:
    """Reusable CPU MiniLM/FAISS index; cached-only loading for benchmarks."""

    def __init__(self, chunks: Iterable[TextChunk]) -> None:
        self.chunks = list(chunks)
        self.model: SentenceTransformer | None = None
        self.index: faiss.IndexFlatIP | None = None
        if not self.chunks:
            return
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            MODEL_ID, device="cpu", cache_folder=str(CACHE_DIR),
            trust_remote_code=False, local_files_only=True,
        )
        vectors = self._encode([chunk.text for chunk in self.chunks])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def _encode(self, texts: list[str]) -> np.ndarray:
        assert self.model is not None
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
        scores, indices = self.index.search(
            self._encode([query]), min(top_k, len(self.chunks))
        )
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
    vectors = np.array(
        model.encode(
            [chunk.text for chunk in original_chunks] + [query],
            device="cpu",
            convert_to_numpy=True,
            normalize_embeddings=True,
            precision="float32",
            show_progress_bar=False,
        ),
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
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors[:-1])
    scores, indices = index.search(vectors[-1:], min(top_k, len(original_chunks)))
    return [
        SemanticResult(chunk=original_chunks[int(i)], score=float(score))
        for score, i in zip(scores[0], indices[0])
    ]
