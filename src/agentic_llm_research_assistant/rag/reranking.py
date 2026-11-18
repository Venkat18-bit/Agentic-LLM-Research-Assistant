"""Optional CPU cross-encoder reranking for retrieval benchmarks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from agentic_llm_research_assistant.models.runtime import get_model
from agentic_llm_research_assistant.models.timing import span

from agentic_llm_research_assistant.rag.chunking import TextChunk
from agentic_llm_research_assistant.rag.hybrid_retriever import HybridResult

MODEL_ID: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
CACHE_DIR: Path = Path(__file__).resolve().parents[3] / "hf_cache"


class PairScorer(Protocol):
    """Minimal cross-encoder scoring interface for controlled offline tests."""

    def predict(
        self, sentences: list[tuple[str, str]], *, batch_size: int,
        show_progress_bar: bool, convert_to_numpy: bool,
    ) -> Sequence[float]: ...


@dataclass(frozen=True)
class RerankedResult:
    """An original chunk and cross-encoder relevance score (not cosine or RRF)."""

    chunk: TextChunk
    score: float


def _load_cross_encoder() -> PairScorer:
    """Construct the CPU scorer only when a nonempty batch needs it."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        MODEL_ID, device="cpu", cache_folder=str(CACHE_DIR), trust_remote_code=False
    )


class CrossEncoderReranker:
    """Reuse one lazily loaded CPU scorer for all benchmark questions."""

    def __init__(self, scorer: PairScorer | None = None) -> None:
        self.scorer = scorer

    def rerank(
        self, question: str, candidates: Sequence[HybridResult], top_k: int = 5
    ) -> list[RerankedResult]:
        """Score full passage pairs in one batch; retain fused order for ties."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not candidates:
            return []
        if self.scorer is None:
            self.scorer = get_model("cross_encoder", _load_cross_encoder)
        pairs = [(question, hit.chunk.text) for hit in candidates]
        with span("cross_encoder_reranking", count=len(pairs)):
            scores = np.asarray(self.scorer.predict(
                pairs, batch_size=len(pairs), show_progress_bar=False, convert_to_numpy=True,
            ), dtype=np.float64).reshape(-1)
        if len(scores) != len(candidates) or not np.isfinite(scores).all():
            raise ValueError("Reranker must return one finite score per candidate")
        ordered = sorted(range(len(candidates)), key=lambda i: -float(scores[i]))
        return [RerankedResult(candidates[i].chunk, float(scores[i]))
                for i in ordered[:top_k]]
