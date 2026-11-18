"""In-memory BM25 keyword retrieval with original chunk provenance."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from agentic_llm_research_assistant.rag.chunking import TextChunk


@dataclass(frozen=True)
class BM25Result:
    """An original chunk paired with its unmodified BM25 score."""

    chunk: TextChunk
    score: float


def tokenize(text: str) -> list[str]:
    """Casefold and extract Unicode letter/digit runs, splitting punctuation.

    Underscores, hyphens, and apostrophes are separators. No stemming or stopword
    removal is applied. Documents and queries always use this same tokenizer.
    """
    return re.findall(r"[^\W_]+", text.casefold())


def search_chunks(
    chunks: Iterable[TextChunk], query: str, top_k: int = 5
) -> list[BM25Result]:
    """Rank matching chunks by descending BM25Okapi score, ties in input order.

    A hit must share at least one token with the query. Scores of zero or below
    remain eligible because BM25 IDF can be nonpositive in small corpora.
    Empty corpora, tokenless queries, and queries without shared terms yield [].

    Raises:
        ValueError: top_k is not positive.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    query_tokens = tokenize(query)
    if not query_tokens:
        return []
    original_chunks = list(chunks)
    corpus = [tokenize(chunk.text) for chunk in original_chunks]
    query_terms = set(query_tokens)
    matches = [i for i, tokens in enumerate(corpus) if query_terms.intersection(tokens)]
    if not matches:
        return []
    scores = BM25Okapi(corpus).get_scores(query_tokens)
    # Python's stable sort preserves corpus order for equal scores.
    matches.sort(key=lambda index: -float(scores[index]))
    return [
        BM25Result(chunk=original_chunks[index], score=float(scores[index]))
        for index in matches[:top_k]
    ]


class BM25Index:
    """Reusable BM25 index with the same matching and tie rules as search_chunks."""

    def __init__(self, chunks: Iterable[TextChunk]) -> None:
        self.chunks = list(chunks)
        self.tokens = [tokenize(chunk.text) for chunk in self.chunks]
        self.index = BM25Okapi(self.tokens) if any(self.tokens) else None

    def search(self, query: str, top_k: int = 5) -> list[BM25Result]:
        """Score one query without rebuilding the corpus index."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        tokens = tokenize(query)
        if not tokens or self.index is None:
            return []
        terms = set(tokens)
        matches = [i for i, words in enumerate(self.tokens) if terms.intersection(words)]
        scores = self.index.get_scores(tokens)
        matches.sort(key=lambda i: -float(scores[i]))
        return [BM25Result(self.chunks[i], float(scores[i])) for i in matches[:top_k]]
