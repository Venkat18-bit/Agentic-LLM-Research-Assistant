"""Labeled evidence locations and top-five retrieval metrics."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from agentic_llm_research_assistant.rag.chunking import TextChunk


@dataclass(frozen=True)
class RetrievalQuestion:
    """A question and acceptable (PDF page, page-local chunk) evidence locations."""

    question: str
    evidence: frozenset[tuple[int, int]]


def load_questions(path: str | Path) -> list[RetrievalQuestion]:
    """Read and validate a nonempty JSON list of questions and evidence labels."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("Questions must be a nonempty JSON list")
    questions = []
    for item in data:
        if not isinstance(item, dict) or set(item) != {"question", "evidence"}:
            raise ValueError("Each case requires only question and evidence fields")
        text, labels = item["question"], item["evidence"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Each question must be nonblank text")
        if not isinstance(labels, list) or not labels:
            raise ValueError("Each question requires evidence locations")
        locations = set()
        for label in labels:
            if (not isinstance(label, dict)
                    or set(label) != {"page_number", "chunk_number"}
                    or any(type(n) is not int or n <= 0 for n in label.values())):
                raise ValueError("Evidence requires positive page_number and chunk_number")
            locations.add((label["page_number"], label["chunk_number"]))
        questions.append(RetrievalQuestion(text, frozenset(locations)))
    return questions


def first_supporting_rank(
    chunks: Iterable[TextChunk], evidence: frozenset[tuple[int, int]]
) -> int | None:
    """Return the first acceptable rank within the top five, or None for a miss."""
    for rank, chunk in enumerate(chunks, start=1):
        if rank > 5:
            break
        if (chunk.page_number, chunk.chunk_number) in evidence:
            return rank
    return None


def summarize(ranks: list[int | None]) -> tuple[float, float]:
    """Return Hit@5 and MRR@5, averaging over all questions including misses."""
    if not ranks:
        raise ValueError("At least one question is required")
    if any(rank is not None and not 1 <= rank <= 5 for rank in ranks):
        raise ValueError("Ranks must be within the top five or None")
    return (sum(rank is not None for rank in ranks) / len(ranks),
            sum(1 / rank if rank is not None else 0 for rank in ranks) / len(ranks))
