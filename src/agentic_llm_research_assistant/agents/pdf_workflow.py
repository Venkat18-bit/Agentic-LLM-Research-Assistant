"""Bounded local PDF QA graph: reranked hybrid, then one semantic fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from agentic_llm_research_assistant.rag.prepared_document import PreparedDocument

from langgraph.graph import END, START, StateGraph

from agentic_llm_research_assistant.models.timing import attempt, span
from agentic_llm_research_assistant.models.diagnostics import trace_attempt, trace_event

from agentic_llm_research_assistant.rag import (
    hybrid_reranked_retriever,
    semantic_retriever,
)
from agentic_llm_research_assistant.rag.chunking import TextChunk, chunk_pages
from agentic_llm_research_assistant.rag.pdf_loader import load_pdf_pages
from agentic_llm_research_assistant.rag.question_answering import (
    CitationError, PDFAnswer, answer_from_chunks, contribution_queries,
)

NO_SUPPORTED_ANSWER = "No supported answer found after reranked hybrid and semantic retrieval."


class WorkflowState(TypedDict, total=False):
    """Invocation-local graph state; no persistence or external services."""

    pdf: str | Path
    question: str
    top_k: int
    chunks: list[TextChunk]
    evidence: list[TextChunk]
    methods: list[str]
    answer: PDFAnswer
    rejected_outputs: list[str]
    prepared: PreparedDocument | None


@dataclass(frozen=True)
class WorkflowResult:
    """Final answer and diagnostics, with raw rejections withheld by default."""

    answer: PDFAnswer
    methods: list[str]
    rejected_outputs: list[str]

    @property
    def fallback_used(self) -> bool:
        return len(self.methods) == 2


def _load(state: WorkflowState) -> dict:
    if state.get("prepared") is not None:
        return {"chunks": state["prepared"].chunks}
    with span("pdf_parse_chunk"):
        return {"chunks": chunk_pages(load_pdf_pages(state["pdf"]))}


def _retrieve(state: WorkflowState) -> dict:
    methods = state["methods"]
    method = "hybrid_reranked" if not methods else "semantic"
    search = (hybrid_reranked_retriever.search_chunks if not methods
              else semantic_retriever.search_chunks)
    cues = contribution_queries(state["question"])
    retrieval_question = cues[1 if methods else 0] if cues else state["question"]
    with attempt(len(methods) + 1), trace_attempt(method, len(methods) + 1):
        trace_event("retrieval", "started")
        prepared = state.get("prepared")
        if prepared is not None:
            hits = (prepared.search_reranked(retrieval_question, state["top_k"])
                    if not methods else
                    prepared.semantic.search(retrieval_question, top_k=state["top_k"]))
        else:
            hits = search(state["chunks"], retrieval_question, top_k=state["top_k"])
        trace_event("retrieval", "evidence" if hits else "empty")
    return {"evidence": [hit.chunk for hit in hits], "methods": methods + [method]}


def _answer(state: WorkflowState) -> dict:
    # Citation and selected-passage support failures are recoverable. Runtime errors
    # propagate instead of being disguised as insufficient evidence.
    try:
        with attempt(len(state["methods"])), trace_attempt(
            state["methods"][-1], len(state["methods"])
        ):
            answer = answer_from_chunks(state["question"], state["evidence"])
    except CitationError as exc:
        rejected = state["rejected_outputs"]
        if exc.rejected_output is not None:
            rejected = rejected + [exc.rejected_output]
        return {"answer": PDFAnswer("", {}), "rejected_outputs": rejected}
    return {"answer": answer}


def _route(state: WorkflowState) -> str:
    finished = bool(state["answer"].citations) or len(state["methods"]) == 2
    with trace_attempt(state["methods"][-1], len(state["methods"])):
        trace_event("fallback", "no" if finished else "yes")
    if finished:
        return "finish"
    return "retrieve"


def _finish(state: WorkflowState) -> dict:
    if state["answer"].citations:
        return {}
    return {"answer": PDFAnswer(NO_SUPPORTED_ANSWER, {})}


def run_pdf_workflow(
    pdf: str | Path, question: str, top_k: int = 5,
    *, prepared: PreparedDocument | None = None,
) -> WorkflowResult:
    """Run at most two attempts and load/chunk the PDF exactly once.

    A cited answer ends the graph only after the model-based support check.
    Empty evidence, abstention, or citation/support rejection triggers
    semantic fallback once; a failed fallback returns an explicit no-answer.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not question.strip():
        raise ValueError("question must contain non-whitespace text")
    graph = StateGraph(WorkflowState)
    graph.add_node("load", _load)
    graph.add_node("retrieve", _retrieve)
    graph.add_node("answer", _answer)
    graph.add_node("finish", _finish)
    graph.add_edge(START, "load")
    graph.add_edge("load", "retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_conditional_edges("answer", _route,
                                {"retrieve": "retrieve", "finish": "finish"})
    graph.add_edge("finish", END)
    state = graph.compile().invoke({
        "pdf": pdf, "question": question, "top_k": top_k,
        "methods": [], "rejected_outputs": [],
        "prepared": prepared,
    })
    return WorkflowResult(state["answer"], state["methods"], state["rejected_outputs"])
