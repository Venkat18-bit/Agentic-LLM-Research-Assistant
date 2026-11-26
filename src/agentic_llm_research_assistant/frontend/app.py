"""Local Streamlit PDF QA interface; uploads and answers live in session memory."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Support Streamlit's direct-file runner without requiring editable installation.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agentic_llm_research_assistant.frontend.client import (
    DEFAULT_API_URL, FrontendError, ask_pdf, remember_upload, validate_api_url,
)


def main() -> None:
    """Render a memory-only session, send questions, and display validated results."""
    import streamlit as st

    st.set_page_config(page_title="PDF Research Assistant", page_icon="📄", layout="wide")
    st.title("Agentic LLM Research Assistant")
    st.write("Ask a research paper a question and inspect the sources behind its answer.")
    st.caption("Local PDF research · Reranked hybrid retrieval · Source-aware answers")
    st.session_state.setdefault("pdf", None)
    st.session_state.setdefault("result", None)
    st.session_state.setdefault("upload_error", None)

    def update_upload() -> None:
        uploaded = st.session_state.get("pdf_uploader")
        try:
            remember_upload(st.session_state, uploaded.name if uploaded else None,
                            uploaded.getvalue() if uploaded else None)
            st.session_state["upload_error"] = None
        except FrontendError as exc:
            st.session_state["upload_error"] = str(exc)

    with st.sidebar:
        st.header("Your document")
        st.file_uploader("Upload a PDF", type=["pdf"], key="pdf_uploader",
                         on_change=update_upload, max_upload_size=10)
        st.caption("Up to 10 MiB. Keep the PDF here for follow-up questions.")
        if st.session_state["upload_error"]:
            st.error(st.session_state["upload_error"])
        st.divider()
        st.caption("Uploads and results stay in this session's memory. Reloading the page may clear them.")
    try:
        origin = validate_api_url(os.environ.get("PDF_QA_API_URL", DEFAULT_API_URL))
    except FrontendError as exc:
        st.error(str(exc))
        return

    with st.form("ask_question"):
        question = st.text_area("Question", placeholder="What are the main findings?", height=110)
        submitted = st.form_submit_button("Ask Question", type="primary")
    if submitted:
        st.session_state["result"] = None
        try:
            with st.spinner("Reading the evidence and preparing your answer…"):
                st.session_state["result"] = ask_pdf(st.session_state["pdf"], question, origin)
        except FrontendError as exc:
            st.error(str(exc))

    result = st.session_state["result"]
    if result is not None:
        with st.container(border=True):
            st.subheader("Answer" if result.status == "answered" else "Insufficient evidence")
            st.text(result.answer)
            st.caption("Semantic fallback used" if result.fallback_used else "Semantic fallback not used")
            if result.citations:
                st.subheader("Sources")
                st.dataframe([
                    {"Source": f"[{source.source_id}]", "Filename": source.filename,
                     "PDF page": source.page_number, "Chunk": source.chunk_number}
                    for source in result.citations
                ], hide_index=True, width="stretch")
            st.caption("Source references and passage support are checked by the model; verify important claims against the paper.")


if __name__ == "__main__":
    main()
