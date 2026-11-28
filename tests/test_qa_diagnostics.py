"""Offline tracing regressions: stage attribution without private payloads."""

import os
import unittest
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from agentic_llm_research_assistant.agents import pdf_workflow as workflow
from agentic_llm_research_assistant.models import diagnostics
from agentic_llm_research_assistant.models.generation import GenerationResult
from agentic_llm_research_assistant.rag import question_answering as qa
from agentic_llm_research_assistant.rag.chunking import TextChunk
from agentic_llm_research_assistant.rag.reranking import RerankedResult
from agentic_llm_research_assistant.rag.semantic_retriever import SemanticResult


class QADiagnosticsTests(unittest.TestCase):
    """Exercise the real graph and parsers, mocking only retrieval/generation."""

    def setUp(self) -> None:
        self.chunk = TextChunk("PRIVATE_FILENAME.pdf", 9, 4, "PRIVATE_PASSAGE")
        self.raw_answer = "Source: S1\nAnswer: PRIVATE_ANSWER"

    @contextmanager
    def mocked_workflow(self, outputs):
        with ExitStack() as stack:
            stack.enter_context(patch.object(workflow, "load_pdf_pages", return_value=[]))
            stack.enter_context(patch.object(workflow, "chunk_pages", return_value=[self.chunk]))
            stack.enter_context(patch.object(
                workflow.hybrid_reranked_retriever, "search_chunks",
                return_value=[RerankedResult(self.chunk, 1.0)],
            ))
            fallback = stack.enter_context(patch.object(
                workflow.semantic_retriever, "search_chunks",
                return_value=[SemanticResult(self.chunk, 1.0)],
            ))
            generate = stack.enter_context(patch.object(
                qa, "generate_chat", side_effect=[
                    value if isinstance(value, Exception)
                    else GenerationResult(value, "mock", "cpu") for value in outputs
                ],
            ))
            yield generate, fallback

    def run_workflow(self):
        return workflow.run_pdf_workflow("PRIVATE_PATH", "PRIVATE_QUESTION")

    def messages(self, logs) -> str:
        text = "\n".join(record.getMessage() for record in logs.records)
        # Include logging arguments too: sensitive content must never reach a handler.
        records = text + repr([record.args for record in logs.records])
        for marker in ["PRIVATE_PATH", "PRIVATE_QUESTION", "PRIVATE_FILENAME",
                       "PRIVATE_PASSAGE", "PRIVATE_ANSWER", "PRIVATE_MODEL_OUTPUT"]:
            self.assertNotIn(marker, records)
        return text

    def test_disabled_by_default_has_same_result_and_model_calls(self) -> None:
        with patch.dict(os.environ):
            os.environ.pop("PDF_QA_TRACE", None)
            with self.mocked_workflow(["S1", self.raw_answer, "SUPPORTED"]) as (run, fallback), \
                    patch.object(diagnostics._logger, "info") as log:
                result = self.run_workflow()
            log.assert_not_called()
            self.assertTrue(result.answer.citations)
            self.assertEqual(run.call_count, 3)
            fallback.assert_not_called()

    def test_success_records_selection_citation_and_support_without_content(self) -> None:
        with patch.dict(os.environ, {"PDF_QA_TRACE": "1"}), \
                self.mocked_workflow(["S1", self.raw_answer, "SUPPORTED"]) as (run, fallback), \
                self.assertLogs("uvicorn.error", level="INFO") as logs:
            result = self.run_workflow()
        text = self.messages(logs)
        self.assertTrue(result.answer.citations)
        self.assertFalse(result.fallback_used)
        self.assertEqual(run.call_count, 3)
        fallback.assert_not_called()
        self.assertIn("method=hybrid_reranked attempt=1 stage=retrieval", text)
        self.assertIn("source_id=S1 page=9 chunk=4", text)
        self.assertIn("stage=drafting outcome=answer", text)
        self.assertIn("stage=citation outcome=passed", text)
        self.assertIn("stage=support outcome=SUPPORTED", text)
        self.assertIn("stage=fallback outcome=no", text)

    def test_selection_abstention_triggers_one_labelled_semantic_fallback(self) -> None:
        with patch.dict(os.environ, {"PDF_QA_TRACE": "1"}), \
                self.mocked_workflow(["NONE", "S1", self.raw_answer, "SUPPORTED"]), \
                self.assertLogs("uvicorn.error", level="INFO") as logs:
            result = self.run_workflow()
        text = self.messages(logs)
        self.assertTrue(result.fallback_used)
        self.assertIn("attempt=1 stage=selection outcome=none", text)
        self.assertIn("attempt=1 stage=fallback outcome=yes", text)
        self.assertIn("method=semantic attempt=2 stage=selection outcome=selected", text)
        self.assertNotIn("attempt=1 stage=drafting", text)

    def test_drafting_abstention_is_not_citation_failure_or_support_rejection(self) -> None:
        with patch.dict(os.environ, {"PDF_QA_TRACE": "1"}), \
                self.mocked_workflow(["S1", qa.INSUFFICIENT, "NONE"]), \
                self.assertLogs("uvicorn.error", level="INFO") as logs:
            result = self.run_workflow()
        text = self.messages(logs)
        self.assertFalse(result.answer.citations)
        self.assertIn("stage=drafting outcome=abstained", text)
        self.assertNotIn("stage=citation", text)
        self.assertNotIn("stage=support", text)

    def test_invalid_citation_is_separate_from_support_rejection(self) -> None:
        with patch.dict(os.environ, {"PDF_QA_TRACE": "1"}), \
                self.mocked_workflow(["S1", "PRIVATE_MODEL_OUTPUT", "NONE"]), \
                self.assertLogs("uvicorn.error", level="INFO") as logs:
            result = self.run_workflow()
        text = self.messages(logs)
        self.assertFalse(result.answer.citations)
        self.assertIn("stage=citation outcome=failed", text)
        self.assertNotIn("stage=support", text)

    def test_invalid_selection_never_logs_unvalidated_model_id(self) -> None:
        with patch.dict(os.environ, {"PDF_QA_TRACE": "1"}), \
                self.mocked_workflow(["PRIVATE_MODEL_OUTPUT", "NONE"]), \
                self.assertLogs("uvicorn.error", level="INFO") as logs:
            self.run_workflow()
        text = self.messages(logs)
        self.assertIn("stage=selection outcome=invalid", text)
        selection_lines = "\n".join(
            line for line in text.splitlines() if "stage=selection" in line
        )
        self.assertNotIn("source_id=", selection_lines)

    def test_explicit_non_support_still_stops_after_failed_fallback(self) -> None:
        with patch.dict(os.environ, {"PDF_QA_TRACE": "1"}), \
                self.mocked_workflow(["S1", self.raw_answer, "UNSUPPORTED"] * 2) as (run, fallback), \
                self.assertLogs("uvicorn.error", level="INFO") as logs:
            result = self.run_workflow()
        text = self.messages(logs)
        self.assertEqual(result.answer.text, workflow.NO_SUPPORTED_ANSWER)
        self.assertEqual(text.count("stage=support outcome=UNSUPPORTED"), 2)
        self.assertIn("attempt=2 stage=fallback outcome=no", text)
        self.assertEqual(run.call_count, 6)
        fallback.assert_called_once()

    def test_uncertainty_and_malformed_verdict_remain_process_errors(self) -> None:
        for verdict in ["UNCERTAIN", "PRIVATE_MODEL_OUTPUT"]:
            with self.subTest(verdict_type="uncertain or malformed"), \
                    patch.dict(os.environ, {"PDF_QA_TRACE": "1"}), \
                    self.mocked_workflow(["S1", self.raw_answer, verdict]) as (_, fallback), \
                    self.assertLogs("uvicorn.error", level="INFO") as logs:
                with self.assertRaises(qa.SupportCheckError):
                    self.run_workflow()
            text = self.messages(logs)
            self.assertEqual("stage=support outcome=UNCERTAIN" in text, verdict == "UNCERTAIN")
            self.assertNotIn("outcome=UNSUPPORTED", text)
            fallback.assert_not_called()

    def test_context_resets_on_exception_and_rejects_free_form_fields(self) -> None:
        with patch.dict(os.environ, {"PDF_QA_TRACE": "1"}), \
                patch.object(diagnostics._logger, "info") as log:
            with self.assertRaises(RuntimeError):
                with diagnostics.trace_attempt("hybrid_reranked", 1):
                    raise RuntimeError("PRIVATE_MODEL_OUTPUT")
            diagnostics.trace_event("support", "SUPPORTED")
            with diagnostics.trace_attempt("hybrid_reranked", 1):
                diagnostics.trace_event("PRIVATE_MODEL_OUTPUT", "SUPPORTED")
                diagnostics.trace_event("support", "PRIVATE_MODEL_OUTPUT")
                diagnostics.trace_event("selection", "selected", source_id="PRIVATE_MODEL_OUTPUT",
                                        page_number=9, chunk_number=4)
                diagnostics.trace_event("shortlist", "counts",
                                        retrieved_count="PRIVATE_MODEL_OUTPUT", shortlisted_count=1)
                diagnostics.trace_event("shortlist", "counts", retrieved_count=1, shortlisted_count=2)
                diagnostics.trace_event("shortlist", "eligible", source_id="PRIVATE_MODEL_OUTPUT",
                                        page_number=9, chunk_number=4)
            with diagnostics.trace_attempt("PRIVATE_MODEL_OUTPUT", 1):
                diagnostics.trace_event("support", "SUPPORTED")
            log.assert_not_called()

    def test_shortlist_counts_locations_and_none_without_payloads(self) -> None:
        direct = TextChunk("PRIVATE_FILENAME.pdf", 11, 2,
                           "Theorem 8 (Durability) The journal preserves committed records.")
        sources = {"S1": self.chunk, "S2": direct}
        with patch.dict(os.environ, {"PDF_QA_TRACE": "1"}), \
                diagnostics.trace_attempt("semantic", 2), \
                patch.object(qa, "generate_chat", return_value=GenerationResult("NONE", "mock", "cpu")) as run, \
                self.assertLogs("uvicorn.error", level="INFO") as logs:
            self.assertIsNone(qa.select_source("According to Theorem 8, what is durable?", sources))
        text = self.messages(logs)
        self.assertIn("method=semantic attempt=2 stage=shortlist outcome=counts "
                      "retrieved_count=2 shortlisted_count=1", text)
        self.assertIn("stage=shortlist outcome=eligible source_id=S2 page=11 chunk=2", text)
        self.assertNotIn("source_id=S1", text)
        self.assertIn("stage=selection outcome=none", text)
        self.assertNotIn("stage=selection outcome=invalid", text)
        self.assertNotIn(direct.text, text)
        run.assert_called_once()

    def test_invalid_selection_is_distinct_from_none_after_shortlisting(self) -> None:
        with patch.dict(os.environ, {"PDF_QA_TRACE": "1"}), \
                diagnostics.trace_attempt("hybrid_reranked", 1), \
                patch.object(qa, "generate_chat", return_value=GenerationResult(
                    "PRIVATE_MODEL_OUTPUT", "mock", "cpu")), \
                self.assertLogs("uvicorn.error", level="INFO") as logs:
            with self.assertRaises(qa.CitationError):
                qa.select_source("PRIVATE_QUESTION", {"S1": self.chunk})
        text = self.messages(logs)
        self.assertIn("retrieved_count=1 shortlisted_count=1", text)
        self.assertIn("stage=shortlist outcome=eligible source_id=S1 page=9 chunk=4", text)
        self.assertIn("stage=selection outcome=invalid", text)
        self.assertNotIn("stage=selection outcome=none", text)


if __name__ == "__main__":
    unittest.main()
