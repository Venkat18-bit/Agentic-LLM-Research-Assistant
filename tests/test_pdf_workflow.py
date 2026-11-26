"""Exercise the real LangGraph offline with mocked retrieval and Qwen output."""

import importlib.util
import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from agentic_llm_research_assistant.agents import pdf_workflow as workflow
from agentic_llm_research_assistant.models.generation import GenerationResult
from agentic_llm_research_assistant.rag import question_answering as qa
from agentic_llm_research_assistant.rag.chunking import TextChunk
from agentic_llm_research_assistant.rag.reranking import RerankedResult
from agentic_llm_research_assistant.rag.semantic_retriever import SemanticResult


class PDFWorkflowTests(unittest.TestCase):
    """Verify bounded routing, load-once behavior, citations, and visible errors."""

    def setUp(self) -> None:
        support = patch.object(qa, "verify_answer_support", return_value=True)
        support.start()
        self.addCleanup(support.stop)
        selection = patch.object(qa, "select_source", return_value="S1")
        selection.start()
        self.addCleanup(selection.stop)
        self.first = TextChunk("paper.pdf", 20, 3, "Theorem passage")
        self.fallback = TextChunk("paper.pdf", 17, 2, "Definition passage")

    def run_case(self, first_hits, fallback_hits, outputs):
        with (
            patch.object(workflow, "load_pdf_pages", return_value=[]) as load,
            patch.object(workflow, "chunk_pages",
                         return_value=[self.first, self.fallback]) as chunk,
            patch.object(workflow.hybrid_reranked_retriever, "search_chunks",
                         return_value=first_hits) as first_search,
            patch.object(workflow.semantic_retriever, "search_chunks",
                         return_value=fallback_hits) as fallback_search,
            patch.object(qa, "generate_chat", side_effect=outputs) as generate,
        ):
            result = workflow.run_pdf_workflow("synthetic.pdf", "Question?")
        load.assert_called_once_with("synthetic.pdf")
        chunk.assert_called_once_with([])
        first_search.assert_called_once()
        self.assertLessEqual(fallback_search.call_count, 1)
        return result, fallback_search, generate

    def test_first_attempt_success_stops_without_fallback(self) -> None:
        result, fallback, generate = self.run_case(
            [RerankedResult(self.first, 1)], [],
            [GenerationResult("Source: S1\nAnswer: Supported theorem.", "mock", "cpu")],
        )
        self.assertEqual(result.methods, ["hybrid_reranked"])
        self.assertFalse(result.fallback_used)
        self.assertIs(result.answer.citations["S1"], self.first)
        fallback.assert_not_called()
        generate.assert_called_once()

    def test_fallback_success_after_no_evidence_abstention_or_invalid_citation(self) -> None:
        for failure in ["no_evidence", "abstention", "invalid"]:
            with self.subTest(failure=failure):
                first_hits = [] if failure == "no_evidence" else [RerankedResult(self.first, 1)]
                outputs = [] if not first_hits else [GenerationResult(
                    qa.INSUFFICIENT if failure == "abstention" else
                    "Source: S99\nAnswer: Invalid.", "mock", "cpu")]
                outputs.append(GenerationResult(
                    "Source: S1\nAnswer: Supported definition.", "mock", "cpu"))
                result, fallback, generate = self.run_case(
                    first_hits, [SemanticResult(self.fallback, 1)], outputs
                )
                self.assertEqual(result.methods, ["hybrid_reranked", "semantic"])
                self.assertTrue(result.fallback_used)
                self.assertIs(result.answer.citations["S1"], self.fallback)
                fallback.assert_called_once()
                self.assertEqual(generate.call_count, len(outputs))
                self.assertEqual(len(result.rejected_outputs), int(failure == "invalid"))

    def test_failed_fallback_stops_after_two_attempts(self) -> None:
        for failure in ["no_evidence", "abstention", "invalid"]:
            with self.subTest(failure=failure):
                fallback_hits = [] if failure == "no_evidence" else [SemanticResult(self.fallback, 1)]
                outputs = [GenerationResult(qa.INSUFFICIENT, "mock", "cpu")]
                if fallback_hits:
                    outputs.append(GenerationResult(
                        qa.INSUFFICIENT if failure == "abstention" else
                        "Source: S99\nAnswer: Invalid.", "mock", "cpu"))
                result, fallback, generate = self.run_case(
                    [RerankedResult(self.first, 1)], fallback_hits, outputs
                )
                self.assertEqual(result.answer.text, workflow.NO_SUPPORTED_ANSWER)
                self.assertEqual(result.answer.citations, {})
                self.assertEqual(result.methods, ["hybrid_reranked", "semantic"])
                fallback.assert_called_once()
                self.assertEqual(generate.call_count, len(outputs))

    def test_unexpected_generation_error_propagates(self) -> None:
        with (
            patch.object(workflow, "load_pdf_pages", return_value=[]),
            patch.object(workflow, "chunk_pages", return_value=[self.first]),
            patch.object(workflow.hybrid_reranked_retriever, "search_chunks",
                         return_value=[RerankedResult(self.first, 1)]),
            patch.object(workflow.semantic_retriever, "search_chunks") as fallback,
            patch.object(qa, "generate_chat", side_effect=RuntimeError("synthetic runtime failure")),
        ):
            with self.assertRaisesRegex(RuntimeError, "synthetic runtime failure"):
                workflow.run_pdf_workflow("synthetic.pdf", "Question?")
            fallback.assert_not_called()

    def test_cli_workflow_overrides_method_and_prints_debug_and_sources(self) -> None:
        script = Path(__file__).resolve().parents[1] / "scripts" / "ask_pdf.py"
        spec = importlib.util.spec_from_file_location("workflow_qa_cli", script)
        assert spec is not None and spec.loader is not None
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        answer = qa.PDFAnswer("Definition. [S1]", {"S1": self.fallback})
        result = workflow.WorkflowResult(answer, ["hybrid_reranked", "semantic"], ["Rejected synthetic answer"])
        for debug in [False, True]:
            output, errors = io.StringIO(), io.StringIO()
            with (
                patch.object(sys, "argv", [str(script), "--pdf", "synthetic.pdf",
                    "--question", "Question?", "--workflow", "--method", "bm25"]
                    + (["--debug"] if debug else [])),
                patch.object(workflow, "run_pdf_workflow", return_value=result) as run,
                redirect_stdout(output), redirect_stderr(errors),
            ):
                self.assertEqual(cli.main(), 0)
            run.assert_called_once_with(Path("synthetic.pdf"), "Question?", top_k=5)
            self.assertIn("Definition. [S1]", output.getvalue())
            self.assertIn("[S1] paper.pdf | PDF page 17 | Chunk 2", output.getvalue())
            if debug:
                self.assertIn("hybrid_reranked -> semantic", errors.getvalue())
                self.assertIn("Fallback used: yes", errors.getvalue())
                self.assertIn("Rejected model output (unvalidated)", errors.getvalue())
            else:
                self.assertEqual(errors.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
