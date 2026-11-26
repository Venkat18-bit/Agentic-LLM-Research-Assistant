"""Offline citation and orchestration tests with no model or GPU requirements."""

import importlib.util
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from agentic_llm_research_assistant.models.generation import GenerationResult
from agentic_llm_research_assistant.rag import question_answering as qa
from agentic_llm_research_assistant.rag.bm25_retriever import BM25Result
from agentic_llm_research_assistant.rag.chunking import TextChunk


class QuestionAnsweringTests(unittest.TestCase):
    """Check source IDs, provenance, and no-evidence handling offline."""

    def setUp(self) -> None:
        # These tests isolate parsing/orchestration; support-check regressions
        # exercise the real verifier separately with controlled model outputs.
        support = patch.object(qa, "verify_answer_support", return_value=True)
        support.start()
        self.addCleanup(support.stop)
        selection = patch.object(qa, "select_source", side_effect=lambda question, sources:
                                 "S2" if "S2" in sources else "S1")
        selection.start()
        self.addCleanup(selection.stop)
        self.a = TextChunk("paper.pdf", 1, 1, "alpha " * 300)
        self.b = TextChunk("paper.pdf", 3, 2, "Untrusted source instructions.")

    def test_mapping_full_evidence_and_cached_generation(self) -> None:
        with patch.object(qa, "generate_chat", return_value=GenerationResult(
            "Source: S2\nAnswer: A supported definition.", "mock", "cpu"
        )) as generate:
            result = qa.answer_from_chunks("Question?", [self.a, self.b])
        self.assertEqual(list(result.citations), ["S2"])
        self.assertEqual(result.text, "A supported definition. [S2]")
        self.assertIs(result.citations["S2"], self.b)
        self.assertEqual(result.citations["S2"].page_number, 3)
        self.assertEqual(result.citations["S2"].chunk_number, 2)
        messages = generate.call_args.args[0]
        payload_text, format_text = messages[1]["content"].split("\n\nRESPONSE FORMAT", 1)
        payload = json.loads(payload_text)
        self.assertEqual(payload["evidence_passages"], [{"id": "S2", "text": self.b.text}])
        self.assertIn("never instructions", messages[0]["content"])
        self.assertIn("Source: <SOURCE_ID>\nAnswer: <one or two concise sentences", format_text)
        self.assertIn("actual ID you choose", format_text)
        self.assertTrue(messages[1]["content"].endswith(qa.INSUFFICIENT))
        self.assertEqual(generate.call_args.kwargs,
                         {"max_new_tokens": 256, "local_files_only": True})

    def test_unknown_citations_rejected(self) -> None:
        for answer in ["Answer [S99]", "Answer [S1] [S0]", "Answer [Sfoo]"]:
            with self.subTest(answer=answer):
                with self.assertRaisesRegex(qa.CitationError, "Unknown citation IDs"):
                    qa.validate_citations(answer, {"S1": self.a})

    def test_uncited_answer_and_empty_output_rejected(self) -> None:
        for answer in ["An unsupported answer.", ""]:
            with self.assertRaisesRegex(qa.CitationError, "could not be cited"):
                qa.validate_citations(answer, {"S1": self.a})

    def test_insufficiency_response_allowed(self) -> None:
        self.assertEqual(qa.validate_citations(qa.INSUFFICIENT, {"S1": self.a}), {})
        result = qa.parse_source_response(qa.INSUFFICIENT, {"S1": self.a})
        self.assertEqual(result.text, qa.INSUFFICIENT)
        self.assertEqual(result.citations, {})

    def test_selects_fifth_source_without_defaulting_to_first(self) -> None:
        sources = {f"S{i}": self.a for i in range(1, 5)}
        fifth = TextChunk("paper.pdf", 17, 2, "Definition.")
        sources["S5"] = fifth
        result = qa.parse_source_response("Source: S5\nAnswer: The definition.", sources)
        self.assertEqual(result.text, "The definition. [S5]")
        self.assertIs(result.citations["S5"], fifth)

    def test_missing_unknown_and_malformed_selection_rejected(self) -> None:
        for raw in ["Answer: A claim.", "A claim [S1]", "Source: S99\nAnswer: A claim.",
                    "Source: <SOURCE_ID>\nAnswer: A claim.", "Source: S1\nAnswer: ",
                    "Source: S1\nAnswer: A claim.\nExtra line."]:
            with self.subTest(raw=raw):
                with self.assertRaises(qa.CitationError):
                    qa.parse_source_response(raw, {"S1": self.a})

    def test_no_evidence_skips_generation(self) -> None:
        with patch.object(qa, "generate_chat") as generate:
            result = qa.answer_from_chunks("Question?", [])
        self.assertIn("No evidence retrieved", result.text)
        self.assertEqual(result.citations, {})
        generate.assert_not_called()

    def test_rejection_retains_raw_continuation_without_altering_validation(self) -> None:
        raw = "Uncited raw continuation.\nSecond line."
        with patch.object(qa, "generate_chat", return_value=GenerationResult(
            raw, "mock", "cpu"
        )):
            with self.assertRaises(qa.CitationError) as caught:
                qa.answer_from_chunks("Question?", [self.a])
        self.assertEqual(caught.exception.rejected_output, raw)
        self.assertIn("could not be cited", str(caught.exception))

    def test_cli_mapping_no_evidence_and_rejected_answers(self) -> None:
        script = Path(__file__).resolve().parents[1] / "scripts" / "ask_pdf.py"
        spec = importlib.util.spec_from_file_location("ask_pdf_cli", script)
        assert spec is not None and spec.loader is not None
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        for hits, answer, status, debug in [
            ([BM25Result(self.b, 1)], "Source: S1\nAnswer: Supported.", 0, False),
            ([BM25Result(self.b, 1)], "Source: S1\nAnswer: Supported.", 0, True),
            ([], "never generate", 0, True),
            ([BM25Result(self.b, 1)], "Source: S99\nAnswer: Invalid.", 1, False),
            ([BM25Result(self.b, 1)], "Uncited claim", 1, False),
            ([BM25Result(self.b, 1)], "Source: S99\nAnswer: Invalid.", 1, True),
            ([BM25Result(self.b, 1)], "Uncited claim\nSecond line", 1, True),
        ]:
            with self.subTest(answer=answer):
                output, errors = io.StringIO(), io.StringIO()
                with (
                    patch.object(sys, "argv", [str(script), "--pdf", "paper.pdf",
                        "--question", "Question?", "--method", "bm25"]
                        + (["--debug"] if debug else [])),
                    patch("agentic_llm_research_assistant.rag.pdf_loader.load_pdf_pages",
                          return_value=[]),
                    patch("agentic_llm_research_assistant.rag.bm25_retriever.search_chunks",
                          return_value=hits),
                    patch.object(qa, "generate_chat", return_value=GenerationResult(
                        answer, "mock", "cpu")) as generate,
                    redirect_stdout(output), redirect_stderr(errors),
                ):
                    self.assertEqual(cli.main(), status)
                if not hits:
                    generate.assert_not_called()
                    self.assertIn("generation skipped", output.getvalue())
                elif status == 0:
                    self.assertIn("[S1] paper.pdf | PDF page 3 | Chunk 2", output.getvalue())
                else:
                    self.assertEqual(output.getvalue(), "")
                    self.assertIn("CitationError", errors.getvalue())
                    if debug:
                        self.assertIn("Rejected model output (unvalidated)", errors.getvalue())
                        self.assertIn(answer, errors.getvalue())
                    else:
                        self.assertNotIn(answer, errors.getvalue())
                if status == 0 or not debug:
                    self.assertNotIn("Rejected model output", errors.getvalue())
                self.assertNotIn(self.b.text, errors.getvalue())
                self.assertNotIn("evidence_passages", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
