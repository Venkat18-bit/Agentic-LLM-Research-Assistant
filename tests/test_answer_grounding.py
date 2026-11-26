"""Regressions for cross-passage contamination and valid-but-unsupported IDs."""

import json
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from agentic_llm_research_assistant.agents import pdf_workflow as workflow
from agentic_llm_research_assistant.api import main as api
from agentic_llm_research_assistant.models.generation import GenerationResult, next_label_tokens
from agentic_llm_research_assistant.rag import question_answering as qa
from agentic_llm_research_assistant.rag.chunking import TextChunk
from agentic_llm_research_assistant.rag.reranking import RerankedResult
from agentic_llm_research_assistant.rag.semantic_retriever import SemanticResult


def generated(text):
    return GenerationResult(text, "mock", "cpu")


class AnswerGroundingTests(unittest.TestCase):
    """Use synthetic evidence and deterministic model outputs, not a live model."""

    def setUp(self) -> None:
        self.question = (
            "What does probabilistic completeness mean in motion planning? "
            "Answer in two sentences and cite the source."
        )
        self.intro = TextChunk("paper.pdf", 2, 3,
            "Certain sampling planners find a solution with probability tending "
            "to one. Exponential failure decay requires good visibility conditions.")
        self.definition = TextChunk("paper.pdf", 17, 2,
            "For any robustly feasible planning problem, a probabilistically "
            "complete algorithm finds a feasible solution with probability "
            "tending to one as the number of samples grows.")
        self.mixed = (
            "Source: S1\nAnswer: All planners converge exponentially and require "
            "a singular sampling distribution."
        )

    def test_known_id_does_not_accept_mixed_or_unqualified_claims(self) -> None:
        with patch.object(qa, "generate_chat", side_effect=[
            generated("S1"), generated(self.mixed), generated("UNSUPPORTED")
        ]) as generate:
            with self.assertRaises(qa.GroundingError) as caught:
                qa.answer_from_chunks(self.question, [self.intro, self.definition])
        self.assertEqual(caught.exception.rejected_output, self.mixed)
        generation_messages = generate.call_args_list[1].args[0]
        self.assertIn("selected passage alone", generation_messages[0]["content"])
        self.assertIn("conditions", generation_messages[0]["content"])
        self.assertIn("direct definition", generation_messages[0]["content"])
        review_messages = generate.call_args_list[2].args[0]
        review_data = json.loads(review_messages[1]["content"])
        self.assertEqual(review_data["selected_passage"], self.intro.text)
        self.assertNotIn(self.definition.text, review_messages[1]["content"])
        self.assertIn("omit necessary conditions", review_messages[0]["content"])
        self.assertEqual(generate.call_args_list[2].kwargs,
                         {"max_new_tokens": 32, "local_files_only": True,
                          "allowed_responses": ("SUPPORTED", "UNSUPPORTED", "UNCERTAIN")})

    def test_direct_definition_is_selected_and_retains_location(self) -> None:
        raw = ("Source: S2\nAnswer: For a robustly feasible problem, success "
               "probability tends to one as sampling increases.")
        with patch.object(qa, "generate_chat", side_effect=[
            generated("S2"), generated(raw), generated("SUPPORTED")
        ]):
            result = qa.answer_from_chunks(self.question, [self.intro, self.definition])
        self.assertEqual(list(result.citations), ["S2"])
        self.assertIs(result.citations["S2"], self.definition)
        self.assertTrue(result.text.endswith("[S2]"))

    def test_selection_compares_all_passages_then_generation_sees_only_chosen_definition(self) -> None:
        with patch.object(qa, "generate_chat", side_effect=[
            generated("Source: S2"),
            generated("Source: S2\nAnswer: Success tends to one for a robustly feasible problem."),
            generated("Verdict: Supported."),
        ]) as generate:
            result = qa.answer_from_chunks(self.question, [self.intro, self.definition])
        selection = generate.call_args_list[0].args[0]
        self.assertIn("explicit definition", selection[0]["content"])
        self.assertIn("Compare every passage", selection[0]["content"])
        self.assertEqual(generate.call_args_list[0].kwargs["allowed_responses"],
                         ("S1", "S2", "NONE"))
        data = json.loads(selection[1]["content"])
        self.assertEqual([p["id"] for p in data["passages"]], ["S1", "S2"])
        generation = generate.call_args_list[1].args[0]
        payload = json.loads(generation[1]["content"].split("\n\nRESPONSE FORMAT", 1)[0])
        self.assertEqual(payload["evidence_passages"], [
            {"id": "S2", "text": self.definition.text}
        ])
        self.assertIs(result.citations["S2"], self.definition)

    def test_selection_never_defaults_on_unknown_or_malformed_ids(self) -> None:
        for raw in ["S99", "", "S1 or S2", "The first one"]:
            with self.subTest(raw=raw):
                with patch.object(qa, "generate_chat", return_value=generated(raw)) as run:
                    with self.assertRaises(qa.CitationError):
                        qa.answer_from_chunks(self.question, [self.intro, self.definition])
                run.assert_called_once()

    def test_verdict_formatting_is_distinct_from_uncertainty_and_non_support(self) -> None:
        for text in ["SUPPORTED", "supported.", "Verdict: SUPPORTED", " Supported! "]:
            self.assertTrue(qa.parse_support_verdict(text))
        for text in ["UNSUPPORTED", "Verdict: unsupported."]:
            self.assertFalse(qa.parse_support_verdict(text))
        for text in ["UNCERTAIN", "", "UNSUP", "SUPPORTED and UNSUPPORTED", "I think SUPPORTED"]:
            with self.subTest(text=text):
                with self.assertRaises(qa.SupportCheckError):
                    qa.parse_support_verdict(text)

    def test_checker_uncertainty_surfaces_without_false_abstention(self) -> None:
        with (
            patch.object(workflow, "load_pdf_pages", return_value=[]),
            patch.object(workflow, "chunk_pages", return_value=[self.definition]),
            patch.object(workflow.hybrid_reranked_retriever, "search_chunks",
                         return_value=[RerankedResult(self.definition, 1)]),
            patch.object(workflow.semantic_retriever, "search_chunks") as fallback,
            patch.object(qa, "generate_chat", side_effect=[
                generated("S1"), generated("Source: S1\nAnswer: A faithful paraphrase."),
                generated("UNCERTAIN"),
            ]),
        ):
            with self.assertRaises(qa.SupportCheckError):
                workflow.run_pdf_workflow("synthetic.pdf", self.question)
        fallback.assert_not_called()

    def test_label_constraints_allow_all_candidate_choices_without_default(self) -> None:
        labels = [[1, 2], [1, 3], [4]]
        self.assertEqual(next_label_tokens(labels, [], 0), [1, 4])
        self.assertEqual(next_label_tokens(labels, [1], 0), [2, 3])
        self.assertEqual(next_label_tokens(labels, [1, 3], 0), [0])
        self.assertEqual(next_label_tokens([[1], [1, 2]], [1], 0), [0, 2])
        with self.assertRaises(ValueError):
            next_label_tokens(labels, [5], 0)

    def test_checker_process_failure_is_api_error_not_insufficient_evidence(self) -> None:
        with (
            patch.object(api, "run_pdf_workflow", side_effect=qa.SupportCheckError(
                "Support review was inconclusive"
            )),
            TestClient(api.app) as client,
        ):
            response = client.post("/ask", data={"question": "A question?"}, files={
                "pdf": ("synthetic.pdf", b"%PDF-1.4\nsynthetic", "application/pdf")
            })
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("insufficient_evidence", response.text)

    def test_selection_and_isolation_are_not_tied_to_motion_planning(self) -> None:
        sources = [TextChunk("synthetic.pdf", 7, 1, "The system has many caches."),
                   TextChunk("synthetic.pdf", 9, 4, "A cache hit means the requested item is already cached.")]
        with patch.object(qa, "generate_chat", side_effect=[
            generated("S1"),
            generated("Source: S1\nAnswer: A cache hit means an item is already cached."),
            generated("SUPPORTED"),
        ]):
            result = qa.answer_from_chunks("What does a cache hit mean?", sources)
        self.assertIs(result.citations["S1"], sources[1])

    def test_definition_preference_matches_subject_and_preserves_metadata(self) -> None:
        tangential = TextChunk("synthetic.pdf", 3, 1,
                               "A record is locally durable if it survives a restart.")
        definition = TextChunk("synthetic.pdf", 8, 4,
                               "A system is eventually consistent if replicas converge.")
        ordered = qa.prefer_direct_definitions(
            "What does eventual consistency mean?", [tangential, definition]
        )
        self.assertEqual(ordered, [definition, tangential])
        self.assertIs(ordered[0], definition)
        # Different concept: merely having a definition is not enough.
        self.assertEqual(qa.prefer_direct_definitions(
            "What does serial execution mean?", [tangential, definition]
        ), [tangential, definition])
        self.assertEqual(qa.prefer_direct_definitions(
            "Compare the two systems.", [tangential, definition]
        ), [tangential, definition])

    def test_definition_preference_is_stable_and_not_a_support_bypass(self) -> None:
        background = TextChunk("synthetic.pdf", 1, 1, "The benchmark uses a cache.")
        first = TextChunk("synthetic.pdf", 4, 2, "A cache hit means an item is cached.")
        second = TextChunk("synthetic.pdf", 9, 3, "A cache hit refers to finding a cached item.")
        self.assertEqual(qa.prefer_direct_definitions(
            "What does a cache hit mean?", [background, first, second]
        ), [first, second, background])
        with patch.object(qa, "generate_chat", side_effect=[
            generated("S1"), generated("Source: S1\nAnswer: Every lookup is guaranteed to hit."),
            generated("UNSUPPORTED"),
        ]):
            with self.assertRaises(qa.GroundingError):
                qa.answer_from_chunks("What does a cache hit mean?", [background, first])

    def test_ambiguous_checker_output_fails_closed(self) -> None:
        # Uncertain review is a process error, not an unsupported verdict.
        for verdict in ["", "SUPPORTED because it sounds right", "UNKNOWN", "UNCERTAIN"]:
            with self.subTest(verdict=verdict):
                with patch.object(qa, "generate_chat", side_effect=[
                    generated("S1"), generated("Source: S1\nAnswer: A claim."), generated(verdict)
                ]):
                    with self.assertRaises(qa.SupportCheckError):
                        qa.answer_from_chunks("What is claimed?", [self.intro])

    def test_definition_drafting_excludes_adjacent_performance_claims(self) -> None:
        text = ("A system is eventually consistent if its replicas converge. "
                "One special implementation converges exponentially under an extra assumption.")
        source = TextChunk("synthetic.pdf", 6, 2, text)
        with patch.object(qa, "generate_chat", side_effect=[
            generated("S1"),
            generated("Source: S1\nAnswer: Replicas converge in an eventually consistent system."),
            generated("SUPPORTED"),
        ]) as run:
            result = qa.answer_from_chunks("What does eventual consistency mean?", [source])
        generation_data = json.loads(run.call_args_list[1].args[0][1]["content"].split(
            "\n\nRESPONSE FORMAT", 1)[0])
        self.assertEqual(generation_data["evidence_passages"][0]["text"],
                         "A system is eventually consistent if its replicas converge.")
        review_data = json.loads(run.call_args_list[2].args[0][1]["content"])
        self.assertEqual(review_data["selected_passage"], text)
        self.assertIs(result.citations["S1"], source)
        self.assertIsNone(qa.definition_excerpt("How fast does it converge?", text))

    def test_abstention_and_no_evidence_skip_checker(self) -> None:
        with patch.object(qa, "generate_chat", return_value=generated("NONE")) as run:
            result = qa.answer_from_chunks(self.question, [self.intro])
            self.assertEqual(result.citations, {})
            run.assert_called_once()
            qa.answer_from_chunks(self.question, [])
            run.assert_called_once()

    def test_unsupported_citation_triggers_semantic_fallback_in_api(self) -> None:
        import io
        from pypdf import PdfWriter

        buffer = io.BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        writer.write(buffer)
        with (
            patch.dict(os.environ, {"PDF_QA_DOCUMENT_CACHE": "0"}),
            patch.object(workflow, "load_pdf_pages", return_value=[]),
            patch.object(workflow, "chunk_pages", return_value=[self.intro, self.definition]),
            patch.object(workflow.hybrid_reranked_retriever, "search_chunks", return_value=[
                RerankedResult(self.intro, 2), RerankedResult(self.definition, 1)
            ]) as primary,
            patch.object(workflow.semantic_retriever, "search_chunks", return_value=[
                SemanticResult(self.definition, 1)
            ]) as fallback,
            patch.object(qa, "generate_chat", side_effect=[
                generated("S1"), generated(self.mixed), generated("UNSUPPORTED"),
                generated("S1"), generated("Source: S1\nAnswer: Success tends to certainty for robustly feasible problems."),
                generated("SUPPORTED"),
            ]) as generate,
            TestClient(api.app) as client,
        ):
            response = client.post("/ask", data={"question": self.question}, files={
                "pdf": ("paper.pdf", buffer.getvalue(), "application/pdf")
            })
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(set(payload), {"status", "answer", "citations", "fallback_used"})
        self.assertEqual(payload["status"], "answered")
        self.assertTrue(payload["fallback_used"])
        self.assertEqual(payload["citations"], [{"source_id": "S1", "filename": "paper.pdf",
                                                "page_number": 17, "chunk_number": 2}])
        primary.assert_called_once()
        fallback.assert_called_once()
        self.assertEqual(generate.call_count, 6)

    def test_repeated_grounding_failure_stops_and_runtime_errors_surface(self) -> None:
        with (
            patch.object(workflow, "load_pdf_pages", return_value=[]),
            patch.object(workflow, "chunk_pages", return_value=[self.intro]),
            patch.object(workflow.hybrid_reranked_retriever, "search_chunks",
                         return_value=[RerankedResult(self.intro, 1)]),
            patch.object(workflow.semantic_retriever, "search_chunks",
                         return_value=[SemanticResult(self.intro, 1)]) as fallback,
            patch.object(qa, "generate_chat", side_effect=[
                generated("S1"), generated(self.mixed), generated("UNSUPPORTED"),
                generated("S1"), generated(self.mixed), generated("UNSUPPORTED"),
            ]) as generate,
        ):
            result = workflow.run_pdf_workflow("synthetic.pdf", self.question)
        self.assertEqual(result.answer.text, workflow.NO_SUPPORTED_ANSWER)
        self.assertEqual(len(result.rejected_outputs), 2)
        self.assertEqual(generate.call_count, 6)
        fallback.assert_called_once()
        with patch.object(qa, "generate_chat", side_effect=[
            generated("S1"), generated(self.mixed), RuntimeError("synthetic verifier failure")
        ]):
            with self.assertRaisesRegex(RuntimeError, "synthetic verifier failure"):
                qa.answer_from_chunks(self.question, [self.intro])


if __name__ == "__main__":
    unittest.main()
