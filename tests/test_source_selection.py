"""General direct-evidence selection regressions using synthetic passages."""

import json
import unittest
from unittest.mock import patch

from agentic_llm_research_assistant.models.generation import GenerationResult
from agentic_llm_research_assistant.rag import question_answering as qa
from agentic_llm_research_assistant.rag.chunking import TextChunk


def generated(text: str) -> GenerationResult:
    return GenerationResult(text, "mock", "cpu")


class SourceSelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.background = TextChunk("synthetic.pdf", 3, 1,
                                    "The implementation uses a journal for recovery.")
        self.statement = TextChunk("synthetic.pdf", 8, 2,
                                   "Theorem 7 (Recovery) The journal preserves committed records.")
        self.question = "According to Theorem 7, are committed records preserved?"

    def test_misleading_lower_ranked_selection_is_not_eligible(self) -> None:
        sources = {"S1": self.statement, "S2": self.background}
        with patch.object(qa, "generate_chat", return_value=generated("S2")) as run:
            with self.assertRaises(qa.CitationError):
                qa.select_source(self.question, sources)
        self.assertEqual(run.call_args.kwargs["allowed_responses"], ("S1", "NONE"))
        payload = json.loads(run.call_args.args[0][1]["content"])
        self.assertEqual(payload["passages"], [{"id": "S1", "text": self.statement.text}])

    def test_irrelevant_top_hit_does_not_become_default_source(self) -> None:
        with patch.object(qa, "generate_chat", side_effect=[
            generated("S2"),
            generated("Source: S2\nAnswer: The journal preserves committed records."),
            generated("SUPPORTED"),
        ]) as run:
            result = qa.answer_from_chunks(self.question, [self.background, self.statement])
        self.assertIs(result.citations["S2"], self.statement)
        self.assertEqual(run.call_args_list[0].kwargs["allowed_responses"], ("S2", "NONE"))
        draft = json.loads(run.call_args_list[1].args[0][1]["content"].split(
            "\n\nRESPONSE FORMAT", 1)[0])
        self.assertEqual(draft["evidence_passages"], [{"id": "S2", "text": self.statement.text}])
        review = json.loads(run.call_args_list[2].args[0][1]["content"])
        self.assertEqual(review["selected_passage"], self.statement.text)

    def test_reference_mentions_and_different_identifiers_are_not_statements(self) -> None:
        sources = {
            "S1": TextChunk("synthetic.pdf", 2, 1, "See Theorem 7 for recovery details."),
            "S2": TextChunk("synthetic.pdf", 4, 1, "Theorem 7 is discussed later."),
            "S3": TextChunk("synthetic.pdf", 5, 1, "Theorem 70 (Recovery) The log is durable."),
            "S4": TextChunk("synthetic.pdf", 6, 1, "Theorem 7.1 (Recovery) The log is durable."),
            "S5": self.statement,
        }
        self.assertEqual(qa.direct_source_candidates(self.question, sources), {"S5": self.statement})

    def test_direct_candidates_keep_original_ids_rank_order_and_none(self) -> None:
        second = TextChunk("synthetic.pdf", 12, 3,
                           "Earlier results imply: Theorem 7 (Recovery) The journal is durable.")
        sources = {"S1": self.background, "S2": self.statement, "S3": second}
        with patch.object(qa, "generate_chat", return_value=generated("NONE")) as run:
            self.assertIsNone(qa.select_source(self.question, sources))
        self.assertEqual(run.call_args.kwargs["allowed_responses"], ("S2", "S3", "NONE"))
        self.assertEqual(list(qa.direct_source_candidates(self.question, sources)), ["S2", "S3"])

    def test_definitions_and_quoted_named_claims_receive_direct_priority(self) -> None:
        definition = TextChunk("synthetic.pdf", 6, 2,
                               "A cache hit means the item is already cached.")
        named = TextChunk("synthetic.pdf", 9, 2,
                          'Claim "Journal Safety": Committed records survive recovery.')
        for question, direct in [
            ("What does a cache hit mean?", definition),
            ('According to Claim "Journal Safety", do committed records survive?', named),
        ]:
            with self.subTest(reference_kind=question.split()[0]):
                sources = {"S1": self.background, "S2": direct}
                self.assertEqual(qa.direct_source_candidates(question, sources), {"S2": direct})

    def test_no_direct_match_preserves_all_candidates_and_semantic_selection(self) -> None:
        sources = {"S1": self.background, "S2": self.statement}
        for question in ["What does replica freshness mean?", "According to Lemma 42, what holds?",
                         "How does the journal help recovery?"]:
            with self.subTest(question_kind=question.split()[0]):
                self.assertIs(qa.direct_source_candidates(question, sources), sources)
                with patch.object(qa, "generate_chat", return_value=generated("NONE")) as run:
                    self.assertIsNone(qa.select_source(question, sources))
                self.assertEqual(run.call_args.kwargs["allowed_responses"], ("S1", "S2", "NONE"))

    def test_matching_heading_is_not_a_grounding_bypass(self) -> None:
        with patch.object(qa, "generate_chat", side_effect=[
            generated("S2"), generated("Source: S2\nAnswer: Every record is indestructible."),
            generated("UNSUPPORTED"),
        ]):
            with self.assertRaises(qa.GroundingError):
                qa.answer_from_chunks(self.question, [self.background, self.statement])
        with patch.object(qa, "generate_chat", side_effect=[
            generated("S2"), generated(qa.INSUFFICIENT),
        ]) as run:
            result = qa.answer_from_chunks(self.question, [self.background, self.statement])
        self.assertEqual(result.citations, {})
        self.assertEqual(run.call_count, 2)

    def test_inline_heading_with_pdf_artifacts_is_retained_in_full_prompt(self) -> None:
        text = ("Earlier discussion mentions recovery: Theorem 7 "
                "(Journal durability) The jour- nal preserves committed records. "
                "Furthermore, the bound contains ∀ n > n₀ and 1 − e⁻ⁿ. "
                + "Supporting detail. " * 90)
        chunk = TextChunk("synthetic.pdf", 13, 3, text)
        sources = {"S1": chunk, "S2": self.background}
        self.assertEqual(qa.direct_source_candidates(self.question, sources), {"S1": chunk})
        with patch.object(qa, "generate_chat", return_value=generated("NONE")) as run:
            self.assertIsNone(qa.select_source(self.question, sources))
        data = json.loads(run.call_args.args[0][1]["content"])
        self.assertEqual(data["passages"], [{"id": "S1", "text": text}])
        self.assertEqual(run.call_args.kwargs["allowed_responses"], ("S1", "NONE"))
        self.assertEqual(run.call_args.kwargs["max_new_tokens"], 16)


if __name__ == "__main__":
    unittest.main()
