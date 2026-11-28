"""Exact-claim recovery is a source proposal, never permission to skip review."""

import json
import os
import unittest
from unittest.mock import patch

from agentic_llm_research_assistant.models.diagnostics import trace_attempt
from agentic_llm_research_assistant.models.generation import GenerationResult
from agentic_llm_research_assistant.rag import question_answering as qa
from agentic_llm_research_assistant.rag.chunking import TextChunk


def generated(text):
    return GenerationResult(text, "mock", "cpu")


class ExplicitClaimSelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.question = "According to Theorem 12, are Alpha and Beta durable? Answer in one sentence."
        self.direct = TextChunk("synthetic.pdf", 8, 3,
                                "Theorem 12 (Durability) The Alpha and Beta methods are durable.")
        self.background = TextChunk("synthetic.pdf", 2, 1, "Alpha and Beta use a journal.")

    def test_none_recovers_explicit_claim_then_drafts_and_reviews_only_that_source(self) -> None:
        with patch.object(qa, "generate_chat", side_effect=[
            generated("NONE"), generated("Source: S2\nAnswer: Alpha and Beta are durable."),
            generated("SUPPORTED"),
        ]) as run:
            result = qa.answer_from_chunks(self.question, [self.background, self.direct])
        self.assertIs(result.citations["S2"], self.direct)
        self.assertEqual(run.call_count, 3)
        draft = json.loads(run.call_args_list[1].args[0][1]["content"].split(
            "\n\nRESPONSE FORMAT", 1)[0])
        self.assertEqual(draft["evidence_passages"], [{"id": "S2", "text": self.direct.text}])
        review = json.loads(run.call_args_list[2].args[0][1]["content"])
        self.assertEqual(review["selected_passage"], self.direct.text)
        self.assertIn("explicit statement answering either yes or no", run.call_args_list[0].args[0][0]["content"])

    def test_overlap_negation_conditions_and_different_relations_do_not_recover(self) -> None:
        for body in [
            "Alpha and Beta are not durable.",
            "Alpha and Beta are durable if the journal survives.",
            "If the journal survives, Alpha and Beta are durable.",
            "Alpha and Beta are sometimes durable.",
            "Alpha preserves Beta's durable records.",
            "Whether Alpha and Beta are durable remains unknown.",
        ]:
            with self.subTest(body_type="unsupported or qualified"):
                chunk = TextChunk("synthetic.pdf", 8, 3, "Theorem 12 (Durability) " + body)
                self.assertIsNone(qa.explicit_claim_source(self.question, {"S1": chunk}))
                with patch.object(qa, "generate_chat", return_value=generated("NONE")) as run:
                    self.assertFalse(qa.answer_from_chunks(self.question, [chunk]).citations)
                run.assert_called_once()

    def test_ambiguous_references_conflicting_statements_and_conditional_titles_abstain(self) -> None:
        other = TextChunk("synthetic.pdf", 9, 1,
                          "Theorem 12 (Durability) Alpha and Beta are not durable.")
        conditional = TextChunk("synthetic.pdf", 9, 1,
                                "Theorem 12 (Durability under replication) Alpha and Beta are durable.")
        repeated = TextChunk("synthetic.pdf", 9, 1, self.direct.text + " " + self.direct.text)
        self.assertIsNone(qa.explicit_claim_source(self.question, {"S1": self.direct, "S2": other}))
        for chunk in [conditional, repeated, self.background]:
            self.assertIsNone(qa.explicit_claim_source(self.question, {"S1": chunk}))
        self.assertIsNone(qa.explicit_claim_source(
            "According to Theorem 12 and Lemma 3, are Alpha and Beta durable?",
            {"S1": self.direct},
        ))

    def test_equivalent_overlapping_statements_preserve_original_source_ids(self) -> None:
        duplicate = TextChunk("synthetic.pdf", 9, 1, self.direct.text)
        self.assertEqual(qa.explicit_claim_source(
            self.question, {"S4": duplicate, "S9": self.direct}), "S4")
        self.assertIsNone(qa.explicit_claim_source(
            "According to Theorem 12, are Alpha and Beta fast?", {"S4": duplicate}))

    def test_pdf_split_words_and_star_variants_match_without_domain_specific_rules(self) -> None:
        chunk = TextChunk("synthetic.pdf", 5, 2,
                          "Earlier result: Lemma 4 (Bound) The Gamma\u2217 and Delta algo- rithms are stable.")
        self.assertEqual(qa.explicit_claim_source(
            "According to Lemma 4, are Gamma* and Delta stable?", {"S3": chunk}), "S3")

    def test_recovered_source_does_not_bypass_citation_or_support_checks(self) -> None:
        for draft, verdict, expected in [
            ("Source: S99\nAnswer: A claim.", None, qa.CitationError),
            ("Source: S1\nAnswer: Every record is indestructible.", "UNSUPPORTED", qa.GroundingError),
            ("Source: S1\nAnswer: Alpha and Beta are durable.", "UNCERTAIN", qa.SupportCheckError),
        ]:
            outputs = [generated("NONE"), generated(draft)]
            if verdict is not None:
                outputs.append(generated(verdict))
            with self.subTest(stage=expected.__name__), patch.object(qa, "generate_chat", side_effect=outputs):
                with self.assertRaises(expected):
                    qa.answer_from_chunks(self.question, [self.direct])

    def test_malformed_selection_is_not_silently_recovered(self) -> None:
        with patch.object(qa, "generate_chat", return_value=generated("S99")), \
                patch.object(qa, "explicit_claim_source") as recover:
            with self.assertRaises(qa.CitationError):
                qa.answer_from_chunks(self.question, [self.direct])
        recover.assert_not_called()

    def test_recovery_trace_distinguishes_model_none_from_verified_text_proposal(self) -> None:
        with patch.dict(os.environ, {"PDF_QA_TRACE": "1"}), trace_attempt("semantic", 2), \
                patch.object(qa, "generate_chat", return_value=generated("NONE")), \
                self.assertLogs("uvicorn.error", level="INFO") as logs:
            self.assertEqual(qa.select_source(self.question, {"S2": self.direct}), "S2")
        text = "\n".join(record.getMessage() for record in logs.records)
        self.assertIn("stage=selection outcome=none", text)
        self.assertIn("stage=selection_fallback outcome=selected source_id=S2 page=8 chunk=3", text)
        self.assertNotIn(self.question, text)
        self.assertNotIn(self.direct.text, text)
        self.assertNotIn(self.direct.source_filename, text)


if __name__ == "__main__":
    unittest.main()
