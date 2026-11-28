"""Support-review input and rejection regressions; no model or PDF required."""

import json
import unittest
from unittest.mock import patch

from agentic_llm_research_assistant.models.generation import GenerationResult
from agentic_llm_research_assistant.rag import question_answering as qa
from agentic_llm_research_assistant.rag.chunking import TextChunk


class SupportReviewTests(unittest.TestCase):
    def review(self, passage, answer, verdict):
        chunk = TextChunk("synthetic.pdf", 4, 2, passage)
        with patch.object(qa, "generate_chat", return_value=GenerationResult(
            verdict, "mock", "cpu"
        )) as run:
            result = qa.verify_answer_support(
                "Is the backup encrypted? Answer briefly and cite the source.",
                qa.PDFAnswer(answer, {"S2": chunk}),
            )
        payload = json.loads(run.call_args.args[0][1]["content"])
        self.assertEqual(payload["selected_passage"], passage)
        self.assertEqual(run.call_args.kwargs, {
            "max_new_tokens": 32, "local_files_only": True,
            "allowed_responses": ("SUPPORTED", "UNSUPPORTED", "UNCERTAIN"),
        })
        return result, payload, run.call_args.args[0][0]["content"]

    def test_explicit_support_uses_claim_only_and_positive_entailment_rule(self) -> None:
        accepted, data, prompt = self.review(
            "The backup is encrypted. The proof also establishes a storage bound.",
            "Yes, the backup is encrypted. [S2]", "SUPPORTED",
        )
        self.assertTrue(accepted)
        self.assertEqual(data["candidate_answer"], "Yes, the backup is encrypted.")
        self.assertIn("explicitly states", prompt)
        self.assertIn("need not", prompt)
        self.assertIn("omit necessary conditions", prompt)
        self.assertIn("their absence is not a reason to reject", prompt)

    def test_contradictory_claim_is_not_rewritten_or_accepted(self) -> None:
        accepted, data, _ = self.review(
            "The backup is encrypted.", "The backup is not encrypted. [S2]", "UNSUPPORTED",
        )
        self.assertFalse(accepted)
        self.assertEqual(data["candidate_answer"], "The backup is not encrypted.")

    def test_correct_claim_plus_unsupported_addition_remains_rejected(self) -> None:
        accepted, data, _ = self.review(
            "The backup is encrypted.",
            "The backup is encrypted. It can never be lost. [S2]", "UNSUPPORTED",
        )
        self.assertFalse(accepted)
        self.assertEqual(data["candidate_answer"],
                         "The backup is encrypted. It can never be lost.")

    def test_missing_evidence_and_dropped_conditions_remain_rejected(self) -> None:
        for passage in ["The backup is stored remotely.",
                        "If the encryption key is configured, the backup is encrypted."]:
            with self.subTest(evidence_kind="missing or conditional"):
                accepted, _, _ = self.review(
                    passage, "The backup is encrypted. [S2]", "UNSUPPORTED",
                )
                self.assertFalse(accepted)

    def test_ambiguous_review_is_an_error_not_acceptance(self) -> None:
        for verdict in ["UNCERTAIN", "UNSUP", "SUPPORTED or UNSUPPORTED"]:
            with self.subTest(verdict_kind="uncertain or malformed"):
                with self.assertRaises(qa.SupportCheckError):
                    self.review("The backup may be encrypted.",
                                "The backup is encrypted. [S2]", verdict)

    def test_notation_and_non_citation_brackets_are_preserved(self) -> None:
        answer = "P(success) approaches 1 as n grows; x[t] is bounded. [S2]"
        accepted, data, _ = self.review(
            "P(success) approaches 1 as n grows, and x[t] is bounded.", answer, "SUPPORTED",
        )
        self.assertTrue(accepted)
        self.assertEqual(data["candidate_answer"], answer.removesuffix(" [S2]"))

    def test_unknown_or_missing_citations_are_rejected_before_model_review(self) -> None:
        chunk = TextChunk("synthetic.pdf", 4, 2, "The backup is encrypted.")
        for answer, sources in [
            ("The backup is encrypted. [S99]", {"S2": chunk}),
            ("The backup is encrypted.", {"S2": chunk}),
            ("The backup is encrypted. [S2] [S3]", {"S2": chunk, "S3": chunk}),
        ]:
            with self.subTest(citation_kind="invalid or multiple"), \
                    patch.object(qa, "generate_chat") as run:
                with self.assertRaises(qa.CitationError):
                    qa.verify_answer_support("Is the backup encrypted?", qa.PDFAnswer(answer, sources))
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
