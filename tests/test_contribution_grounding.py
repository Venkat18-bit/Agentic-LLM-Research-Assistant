"""Synthetic regressions for contribution intent, prior work, and method identities."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agentic_llm_research_assistant.agents import pdf_workflow as graph
from agentic_llm_research_assistant.models.generation import GenerationResult
from agentic_llm_research_assistant.rag import question_answering as qa
from agentic_llm_research_assistant.rag.chunking import TextChunk
from agentic_llm_research_assistant.rag.reranking import RerankedResult
from agentic_llm_research_assistant.rag.semantic_retriever import SemanticResult


def output(text):
    return GenerationResult(text, "synthetic", "cpu")


class ContributionGroundingTests(unittest.TestCase):
    def setUp(self):
        self.question = "What are the three new sampling-based motion planning algorithms introduced in the paper?"
        self.background = TextChunk("synthetic.pdf", 2, 4,
            "PRM and RRT are established sampling-based algorithms. Prior work studies their variants.")
        # Original synthetic wording and arbitrary coordinates; not a PDF quotation.
        self.proposal = TextChunk("synthetic.pdf", 8, 2,
            "New algorithms are proposed, i.e., PRM*, RRG, and RRT*. These are this work's three contributions.")

    def test_contribution_queries_are_general_and_do_not_rewrite_unrelated_questions(self):
        self.assertEqual(qa.contribution_queries(self.question),
                         ("newly proposed algorithms contributions", "we propose new algorithms"))
        self.assertEqual(qa.contribution_queries("Which novel methods does this study introduce?"),
                         ("newly proposed methods contributions", "we propose new methods"))
        for question in ("What does completeness mean in this paper?", "What is the complexity of the new algorithm in the paper?",
                         "Which established algorithms are discussed in the paper?", "Which new algorithms were introduced in earlier work?"):
            self.assertIsNone(qa.contribution_queries(question))

    def test_explicit_proposal_is_preferred_over_high_ranked_background_without_changing_ids(self):
        sources = {"S1": self.background, "S2": self.proposal}
        self.assertEqual(qa.direct_source_candidates(self.question, sources), {"S2": self.proposal})
        self.assertEqual(list(sources), ["S1", "S2"])
        alternate = TextChunk("synthetic.pdf", 9, 1, "This study introduces three new routing methods.")
        self.assertEqual(qa.direct_source_candidates(self.question, {"S7": alternate}), {"S7": alternate})
        self.assertEqual(qa.direct_source_candidates(self.question, {"S1": self.background}), {"S1": self.background})

    def test_proposal_cue_never_selects_a_source_or_bypasses_abstention(self):
        with patch.object(qa, "generate_chat", return_value=output("NONE")) as generate:
            result = qa.answer_from_chunks(self.question, [self.background, self.proposal])
        self.assertFalse(result.citations)
        generate.assert_called_once()
        self.assertEqual(generate.call_args.kwargs["allowed_responses"], ("S2", "NONE"))

    def test_complete_variant_names_are_cited_to_selected_proposal_only(self):
        with patch.object(qa, "generate_chat", side_effect=[output("S2"),
                output("Source: S2\nAnswer: The new algorithms are PRM*, RRG, and RRT*."), output("SUPPORTED")]) as generate:
            result = qa.answer_from_chunks(self.question, [self.background, self.proposal])
        self.assertEqual(result.citations, {"S2": self.proposal})
        self.assertEqual((result.citations["S2"].page_number, result.citations["S2"].chunk_number), (8, 2))
        selection = generate.call_args_list[0].args[0]
        self.assertIn("established methods", selection[0]["content"])
        drafting = generate.call_args_list[1].args[0]
        data = json.loads(drafting[1]["content"].split("\n\nRESPONSE FORMAT", 1)[0])
        self.assertEqual(data["question"], self.question)
        self.assertEqual(data["evidence_passages"], [{"id": "S2", "text": self.proposal.text}])
        self.assertIn("including stars and suffixes", drafting[0]["content"])
        review = generate.call_args_list[2].args[0]
        self.assertIn("established baselines", review[0]["content"])
        self.assertIn("all required items", review[0]["content"])
        self.assertEqual(json.loads(review[1]["content"])["selected_passage"], self.proposal.text)

    def test_wrong_baselines_missing_items_and_unknown_citations_remain_rejected(self):
        for answer in ("The new algorithms are PRM and RRT and their variants.", "The new algorithms are PRM* and RRT*."):
            with self.subTest(answer=answer), patch.object(qa, "generate_chat", side_effect=[output("S1"),
                    output("Source: S1\nAnswer: " + answer), output("UNSUPPORTED")]):
                with self.assertRaises(qa.GroundingError):
                    qa.answer_from_chunks(self.question, [self.background])
        with patch.object(qa, "generate_chat", side_effect=[output("S1"), output("Source: S99\nAnswer: A claim.")]) as generate:
            with self.assertRaises(qa.CitationError):
                qa.answer_from_chunks(self.question, [self.proposal])
        self.assertEqual(generate.call_count, 2)

    def test_workflow_uses_intent_queries_but_original_question_for_generation_and_fallback(self):
        with patch.object(graph, "load_pdf_pages", return_value=[]), \
                patch.object(graph, "chunk_pages", return_value=[self.background, self.proposal]), \
                patch.object(graph.hybrid_reranked_retriever, "search_chunks", return_value=[]) as primary, \
                patch.object(graph.semantic_retriever, "search_chunks", return_value=[SemanticResult(self.proposal, .8)]) as fallback, \
                patch.object(qa, "generate_chat", side_effect=[output("S1"),
                    output("Source: S1\nAnswer: The new algorithms are PRM*, RRG, and RRT*."), output("SUPPORTED")]) as generate:
            result = graph.run_pdf_workflow("synthetic.pdf", self.question)
        self.assertTrue(result.fallback_used)
        self.assertEqual(primary.call_args.args[1], "newly proposed algorithms contributions")
        self.assertEqual(fallback.call_args.args[1], "we propose new algorithms")
        self.assertEqual(primary.call_args.kwargs, {"top_k": 5})
        self.assertEqual(json.loads(generate.call_args_list[0].args[0][1]["content"])["question"], self.question)
        self.assertEqual(result.answer.citations["S1"], self.proposal)

    def test_prepared_document_uses_same_query_and_keeps_original_citation_metadata(self):
        prepared = SimpleNamespace(chunks=[self.proposal], search_reranked=Mock(return_value=[RerankedResult(self.proposal, 1)]))
        with patch.object(graph, "load_pdf_pages") as load, patch.object(qa, "generate_chat", side_effect=[output("S1"),
                output("Source: S1\nAnswer: The new algorithms are PRM*, RRG, and RRT*."), output("SUPPORTED")]):
            result = graph.run_pdf_workflow("synthetic.pdf", self.question, prepared=prepared)
        load.assert_not_called()
        prepared.search_reranked.assert_called_once_with("newly proposed algorithms contributions", 5)
        self.assertFalse(result.fallback_used)
        self.assertEqual(result.answer.citations["S1"], self.proposal)


if __name__ == "__main__":
    unittest.main()
