"""Offline QA regression through shared retrieval, mocked scoring, and generation."""

import importlib.util
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from agentic_llm_research_assistant.models.generation import GenerationResult
from agentic_llm_research_assistant.rag import hybrid_reranked_retriever as retrieval
from agentic_llm_research_assistant.rag import question_answering as qa
from agentic_llm_research_assistant.rag.bm25_retriever import BM25Result
from agentic_llm_research_assistant.rag.chunking import TextChunk
from agentic_llm_research_assistant.rag.reranking import CrossEncoderReranker
from agentic_llm_research_assistant.rag.semantic_retriever import SemanticResult


class HybridRerankedQATests(unittest.TestCase):
    """Source IDs must reflect reranked order, not original candidate order."""

    def setUp(self) -> None:
        support = patch.object(qa, "verify_answer_support", return_value=True)
        support.start()
        self.addCleanup(support.stop)
        selection = patch.object(qa, "select_source", return_value="S2")
        self.selection = selection.start()
        self.addCleanup(selection.stop)

    def test_generator_evidence_order_and_model_selected_source_mapping(self) -> None:
        chunks = [TextChunk("paper.pdf", page, number, text) for page, number, text in
                  [(1, 1, "First candidate"), (17, 2, "Definition passage"),
                   (20, 3, "Theorem passage")]]
        bm25, semantic = Mock(), Mock()
        bm25.search.return_value = [BM25Result(c, 1) for c in chunks]
        semantic.search.return_value = [SemanticResult(c, 1) for c in chunks]
        scorer = Mock()
        scorer.predict.return_value = [0, 3, 2]
        script = Path(__file__).resolve().parents[1] / "scripts" / "ask_pdf.py"
        spec = importlib.util.spec_from_file_location("reranked_qa_cli", script)
        assert spec is not None and spec.loader is not None
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        output = io.StringIO()
        with (
            patch.object(sys, "argv", [str(script), "--pdf", "paper.pdf",
                "--question", "Question?", "--method", "hybrid_reranked", "--top-k", "2"]),
            patch("agentic_llm_research_assistant.rag.pdf_loader.load_pdf_pages",
                  return_value=[]),
            patch("agentic_llm_research_assistant.rag.chunking.chunk_pages",
                  return_value=chunks),
            patch.object(retrieval, "BM25Index", return_value=bm25),
            patch.object(retrieval, "SemanticIndex", return_value=semantic),
            patch.object(retrieval, "CrossEncoderReranker",
                         return_value=CrossEncoderReranker(scorer)),
            patch.object(qa, "generate_chat", return_value=GenerationResult(
                "Source: S2\nAnswer: A theorem claim.", "mock", "cpu"
            )) as generate,
            redirect_stdout(output),
        ):
            self.assertEqual(cli.main(), 0)
        payload = json.loads(generate.call_args.args[0][1]["content"].split(
            "\n\nRESPONSE FORMAT", 1)[0])
        self.assertEqual(payload["evidence_passages"], [
            {"id": "S2", "text": "Theorem passage"},
        ])
        selected_sources = self.selection.call_args.args[1]
        self.assertEqual([chunk.text for chunk in selected_sources.values()],
                         ["Definition passage", "Theorem passage"])
        self.assertIn("A theorem claim. [S2]", output.getvalue())
        self.assertIn("[S2] paper.pdf | PDF page 20 | Chunk 3", output.getvalue())
        bm25.search.assert_called_once_with("Question?", top_k=20)
        semantic.search.assert_called_once_with("Question?", top_k=20)
        scorer.predict.assert_called_once()

    def test_qa_and_benchmark_shared_ranking_at_five(self) -> None:
        chunks = [TextChunk("paper.pdf", i, 1, f"text {i}") for i in range(1, 24)]
        b_hits = [BM25Result(c, 1) for c in chunks[:20]]
        s_hits = [SemanticResult(c, 1) for c in chunks[:20]]
        scorer = Mock()
        scorer.predict.return_value = list(range(20))
        expected = retrieval.rerank_hybrid(
            chunks, "q", b_hits, s_hits, CrossEncoderReranker(scorer), top_k=5
        )
        bm25, semantic = Mock(), Mock()
        bm25.search.return_value, semantic.search.return_value = b_hits, s_hits
        with (
            patch.object(retrieval, "BM25Index", return_value=bm25),
            patch.object(retrieval, "SemanticIndex", return_value=semantic),
            patch.object(retrieval, "CrossEncoderReranker",
                         return_value=CrossEncoderReranker(scorer)),
        ):
            actual = retrieval.search_chunks(chunks, "q", top_k=5)
        self.assertEqual(actual, expected.hits)
        self.assertEqual(len(expected.candidates), 20)

    def test_empty_inputs_skip_indexes_and_reranker(self) -> None:
        with (
            patch.object(retrieval, "BM25Index") as bm25,
            patch.object(retrieval, "SemanticIndex") as semantic,
            patch.object(retrieval, "CrossEncoderReranker") as reranker,
        ):
            self.assertEqual(retrieval.search_chunks([], "q"), [])
            self.assertEqual(retrieval.search_chunks(
                [TextChunk("a.pdf", 1, 1, "text")], " \t"), [])
            with self.assertRaises(ValueError):
                retrieval.search_chunks([], "q", top_k=0)
            bm25.assert_not_called()
            semantic.assert_not_called()
            reranker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
