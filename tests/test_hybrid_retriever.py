"""Offline RRF tests with controlled rankings and no embedding model loading."""

import importlib.util
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from agentic_llm_research_assistant.rag import hybrid_retriever as hybrid
from agentic_llm_research_assistant.rag.bm25_retriever import BM25Result
from agentic_llm_research_assistant.rag.chunking import TextChunk
from agentic_llm_research_assistant.rag.semantic_retriever import SemanticResult


class HybridRetrieverTests(unittest.TestCase):
    """Check score arithmetic, citation identity, stable ties, and fallbacks."""

    def setUp(self) -> None:
        self.a = TextChunk("paper.pdf", 1, 1, "alpha")
        self.b = TextChunk("paper.pdf", 3, 1, "beta")
        self.c = TextChunk("paper.pdf", 3, 2, "gamma")
        self.chunks = [self.a, self.b, self.c]

    def test_score_calculation_and_candidates(self) -> None:
        with (
            patch.object(hybrid.bm25_retriever, "search_chunks", return_value=[
                BM25Result(self.a, -2), BM25Result(self.b, -3)
            ]) as bm25,
            patch.object(hybrid.semantic_retriever, "search_chunks", return_value=[
                SemanticResult(self.b, 0.9), SemanticResult(self.c, 0.7)
            ]) as semantic,
        ):
            hits = hybrid.search_chunks(iter(self.chunks), "query", top_k=2)
        self.assertEqual([hit.chunk for hit in hits], [self.b, self.a])
        self.assertAlmostEqual(hits[0].score, 1 / 62 + 1 / 61)
        self.assertAlmostEqual(hits[1].score, 1 / 61)
        bm25.assert_called_once_with(self.chunks, "query", top_k=20)
        semantic.assert_called_once_with(self.chunks, "query", top_k=20)

    def test_deduplication_preserves_original_metadata(self) -> None:
        duplicate = TextChunk("paper.pdf", 1, 1, "copy")
        with (
            patch.object(hybrid.bm25_retriever, "search_chunks", return_value=[
                BM25Result(duplicate, 4), BM25Result(duplicate, 3)
            ]),
            patch.object(hybrid.semantic_retriever, "search_chunks", return_value=[
                SemanticResult(duplicate, 1)
            ]),
        ):
            hits = hybrid.search_chunks([self.a, duplicate], "query")
        self.assertEqual(len(hits), 1)
        self.assertIs(hits[0].chunk, self.a)
        self.assertAlmostEqual(hits[0].score, 2 / 61)
        self.assertEqual((hits[0].chunk.source_filename, hits[0].chunk.page_number,
                          hits[0].chunk.chunk_number), ("paper.pdf", 1, 1))

    def test_ties_follow_page_then_chunk_order(self) -> None:
        with (
            patch.object(hybrid.bm25_retriever, "search_chunks", return_value=[
                BM25Result(self.c, 5), BM25Result(self.b, 4), BM25Result(self.a, 3)
            ]),
            patch.object(hybrid.semantic_retriever, "search_chunks", return_value=[
                SemanticResult(self.a, 1), SemanticResult(self.b, 0.9),
                SemanticResult(self.c, 0.8)
            ]),
        ):
            hits = hybrid.search_chunks(list(reversed(self.chunks)), "query")
        # a and c have identical fused scores, despite different input order.
        self.assertEqual([hit.chunk for hit in hits], [self.a, self.c, self.b])
        with (
            patch.object(hybrid.bm25_retriever, "search_chunks",
                         return_value=[BM25Result(self.c, 1)]),
            patch.object(hybrid.semantic_retriever, "search_chunks",
                         return_value=[SemanticResult(self.b, 1)]),
        ):
            hits = hybrid.search_chunks(self.chunks, "query")
        self.assertEqual([hit.chunk for hit in hits], [self.b, self.c])

    def test_empty_rankings_and_large_top_k(self) -> None:
        for bm25_hits, semantic_hits in [
            ([], [SemanticResult(self.c, 0.5)]),
            ([BM25Result(self.a, 0)], []),
            ([], []),
        ]:
            with (
                self.subTest(bm25=bm25_hits, semantic=semantic_hits),
                patch.object(hybrid.bm25_retriever, "search_chunks",
                             return_value=bm25_hits) as bm25,
                patch.object(hybrid.semantic_retriever, "search_chunks",
                             return_value=semantic_hits) as semantic,
            ):
                hits = hybrid.search_chunks(self.chunks, "query", top_k=30)
                expected = bm25_hits or semantic_hits
                self.assertEqual([hit.chunk for hit in hits],
                                 [hit.chunk for hit in expected])
                if hits:
                    self.assertAlmostEqual(hits[0].score, 1 / 61)
                bm25.assert_called_once_with(self.chunks, "query", top_k=30)
                semantic.assert_called_once_with(self.chunks, "query", top_k=30)

    def test_empty_inputs_and_validation_skip_retrievers(self) -> None:
        with (
            patch.object(hybrid.bm25_retriever, "search_chunks") as bm25,
            patch.object(hybrid.semantic_retriever, "search_chunks") as semantic,
        ):
            self.assertEqual(hybrid.search_chunks([], "query"), [])
            self.assertEqual(hybrid.search_chunks(self.chunks, " \t\n"), [])
            for top_k in [0, -1]:
                with self.assertRaisesRegex(ValueError, "top_k must be positive"):
                    hybrid.search_chunks([], "", top_k=top_k)
            bm25.assert_not_called()
            semantic.assert_not_called()

    def test_cli_labels_rrf_and_citations(self) -> None:
        script = Path(__file__).resolve().parents[1] / "scripts" / "search_pdf.py"
        spec = importlib.util.spec_from_file_location("hybrid_search_cli", script)
        assert spec is not None and spec.loader is not None
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        output = io.StringIO()
        with (
            patch.object(sys, "argv", [str(script), "--pdf", "paper.pdf",
                                      "--query", "query", "--method", "hybrid"]),
            patch("agentic_llm_research_assistant.rag.pdf_loader.load_pdf_pages",
                  return_value=[]),
            patch.object(hybrid, "search_chunks",
                         return_value=[hybrid.HybridResult(self.b, 1 / 61)]),
            redirect_stdout(output),
        ):
            self.assertEqual(cli.main(), 0)
        self.assertIn("Rank 1 | RRF score: 0.016393", output.getvalue())
        self.assertIn("Source: paper.pdf | PDF page 3 | Chunk 1", output.getvalue())
        self.assertIn("beta", output.getvalue())


if __name__ == "__main__":
    unittest.main()
