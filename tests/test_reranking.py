"""Offline cross-encoder and benchmark tests using controlled scorers."""

import importlib.util
import io
import sys
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from agentic_llm_research_assistant.evaluation.retrieval import RetrievalQuestion
from agentic_llm_research_assistant.rag.chunking import TextChunk
from agentic_llm_research_assistant.rag.hybrid_retriever import HybridResult
from agentic_llm_research_assistant.rag.reranking import (
    CACHE_DIR, MODEL_ID, CrossEncoderReranker,
)


class RerankingTests(unittest.TestCase):
    """Check ordering, ties, provenance, lazy reuse, and benchmark isolation."""

    def setUp(self) -> None:
        self.candidates = [HybridResult(
            TextChunk("paper.pdf", page, 2, f"full passage {page} " * 80), 1 / 61
        ) for page in [1, 3, 17]]

    def test_ordering_metadata_and_single_batch_full_text(self) -> None:
        scorer = Mock()
        scorer.predict.return_value = [-2, 0, 4]
        hits = CrossEncoderReranker(scorer).rerank("question", self.candidates, top_k=2)
        self.assertEqual([hit.chunk.page_number for hit in hits], [17, 3])
        self.assertIs(hits[0].chunk, self.candidates[2].chunk)
        self.assertEqual(hits[0].chunk.source_filename, "paper.pdf")
        self.assertEqual(hits[0].chunk.chunk_number, 2)
        self.assertEqual(hits[0].score, 4)
        scorer.predict.assert_called_once_with(
            [("question", hit.chunk.text) for hit in self.candidates],
            batch_size=3, show_progress_bar=False, convert_to_numpy=True,
        )

    def test_ties_preserve_fused_order_and_cap_results(self) -> None:
        scorer = Mock()
        scorer.predict.return_value = [1, 1, 1]
        hits = CrossEncoderReranker(scorer).rerank("q", self.candidates, top_k=10)
        self.assertEqual([hit.chunk for hit in hits],
                         [hit.chunk for hit in self.candidates])

    def test_empty_candidates_skip_scorer(self) -> None:
        scorer = Mock()
        self.assertEqual(CrossEncoderReranker(scorer).rerank("q", []), [])
        scorer.predict.assert_not_called()
        self.assertEqual(CrossEncoderReranker().rerank("q", []), [])

    def test_lazy_cpu_model_reused_across_questions(self) -> None:
        module = types.ModuleType("sentence_transformers")
        scorer = Mock()
        scorer.predict.return_value = [1, 2, 3]
        module.CrossEncoder = Mock(return_value=scorer)
        with patch.dict(sys.modules, {"sentence_transformers": module}):
            reranker = CrossEncoderReranker()
            reranker.rerank("first", self.candidates)
            reranker.rerank("second", self.candidates)
        module.CrossEncoder.assert_called_once_with(
            MODEL_ID, device="cpu", cache_folder=str(CACHE_DIR), trust_remote_code=False
        )
        self.assertEqual(scorer.predict.call_count, 2)

    def test_invalid_scores_rejected(self) -> None:
        for scores in [[1], [1, float("nan"), 2]]:
            scorer = Mock()
            scorer.predict.return_value = scores
            with self.assertRaisesRegex(ValueError, "one finite score"):
                CrossEncoderReranker(scorer).rerank("q", self.candidates)

    def test_benchmark_fourth_method_candidate_reporting_and_baselines(self) -> None:
        script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_retrieval.py"
        spec = importlib.util.spec_from_file_location("rerank_benchmark_cli", script)
        assert spec is not None and spec.loader is not None
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        chunks = [TextChunk("paper.pdf", i, 1, f"text {i}") for i in range(1, 22)]
        from agentic_llm_research_assistant.rag.bm25_retriever import BM25Result
        from agentic_llm_research_assistant.rag.semantic_retriever import SemanticResult

        b_index, s_index = Mock(), Mock()
        b_index.search.return_value = [BM25Result(c, 1) for c in chunks[:20]]
        s_index.search.return_value = [SemanticResult(c, 1) for c in chunks[:20]]
        scorer = Mock()
        scorer.predict.return_value = [0] * 5 + [10] + [0] * 14
        questions = [RetrievalQuestion("present", frozenset({(6, 1)})),
                     RetrievalQuestion("absent", frozenset({(21, 1)}))]
        outputs = []
        for enabled in [False, True]:
            output = io.StringIO()
            with (
                patch.object(sys, "argv", [str(script), "--pdf", "paper.pdf",
                    "--questions", "questions.json"] + (["--rerank"] if enabled else [])),
                patch("agentic_llm_research_assistant.evaluation.retrieval.load_questions",
                      return_value=questions),
                patch("agentic_llm_research_assistant.rag.pdf_loader.load_pdf_pages",
                      return_value=[]),
                patch("agentic_llm_research_assistant.rag.chunking.chunk_pages",
                      return_value=chunks),
                patch("agentic_llm_research_assistant.rag.bm25_retriever.BM25Index",
                      return_value=b_index),
                patch("agentic_llm_research_assistant.rag.semantic_retriever.SemanticIndex",
                      return_value=s_index),
                patch("agentic_llm_research_assistant.rag.reranking.CrossEncoderReranker",
                      return_value=CrossEncoderReranker(scorer)) as build,
                redirect_stdout(output),
            ):
                self.assertEqual(cli.main(), 0)
                self.assertEqual(build.call_count, int(enabled))
            outputs.append(output.getvalue())
        baseline_lines = lambda text: [line for line in text.splitlines()
            if any(line.startswith(prefix) for prefix in
                   ["  bm25:", "  semantic:", "  hybrid:", "bm25 ", "semantic ", "hybrid "])]
        self.assertEqual(baseline_lines(outputs[0]), baseline_lines(outputs[1]))
        self.assertIn("before reranking: yes", outputs[1])
        self.assertIn("before reranking: no (candidate miss)", outputs[1])
        self.assertIn("hybrid_reranked: 1", outputs[1])
        self.assertIn("hybrid_reranked: miss", outputs[1])
        self.assertEqual(scorer.predict.call_count, 2)


if __name__ == "__main__":
    unittest.main()
