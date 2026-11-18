"""Offline metric and reusable-index tests with controlled data only."""

import importlib.util
import io
import sys
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from agentic_llm_research_assistant.evaluation.retrieval import (
    RetrievalQuestion, first_supporting_rank, load_questions, summarize,
)
from agentic_llm_research_assistant.rag import bm25_retriever as bm25
from agentic_llm_research_assistant.rag import semantic_retriever as semantic
from agentic_llm_research_assistant.rag.chunking import TextChunk


class RetrievalEvaluationTests(unittest.TestCase):
    """Verify first-hit metrics, multiple labels, and one-time corpus indexing."""

    def setUp(self) -> None:
        self.chunks = [TextChunk("synthetic.pdf", page, 1, text) for page, text in
                       [(1, "alpha"), (2, "beta"), (3, "gamma")]]

    def test_hit(self) -> None:
        rank = first_supporting_rank(self.chunks, frozenset({(2, 1)}))
        self.assertEqual(rank, 2)
        self.assertEqual(summarize([rank]), (1.0, 0.5))

    def test_miss_including_support_below_cutoff(self) -> None:
        self.assertIsNone(first_supporting_rank(self.chunks, frozenset({(9, 1)})))
        ranked = [self.chunks[0]] * 5 + [self.chunks[1]]
        self.assertIsNone(first_supporting_rank(ranked, frozenset({(2, 1)})))
        self.assertEqual(summarize([None]), (0.0, 0.0))

    def test_multiple_acceptable_locations_use_first_rank(self) -> None:
        self.assertEqual(first_supporting_rank(
            self.chunks, frozenset({(2, 1), (3, 1)})
        ), 2)
        hit, mrr = summarize([1, None, 2])
        self.assertAlmostEqual(hit, 2 / 3)
        self.assertAlmostEqual(mrr, 0.5)

    def test_question_file_labels(self) -> None:
        path = Path(__file__).resolve().parents[1] / "evaluation" / "motion_planning_questions.json"
        cases = load_questions(path)
        self.assertEqual(len(cases), 3)
        self.assertEqual(cases[0].evidence, frozenset({(17, 2)}))
        self.assertEqual(cases[1].evidence, frozenset({(17, 2)}))
        self.assertEqual(cases[2].evidence, frozenset({(20, 2), (20, 3)}))

    def test_bm25_build_once_and_matches_existing_retriever(self) -> None:
        with patch.object(bm25, "BM25Okapi", wraps=bm25.BM25Okapi) as build:
            index = bm25.BM25Index(self.chunks)
            first = index.search("ALPHA!", 5)
            second = index.search("beta", 5)
            build.assert_called_once()
        self.assertEqual(first, bm25.search_chunks(self.chunks, "ALPHA!"))
        self.assertEqual(second, bm25.search_chunks(self.chunks, "beta"))

    def test_faiss_build_once_corpus_encoded_once_cached_only(self) -> None:
        model = Mock()
        model.encode.side_effect = [
            [[1, 0], [0, 1], [-1, 0]], [[1, 0]], [[0, 1]],
        ]
        module = types.ModuleType("sentence_transformers")
        module.SentenceTransformer = Mock(return_value=model)
        with (
            patch.dict(sys.modules, {"sentence_transformers": module}),
            patch.object(semantic.faiss, "IndexFlatIP",
                         wraps=semantic.faiss.IndexFlatIP) as build,
        ):
            index = semantic.SemanticIndex(self.chunks)
            first, second = index.search("first", 20), index.search("second", 20)
            build.assert_called_once_with(2)
        self.assertIs(first[0].chunk, self.chunks[0])
        self.assertIs(second[0].chunk, self.chunks[1])
        self.assertEqual(len(first), 3)
        self.assertEqual(model.encode.call_count, 3)
        self.assertEqual(model.encode.call_args_list[0].args[0], ["alpha", "beta", "gamma"])
        self.assertTrue(module.SentenceTransformer.call_args.kwargs["local_files_only"])
        self.assertEqual(module.SentenceTransformer.call_args.kwargs["device"], "cpu")

    def test_benchmark_loads_once_and_reuses_candidates(self) -> None:
        script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_retrieval.py"
        spec = importlib.util.spec_from_file_location("benchmark_cli", script)
        assert spec is not None and spec.loader is not None
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        questions = [RetrievalQuestion(query, frozenset({(1, 1)}))
                     for query in ["first", "second"]]
        b_index, s_index = Mock(), Mock()
        b_index.search.return_value = [bm25.BM25Result(self.chunks[0], 1)]
        s_index.search.return_value = [semantic.SemanticResult(self.chunks[0], 1)]
        output = io.StringIO()
        with (
            patch.object(sys, "argv", [str(script), "--pdf", "synthetic.pdf",
                                      "--questions", "synthetic.json"]),
            patch("agentic_llm_research_assistant.evaluation.retrieval.load_questions",
                  return_value=questions),
            patch("agentic_llm_research_assistant.rag.pdf_loader.load_pdf_pages",
                  return_value=[]) as load,
            patch("agentic_llm_research_assistant.rag.chunking.chunk_pages",
                  return_value=self.chunks) as chunk,
            patch.object(bm25, "BM25Index", return_value=b_index) as b_build,
            patch.object(semantic, "SemanticIndex", return_value=s_index) as s_build,
            redirect_stdout(output),
        ):
            self.assertEqual(cli.main(), 0)
        load.assert_called_once()
        chunk.assert_called_once_with([])
        b_build.assert_called_once_with(self.chunks)
        s_build.assert_called_once_with(self.chunks)
        for index in [b_index, s_index]:
            self.assertEqual(index.search.call_count, 2)
            for call in index.search.call_args_list:
                self.assertEqual(call.kwargs, {"top_k": 20})
        self.assertIn("Hit@5", output.getvalue())
        self.assertIn("MRR@5", output.getvalue())
        self.assertEqual(output.getvalue().count("1.0000   1.0000"), 3)


if __name__ == "__main__":
    unittest.main()
