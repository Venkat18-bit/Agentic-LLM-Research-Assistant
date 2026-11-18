"""Offline semantic ranking tests using real FAISS and controlled embeddings."""

import importlib.util
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, call, patch

import numpy as np

from agentic_llm_research_assistant.rag import semantic_retriever as semantic
from agentic_llm_research_assistant.rag.chunking import TextChunk


class SemanticRetrieverTests(unittest.TestCase):
    """Verify cosine ranking, metadata, and lazy loading without downloading."""

    def test_faiss_ranking_cosine_metadata_and_top_k_cap(self) -> None:
        chunks = [TextChunk("paper.pdf", page, 2, f"text {page}")
                  for page in [1, 3, 4]]
        model = Mock()
        # Deliberately unnormalized float64 inputs exercise float32 normalization.
        model.encode.side_effect = [
            np.array([[0, 4], [3, 0], [-2, 0]], dtype=np.float64),
            np.array([[5, 0]], dtype=np.float64),
        ]
        with patch.object(semantic, "_load_model", return_value=model):
            hits = semantic.search_chunks(chunks, "question", top_k=20)
        self.assertEqual(len(hits), 3)
        self.assertEqual([hit.chunk.page_number for hit in hits], [3, 1, 4])
        np.testing.assert_allclose([hit.score for hit in hits], [1, 0, -1])
        self.assertIs(hits[0].chunk, chunks[1])
        self.assertEqual(hits[0].chunk.source_filename, "paper.pdf")
        self.assertEqual(hits[0].chunk.chunk_number, 2)
        kwargs = dict(device="cpu", convert_to_numpy=True, normalize_embeddings=True,
                      precision="float32", show_progress_bar=False)
        self.assertEqual(model.encode.call_args_list, [
            call(["text 1", "text 3", "text 4"], **kwargs), call(["question"], **kwargs)
        ])

    def test_top_k_limits_results(self) -> None:
        chunks = [TextChunk("a.pdf", i, 1, "text") for i in [1, 2]]
        model = Mock()
        model.encode.side_effect = [[[0, 1], [1, 0]], [[1, 0]]]
        with patch.object(semantic, "_load_model", return_value=model):
            hits = semantic.search_chunks(chunks, "query", top_k=1)
        self.assertEqual(len(hits), 1)
        self.assertIs(hits[0].chunk, chunks[1])

    def test_empty_inputs_skip_model_loading(self) -> None:
        with patch.object(semantic, "_load_model") as load:
            self.assertEqual(semantic.search_chunks([], "query"), [])
            self.assertEqual(semantic.search_chunks(
                [TextChunk("a.pdf", 1, 1, "text")], " \n\t"), [])
            load.assert_not_called()

    def test_invalid_top_k_skips_model_loading(self) -> None:
        with patch.object(semantic, "_load_model") as load:
            for top_k in [0, -1]:
                with self.subTest(top_k=top_k):
                    with self.assertRaisesRegex(ValueError, "top_k must be positive"):
                        semantic.search_chunks([], "", top_k=top_k)
            load.assert_not_called()

    def test_cache_is_workspace_local_and_ignored(self) -> None:
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(semantic.CACHE_DIR, root / "hf_cache")
        self.assertIn("/hf_cache/", (root / ".gitignore").read_text().splitlines())

    def test_semantic_cli_labels_scores_and_preserves_citations(self) -> None:
        from agentic_llm_research_assistant.rag.pdf_loader import PDFPageRecord

        script = Path(__file__).resolve().parents[1] / "scripts" / "search_pdf.py"
        spec = importlib.util.spec_from_file_location("search_pdf_cli", script)
        assert spec is not None and spec.loader is not None
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        model = Mock()
        model.encode.side_effect = [[[0, 1], [1, 0]], [[1, 0]]]
        output = io.StringIO()
        with (
            patch.object(sys, "argv", [str(script), "--pdf", "synthetic.pdf",
                                      "--query", "meaning", "--method", "semantic"]),
            patch("agentic_llm_research_assistant.rag.pdf_loader.load_pdf_pages",
                  return_value=[PDFPageRecord("synthetic.pdf", 1, "First page"),
                                PDFPageRecord("synthetic.pdf", 3, "Third page")]),
            patch.object(semantic, "_load_model", return_value=model),
            redirect_stdout(output),
        ):
            self.assertEqual(cli.main(), 0)
        self.assertIn("Rank 1 | Cosine similarity: 1.000000", output.getvalue())
        self.assertIn("Source: synthetic.pdf | PDF page 3 | Chunk 1", output.getvalue())
        self.assertIn("Third page", output.getvalue())


if __name__ == "__main__":
    unittest.main()
