"""Synthetic keyword retrieval tests without external data or model artifacts."""

import unittest

from agentic_llm_research_assistant.rag.bm25_retriever import search_chunks, tokenize
from agentic_llm_research_assistant.rag.chunking import TextChunk


class BM25RetrieverTests(unittest.TestCase):
    """Verify ranking, citation provenance, and token-overlap hit eligibility."""

    def test_relevance_ranking_and_top_k(self) -> None:
        chunks = [
            TextChunk("paper.pdf", 1, 1, "neural training"),
            TextChunk("paper.pdf", 3, 2, "neural neural neural training"),
            TextChunk("paper.pdf", 4, 1, "gardens flowers"),
            TextChunk("paper.pdf", 5, 1, "ocean waves"),
            TextChunk("paper.pdf", 6, 1, "pasta sauce"),
        ]
        hits = search_chunks(chunks, "NEURAL!", top_k=1)
        self.assertEqual(len(hits), 1)
        self.assertIs(hits[0].chunk, chunks[1])
        all_hits = search_chunks(chunks, "neural")
        self.assertEqual(len(all_hits), 2)
        self.assertGreater(all_hits[0].score, all_hits[1].score)

    def test_original_chunk_and_citation_metadata(self) -> None:
        chunk = TextChunk("study.pdf", 3, 2, "Quantum, computing!")
        hit = search_chunks([chunk], "QUANTUM")[0]
        self.assertIs(hit.chunk, chunk)
        self.assertEqual(
            (hit.chunk.source_filename, hit.chunk.page_number, hit.chunk.chunk_number),
            ("study.pdf", 3, 2),
        )
        self.assertIsInstance(hit.score, float)

    def test_case_and_punctuation_use_same_tokens(self) -> None:
        self.assertEqual(tokenize("Hybrid-RAG, BM25_test!"),
                         ["hybrid", "rag", "bm25", "test"])
        chunk = TextChunk("a.pdf", 1, 1, "Hybrid-RAG, works!")
        self.assertEqual(len(search_chunks([chunk], "RAG?")), 1)

    def test_no_matches_empty_inputs_and_blank_queries(self) -> None:
        chunks = [TextChunk("a.pdf", 1, 1, "quantum computing")]
        for query in ["", " \n\t", "!!!", "gardening"]:
            with self.subTest(query=query):
                self.assertEqual(search_chunks(chunks, query), [])
        self.assertEqual(search_chunks([], "quantum"), [])
        self.assertEqual(search_chunks([TextChunk("a.pdf", 1, 1, "!!!")], "x"), [])

    def test_zero_score_match_is_kept_and_nonmatch_excluded(self) -> None:
        chunks = [TextChunk("a.pdf", 1, 1, "alpha"),
                  TextChunk("a.pdf", 2, 1, "beta")]
        hits = search_chunks(chunks, "alpha")
        self.assertEqual(len(hits), 1)
        self.assertIs(hits[0].chunk, chunks[0])
        self.assertEqual(hits[0].score, 0.0)

    def test_negative_score_matches_and_stable_ties(self) -> None:
        chunks = [TextChunk("a.pdf", page, 1, "alpha") for page in [1, 3, 4]]
        hits = search_chunks(chunks, "alpha", top_k=2)
        self.assertEqual([hit.chunk.page_number for hit in hits], [1, 3])
        self.assertTrue(all(hit.score < 0 for hit in hits))

    def test_invalid_top_k(self) -> None:
        for top_k in [0, -1]:
            with self.subTest(top_k=top_k):
                with self.assertRaisesRegex(ValueError, "top_k must be positive"):
                    search_chunks([], "", top_k=top_k)


if __name__ == "__main__":
    unittest.main()
