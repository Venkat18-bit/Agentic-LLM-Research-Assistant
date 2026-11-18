"""Focused tests for overlapping, page-local word windows."""

import unittest

from agentic_llm_research_assistant.rag.chunking import chunk_pages
from agentic_llm_research_assistant.rag.pdf_loader import PDFPageRecord


class ChunkingTests(unittest.TestCase):
    """Check content coverage, overlap, provenance, and window termination."""

    def test_default_overlap_and_end_of_page(self) -> None:
        words = [f"word{i}" for i in range(360)]
        chunks = chunk_pages([PDFPageRecord("sample.pdf", 1, " ".join(words))])
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].text.split(), words[:200])
        self.assertEqual(chunks[1].text.split(), words[160:])
        self.assertEqual(chunks[0].text.split()[-40:], chunks[1].text.split()[:40])

    def test_pages_never_mix_and_chunk_numbers_restart(self) -> None:
        chunks = chunk_pages(
            [PDFPageRecord("a.pdf", 1, "a b c d e"),
             PDFPageRecord("b.pdf", 3, "x y z")],
            chunk_size=3,
            overlap=1,
        )
        self.assertEqual([chunk.text for chunk in chunks], ["a b c", "c d e", "x y z"])
        self.assertEqual([chunk.page_number for chunk in chunks], [1, 1, 3])
        self.assertEqual([chunk.chunk_number for chunk in chunks], [1, 2, 1])
        self.assertEqual([chunk.source_filename for chunk in chunks],
                         ["a.pdf", "a.pdf", "b.pdf"])

    def test_whitespace_zero_overlap_and_partial_final_chunk(self) -> None:
        chunks = chunk_pages(
            [PDFPageRecord("sample.pdf", 1, "a\tb\nc  d e")],
            chunk_size=3,
            overlap=0,
        )
        self.assertEqual([chunk.text for chunk in chunks], ["a b c", "d e"])

    def test_short_exact_and_empty_pages(self) -> None:
        for text, expected in [("", []), (" \n\t", []),
                               ("a b", ["a b"]), ("a b c", ["a b c"])]:
            with self.subTest(text=text):
                chunks = chunk_pages(
                    [PDFPageRecord("sample.pdf", 1, text)], chunk_size=3, overlap=1
                )
                self.assertEqual([chunk.text for chunk in chunks], expected)
        self.assertEqual(chunk_pages([]), [])

    def test_invalid_parameters(self) -> None:
        for size, overlap in [(0, 0), (-1, 0), (3, -1), (3, 3), (3, 4)]:
            with self.subTest(size=size, overlap=overlap):
                with self.assertRaises(ValueError):
                    chunk_pages([], chunk_size=size, overlap=overlap)


if __name__ == "__main__":
    unittest.main()
