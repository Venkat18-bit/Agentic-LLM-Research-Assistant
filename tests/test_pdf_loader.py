"""Exercise PDF extraction with small synthetic documents only."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from agentic_llm_research_assistant.rag.pdf_loader import PDFLoadError, load_pdf_pages
from agentic_llm_research_assistant.rag.chunking import chunk_pages


class PDFLoaderTests(unittest.TestCase):
    """Verify page provenance and actionable failures without external PDFs."""

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "synthetic.pdf"

    def write_pdf(self, texts: list[str], *, encrypted: bool = False) -> None:
        """Build minimal Helvetica text pages and blank pages entirely locally."""
        writer = PdfWriter()
        for text in texts:
            page = writer.add_blank_page(width=300, height=300)
            if not text:
                continue
            font = DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            })
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
            })
            content = DecodedStreamObject()
            content.set_data(f"BT /F1 12 Tf 20 260 Td ({text}) Tj ET".encode("ascii"))
            page[NameObject("/Contents")] = content
        if encrypted:
            writer.encrypt("synthetic-password", algorithm="RC4-128")
        with self.path.open("wb") as stream:
            writer.write(stream)

    def test_blank_middle_page_preserves_pdf_positions(self) -> None:
        self.write_pdf(["First page", "", "Third page"])
        records = load_pdf_pages(self.path)
        self.assertEqual([record.page_number for record in records], [1, 3])
        self.assertEqual([record.text for record in records], ["First page", "Third page"])
        self.assertEqual([record.source_filename for record in records],
                         ["synthetic.pdf", "synthetic.pdf"])
        chunks = chunk_pages(records)
        self.assertEqual([chunk.page_number for chunk in chunks], [1, 3])
        self.assertEqual([chunk.chunk_number for chunk in chunks], [1, 1])
        self.assertEqual([chunk.text for chunk in chunks], ["First page", "Third page"])

    def test_blank_document_has_no_text_records(self) -> None:
        self.write_pdf(["", ""])
        self.assertEqual(load_pdf_pages(self.path), [])

    def test_missing_file_has_clear_error(self) -> None:
        with self.assertRaisesRegex(PDFLoadError, "file not found"):
            load_pdf_pages(self.path)

    def test_unreadable_file_has_clear_error(self) -> None:
        with patch.object(Path, "open", side_effect=PermissionError("denied")):
            with self.assertRaisesRegex(PDFLoadError, "permission denied"):
                load_pdf_pages(self.path)

    def test_encrypted_file_has_clear_error(self) -> None:
        self.write_pdf(["Private text"], encrypted=True)
        with self.assertRaisesRegex(PDFLoadError, "Encrypted PDF"):
            load_pdf_pages(self.path)

    def test_invalid_file_has_clear_error(self) -> None:
        self.path.write_bytes(b"Not a PDF")
        with self.assertRaisesRegex(PDFLoadError, "Cannot read PDF"):
            load_pdf_pages(self.path)

    def test_search_cli_metadata_no_hits_and_invalid_top_k(self) -> None:
        """Verify keyword search through the synthetic PDF loading pipeline."""
        self.write_pdf(["Neural networks", "", "Quantum computing"])
        script = Path(__file__).resolve().parents[1] / "scripts" / "search_pdf.py"

        def search(query: str, top_k: str = "5") -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [sys.executable, "-B", str(script), "--pdf", str(self.path),
                 "--query", query, "--top-k", top_k],
                capture_output=True, text=True, check=False,
            )

        hit = search("QUANTUM!")
        self.assertEqual(hit.returncode, 0, hit.stderr)
        self.assertIn("Rank 1 | Score:", hit.stdout)
        self.assertIn("Source: synthetic.pdf | PDF page 3 | Chunk 1", hit.stdout)
        self.assertIn("Quantum computing", hit.stdout)
        missing = search("gardens")
        self.assertEqual(missing.returncode, 0, missing.stderr)
        self.assertIn("No matches found", missing.stdout)
        invalid = search("quantum", "0")
        self.assertEqual(invalid.returncode, 2)
        self.assertIn("--top-k must be positive", invalid.stderr)

    def test_cli_reports_pages_ocr_and_file_errors(self) -> None:
        """Check the user-facing command against synthetic inputs."""
        script = Path(__file__).resolve().parents[1] / "scripts" / "inspect_pdf.py"

        def inspect() -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [sys.executable, "-B", str(script), "--pdf", str(self.path)],
                capture_output=True,
                text=True,
                check=False,
            )

        missing = inspect()
        self.assertEqual(missing.returncode, 1)
        self.assertIn("file not found", missing.stderr)
        self.write_pdf(["First page", "", "Third page", "Fourth", "Fifth"])
        result = inspect()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Filename: synthetic.pdf", result.stdout)
        self.assertIn("Pages with extractable text: 4", result.stdout)
        self.assertIn("PDF page 3: Third page", result.stdout)
        self.assertEqual(result.stdout.count("PDF page "), 3)
        chunked = subprocess.run(
            [sys.executable, "-B", str(script), "--pdf", str(self.path), "--chunks"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(chunked.returncode, 0, chunked.stderr)
        self.assertIn("Total chunks: 4", chunked.stdout)
        self.assertIn("Source: synthetic.pdf | PDF page 3 | Chunk 1: Third page",
                      chunked.stdout)
        self.assertEqual(chunked.stdout.count("Source: "), 3)
        self.write_pdf([""])
        blank = inspect()
        self.assertEqual(blank.returncode, 0, blank.stderr)
        self.assertIn("Scanned PDFs may require OCR", blank.stdout)
        self.write_pdf(["Private"], encrypted=True)
        encrypted = inspect()
        self.assertEqual(encrypted.returncode, 1)
        self.assertIn("Encrypted PDF", encrypted.stderr)


if __name__ == "__main__":
    unittest.main()
