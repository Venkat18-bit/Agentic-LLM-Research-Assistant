"""Extract local PDF text while retaining physical, 1-based page positions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError


@dataclass(frozen=True)
class PDFPageRecord:
    """Text and provenance for one nonblank PDF page, independent of page labels."""

    source_filename: str
    page_number: int
    text: str


class PDFLoadError(ValueError):
    """A local file cannot be read as a supported, unencrypted PDF."""


def load_pdf_pages(pdf_path: str | Path) -> list[PDFPageRecord]:
    """Return nonblank page records in document order.

    Page numbers refer to PDF positions, not printed labels. Whitespace-only
    pages are omitted without renumbering. An empty list indicates no extractable
    text; image-only documents may need OCR, which this loader does not perform.
    Encrypted PDFs are rejected even if they have an empty password.

    Raises:
        PDFLoadError: The file is missing, unreadable, encrypted, or malformed.
    """
    path = Path(pdf_path)
    try:
        with path.open("rb") as stream:
            reader = PdfReader(stream)
            if reader.is_encrypted:
                raise PDFLoadError(
                    f"Encrypted PDF is not supported: {path.name}. "
                    "Provide an unencrypted copy."
                )
            records: list[PDFPageRecord] = []
            for page_number, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    records.append(PDFPageRecord(path.name, page_number, text))
            return records
    except FileNotFoundError as exc:
        raise PDFLoadError(f"PDF file not found: {path}") from exc
    except PermissionError as exc:
        raise PDFLoadError(f"PDF file is unreadable (permission denied): {path}") from exc
    except (OSError, PdfReadError) as exc:
        raise PDFLoadError(f"Cannot read PDF '{path}': {exc}") from exc
    except PDFLoadError:
        raise
    except Exception as exc:
        # Malformed page content can raise parser errors beyond PdfReadError.
        raise PDFLoadError(
            f"Cannot extract PDF '{path}': {type(exc).__name__}: {exc}"
        ) from exc
