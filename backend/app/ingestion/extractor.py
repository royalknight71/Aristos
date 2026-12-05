import time
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from app.core.config import Settings, get_settings


@dataclass(frozen=True, slots=True)
class ExtractedPage:
    """Single normalized page (or full text when page_number is None)."""

    page_number: int | None
    text: str


@dataclass(frozen=True, slots=True)
class ExtractedDocument:
    """Structured extraction output preserving PDF page boundaries."""

    mime: str
    pages: list[ExtractedPage]

    @property
    def text(self) -> str:
        return "\n\n".join(page.text for page in self.pages if page.text)


def _validate_pdf(path: Path, settings: Settings) -> None:
    """Validate a PDF file's header and page count limits."""
    with path.open("rb") as f:
        header = f.read(5)
        if not header.startswith(b"%PDF-"):
            raise ValueError("File does not appear to be a valid PDF")
    with pymupdf.open(str(path)) as doc:
        if doc.page_count > settings.pdf_max_pages:
            raise ValueError(
                f"PDF exceeds maximum page count of {settings.pdf_max_pages}"
            )


def _extract_pdf_pages(path: Path, settings: Settings) -> list[ExtractedPage]:
    """Extract normalized per-page text from a PDF, enforcing elapsed-time and size checks."""
    start = time.monotonic()
    pages: list[ExtractedPage] = []
    with pymupdf.open(str(path)) as doc:
        for page_num in range(doc.page_count):
            # Periodic elapsed-time check between pages (not a hard execution kill).
            if time.monotonic() - start > settings.pdf_extraction_timeout_seconds:
                raise ValueError("PDF extraction timed out")
            page = doc.load_page(page_num)
            page_text = page.get_text().replace("\r\n", "\n").replace("\r", "\n")
            pages.append(ExtractedPage(page_number=page_num + 1, text=page_text))

    combined_text = "\n\n".join(page.text for page in pages if page.text)
    if len(combined_text.encode("utf-8")) > settings.max_normalized_text_bytes:
        raise ValueError("Extracted text exceeds maximum allowed size")
    if not any(page.text.strip() for page in pages):
        raise ValueError("Extracted PDF text is empty")
    return pages


def _extract_text_file(path: Path, settings: Settings) -> str:
    """Read a UTF-8 text file (TXT or MD) and apply size/emptiness checks."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("File is not valid UTF-8 text") from exc
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        raise ValueError("Document contains no readable text")
    if len(text.encode("utf-8")) > settings.max_normalized_text_bytes:
        raise ValueError("Extracted text exceeds maximum allowed size")
    return text


def extract_document(
    file_path: Path,
    *,
    settings: Settings | None = None,
) -> ExtractedDocument:
    """Detect file type by extension and extract structured normalized pages."""
    active_settings = settings or get_settings()
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        _validate_pdf(file_path, active_settings)
        return ExtractedDocument(
            mime="pdf",
            pages=_extract_pdf_pages(file_path, active_settings),
        )
    if ext in {".txt", ".md"}:
        text = _extract_text_file(file_path, active_settings)
        return ExtractedDocument(
            mime=ext.lstrip("."),
            pages=[ExtractedPage(page_number=None, text=text)],
        )
    raise ValueError("Unsupported file extension")


def extract_text(
    file_path: Path,
    *,
    settings: Settings | None = None,
) -> tuple[str, str]:
    """Detect file type by extension and return ``(mime, normalized_text)``."""
    document = extract_document(file_path, settings=settings)
    return document.mime, document.text
