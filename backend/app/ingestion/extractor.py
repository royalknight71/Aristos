import time
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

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
    """Validate a PDF file's header, encryption state, readability, and page count limits."""
    with path.open("rb") as f:
        header = f.read(5)
        if not header.startswith(b"%PDF-"):
            raise ValueError("File does not appear to be a valid PDF")

    try:
        with path.open("rb") as f:
            reader = PdfReader(f, strict=False)
            if reader.is_encrypted:
                raise ValueError("Encrypted PDFs are not supported")
            page_count = len(reader.pages)
    except ValueError:
        raise
    except (PyPdfError, OSError, EOFError, IndexError, KeyError, TypeError) as exc:
        raise ValueError("File does not appear to be a valid PDF") from exc

    if page_count > settings.pdf_max_pages:
        raise ValueError(
            f"PDF exceeds maximum page count of {settings.pdf_max_pages}"
        )


def _extract_pdf_pages(path: Path, settings: Settings) -> list[ExtractedPage]:
    """Extract normalized per-page text from a PDF, enforcing elapsed-time and size checks."""
    start = time.monotonic()
    pages: list[ExtractedPage] = []
    running_bytes = 0
    has_non_empty_page = False

    try:
        with path.open("rb") as f:
            reader = PdfReader(f, strict=False)
            if reader.is_encrypted:
                raise ValueError("Encrypted PDFs are not supported")
            if len(reader.pages) > settings.pdf_max_pages:
                raise ValueError(
                    f"PDF exceeds maximum page count of {settings.pdf_max_pages}"
                )

            for page_num, page in enumerate(reader.pages):
                # Periodic elapsed-time check between pages (not a hard execution kill).
                if time.monotonic() - start > settings.pdf_extraction_timeout_seconds:
                    raise ValueError("PDF extraction timed out")
                raw_text = page.extract_text() or ""
                page_text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
                if page_text:
                    sep_bytes = 2 if has_non_empty_page else 0
                    running_bytes += sep_bytes + len(page_text.encode("utf-8"))
                    if running_bytes > settings.max_normalized_text_bytes:
                        raise ValueError("Extracted text exceeds maximum allowed size")
                    has_non_empty_page = True
                pages.append(ExtractedPage(page_number=page_num + 1, text=page_text))
    except ValueError:
        raise
    except (PyPdfError, OSError, EOFError, IndexError, KeyError, TypeError) as exc:
        raise ValueError("File does not appear to be a valid PDF") from exc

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
