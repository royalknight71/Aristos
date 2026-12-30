"""Regression tests for pypdf-backed local PDF validation and extraction."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.config import Settings
from app.ingestion import extractor
from app.ingestion.extractor import extract_document
from app.ingestion.tokenizer import split_with_page_refs
from tests.pdf_test_utils import create_synthetic_pdf


def _settings(tmp_path: Path, **overrides) -> Settings:
    defaults = {
        "_env_file": None,
        "database_path": tmp_path / "test.db",
        "upload_dir": tmp_path / "uploads",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_valid_single_and_multipage_pdf_preserves_one_based_page_refs(
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "multi.pdf"
    p1 = "Line 1\r\n" + " ".join(f"alpha{i}" for i in range(25))
    p2 = " ".join(f"beta{i}" for i in range(25))
    p3 = " ".join(f"gamma{i}" for i in range(25))
    create_synthetic_pdf(pdf_path, [p1, p2, p3])

    doc = extract_document(pdf_path, settings=_settings(tmp_path))
    assert doc.mime == "pdf"
    assert [page.page_number for page in doc.pages] == [1, 2, 3]
    assert "\r" not in doc.text
    assert "alpha0" in doc.pages[0].text
    assert "beta0" in doc.pages[1].text
    assert "gamma0" in doc.pages[2].text

    chunks, page_refs = split_with_page_refs(doc.pages, max_tokens=30, overlap=5)
    assert len(chunks) >= 3
    assert {ref for refs in page_refs for ref in refs} == {1, 2, 3}


def test_empty_or_image_only_pdf_rejected(tmp_path: Path) -> None:
    pdf_path = tmp_path / "blank_pages.pdf"
    create_synthetic_pdf(pdf_path, ["", ""])

    with pytest.raises(ValueError, match="empty"):
        extract_document(pdf_path, settings=_settings(tmp_path))


def test_encrypted_pdf_rejected_explicitly(tmp_path: Path) -> None:
    pdf_path = tmp_path / "encrypted.pdf"
    create_synthetic_pdf(
        pdf_path,
        ["Confidential text"],
        encrypt_password="secret-password",
    )

    with pytest.raises(ValueError, match="Encrypted PDFs are not supported"):
        extract_document(pdf_path, settings=_settings(tmp_path))


def test_malformed_and_truncated_pdf_rejected(tmp_path: Path) -> None:
    bad_header = tmp_path / "bad_header.pdf"
    bad_header.write_bytes(b"Not a PDF")
    with pytest.raises(ValueError, match="valid PDF"):
        extract_document(bad_header, settings=_settings(tmp_path))

    truncated = tmp_path / "truncated.pdf"
    truncated.write_bytes(b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog")
    with pytest.raises(ValueError, match="valid PDF"):
        extract_document(truncated, settings=_settings(tmp_path))


def test_excessive_page_count_rejected(tmp_path: Path) -> None:
    pdf_path = tmp_path / "too_many_pages.pdf"
    create_synthetic_pdf(pdf_path, ["ok" for _ in range(301)])

    with pytest.raises(ValueError, match="maximum page count of 300"):
        extract_document(pdf_path, settings=_settings(tmp_path))


def test_oversized_extracted_content_rejected_incrementally(tmp_path: Path) -> None:
    pdf_path = tmp_path / "oversized_text.pdf"
    create_synthetic_pdf(pdf_path, ["A" * 150, "B" * 150])

    with pytest.raises(ValueError, match="exceeds maximum allowed size"):
        extract_document(
            pdf_path,
            settings=_settings(tmp_path, max_normalized_text_bytes=200),
        )


def test_extraction_timeout_enforced_between_pages(tmp_path: Path, monkeypatch) -> None:
    pdf_path = tmp_path / "slow.pdf"
    create_synthetic_pdf(pdf_path, ["Page 1", "Page 2", "Page 3"])

    ticks = iter([0.0, 0.5, 10.0])
    monkeypatch.setattr(extractor.time, "monotonic", lambda: next(ticks))

    with pytest.raises(ValueError, match="timed out"):
        extract_document(
            pdf_path,
            settings=_settings(tmp_path, pdf_extraction_timeout_seconds=1),
        )
