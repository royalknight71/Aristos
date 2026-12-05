import itertools
from pathlib import Path

import pymupdf
import pytest

from app.ingestion.extractor import extract_document
from app.ingestion.tokenizer import (
    count_tokens,
    split_into_chunks,
    split_with_page_refs,
    validate_token_limit,
)


def _create_multipage_pdf(path: Path, page_texts: list[str]) -> None:
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


def test_empty_and_whitespace_input() -> None:
    assert count_tokens("") == 0
    assert split_into_chunks("") == []
    assert split_into_chunks("   \n\t  ") == []
    assert split_with_page_refs("") == ([], [])
    assert split_with_page_refs("   \n\t  ") == ([], [])


def test_short_document_single_chunk() -> None:
    text = "Short engineering specification document."
    chunks = split_into_chunks(text, max_tokens=700, overlap=100)
    assert chunks == [text]
    assert count_tokens(chunks[0]) <= 700


def test_multiple_chunks_overlap_and_max_size() -> None:
    words = [f"word{i}" for i in range(120)]
    text = " ".join(words)
    chunks = split_into_chunks(text, max_tokens=30, overlap=10)

    assert len(chunks) > 2
    for chunk in chunks:
        assert chunk.strip()
        assert count_tokens(chunk) <= 30

    # Verify consecutive chunks share overlapping text
    for prev, curr in itertools.pairwise(chunks):
        prev_tail_word = prev.split()[-1]
        assert prev_tail_word in curr


def test_invalid_chunk_configuration() -> None:
    with pytest.raises(ValueError, match="max_tokens must be positive"):
        split_into_chunks("hello", max_tokens=0, overlap=0)

    with pytest.raises(ValueError, match="overlap cannot be negative"):
        split_into_chunks("hello", max_tokens=10, overlap=-1)

    with pytest.raises(ValueError, match="overlap must be smaller than max_tokens"):
        split_into_chunks("hello", max_tokens=10, overlap=10)

    with pytest.raises(ValueError, match="overlap must be smaller than max_tokens"):
        split_with_page_refs("hello", max_tokens=10, overlap=15)


def test_unicode_content_no_corruption_across_boundaries() -> None:
    # Multi-byte emojis and CJK characters whose UTF-8 bytes span multiple cl100k_base tokens
    text = " ".join(["alpha 🚀 beta 🎉 café 日本語"] * 25)
    for max_tokens, overlap in [(6, 2), (7, 3), (11, 4)]:
        chunks = split_into_chunks(text, max_tokens=max_tokens, overlap=overlap)
        assert chunks
        for chunk in chunks:
            assert "\ufffd" not in chunk
            assert count_tokens(chunk) <= max_tokens
            # Ensure every chunk contains valid UTF-8 and preserves full words/emojis
            chunk.encode("utf-8").decode("utf-8")


def test_special_token_text_handled_safely() -> None:
    text = "Prompt guide: <|endoftext|> and <|fim_prefix|> and <|endofprompt|> end."
    token_count = count_tokens(text)
    assert token_count > 0

    chunks, page_refs = split_with_page_refs(text, max_tokens=10, overlap=2)
    assert chunks
    assert all(refs == [] for refs in page_refs)
    assert "<|endoftext|>" in "".join(chunks)


def test_document_token_limit() -> None:
    small_text = "token " * 10
    assert validate_token_limit(small_text, max_tokens=50) <= 50

    with pytest.raises(ValueError, match="maximum allowed token limit of 5"):
        validate_token_limit(small_text, max_tokens=5)


def test_pdf_page_references_spanning_multiple_pages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "multipage.pdf"
    page1 = "Page 99:\n" + " ".join([f"p1word{i}" for i in range(25)])
    page2 = " ".join([f"p2word{i}" for i in range(25)])
    page3 = " ".join([f"p3word{i}" for i in range(25)])
    _create_multipage_pdf(pdf_path, [page1, page2, page3])

    extracted = extract_document(pdf_path)
    chunks, page_refs = split_with_page_refs(
        extracted.pages,
        max_tokens=35,
        overlap=5,
    )

    assert len(chunks) >= 3
    # Every page ref must come from structured PDF pages (1, 2, 3), never literal "Page 99:"
    all_refs = {ref for refs in page_refs for ref in refs}
    assert all_refs == {1, 2, 3}
    assert 99 not in all_refs
    # At least one chunk spans multiple consecutive pages
    assert any(len(refs) > 1 for refs in page_refs)


def test_txt_and_markdown_have_empty_page_refs(tmp_path: Path) -> None:
    for filename in ("notes.txt", "readme.md"):
        file_path = tmp_path / filename
        file_path.write_text(
            "Page 1:\nFirst section.\n\nPage 2:\nSecond section with more content.",
            encoding="utf-8",
        )
        extracted = extract_document(file_path)
        chunks, page_refs = split_with_page_refs(
            extracted.pages,
            max_tokens=12,
            overlap=3,
        )
        assert len(chunks) >= 2
        assert all(refs == [] for refs in page_refs)
