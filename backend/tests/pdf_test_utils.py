"""Pure-Python synthetic PDF generator using pypdf for offline tests."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


def _escape_pdf_literal(line: str) -> str:
    return (
        line.replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
    )


def create_synthetic_pdf(
    path: Path,
    pages_text: Sequence[str],
    *,
    encrypt_password: str | None = None,
) -> None:
    """Write a synthetic PDF with one page per item in ``pages_text``."""
    writer = PdfWriter()
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font_dict)

    for text in pages_text:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            lines = text.splitlines() or [text]
            ops = ["BT", "/F1 12 Tf", "72 720 Td"]
            for idx, line in enumerate(lines):
                if idx > 0:
                    ops.append("0 -14 Td")
                ops.append(f"({_escape_pdf_literal(line)}) Tj")
            ops.append("ET")
            stream = DecodedStreamObject()
            stream.set_data("\n".join(ops).encode("latin-1", errors="replace"))
            page[NameObject("/Contents")] = writer._add_object(stream)
            page[NameObject("/Resources")] = DictionaryObject(
                {
                    NameObject("/Font"): DictionaryObject(
                        {NameObject("/F1"): font_ref}
                    )
                }
            )

    if encrypt_password is not None:
        writer.encrypt(encrypt_password)

    with path.open("wb") as handle:
        writer.write(handle)
