"""Validated PDF opening. Every failure is raised explicitly; nothing is skipped silently."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pymupdf

HEADER_WINDOW = 1024  # the PDF header must appear near the start of the file


class PDFError(Exception):
    """Base class for all PDF validation errors."""


class PDFNotFoundError(PDFError, FileNotFoundError):
    """The path does not exist or is not a file."""


class EmptyPDFError(PDFError):
    """The file has 0 bytes or the PDF has no pages."""


class NotAPDFError(PDFError):
    """The content is not a PDF."""


class CorruptedPDFError(PDFError):
    """The PDF is damaged or unreadable."""


class EncryptedPDFError(PDFError):
    """The PDF requires a password."""


def read_pdf_bytes(path: Path | str) -> bytes:
    """Check the file exists, is non-empty and looks like a PDF, then return its bytes."""
    path = Path(path)
    if not path.is_file():
        raise PDFNotFoundError(f"PDF not found: {path}")
    data = path.read_bytes()
    if not data:
        raise EmptyPDFError(f"Empty file (0 bytes): {path}")
    if b"%PDF-" not in data[:HEADER_WINDOW]:
        raise NotAPDFError(f"Not a PDF (no %PDF- header): {path}")
    return data


@contextmanager
def open_pdf(data: bytes, name: str, allow_repaired: bool = False) -> Iterator[pymupdf.Document]:
    """Open validated bytes as a document with every page loadable.

    MuPDF repairs damaged files, which can silently yield blank or missing pages,
    so repaired documents are rejected unless allow_repaired is True.
    """
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError, ValueError) as error:
        raise CorruptedPDFError(f"Cannot open {name}: {error}") from error
    try:
        if document.needs_pass:
            raise EncryptedPDFError(f"Password-protected PDF: {name}")
        if document.is_repaired and not allow_repaired:
            raise CorruptedPDFError(f"Damaged PDF (needed repair): {name}")
        if document.page_count == 0:
            raise EmptyPDFError(f"PDF has no pages: {name}")
        try:
            for index in range(document.page_count):
                document.load_page(index)
        except (RuntimeError, ValueError) as error:
            raise CorruptedPDFError(f"Unreadable page in {name}: {error}") from error
        yield document
    finally:
        document.close()
