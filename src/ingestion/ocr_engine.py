"""Tesseract OCR for single PDF pages."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pymupdf
from PIL import Image

WINDOWS_TESSERACT_PATHS = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
)


class OCRError(Exception):
    """OCR could not be performed."""


class OCRUnavailableError(OCRError):
    """Tesseract or pytesseract is not installed."""


def find_tesseract() -> str | None:
    """PATH first, then the TESSERACT_CMD variable, then common Windows locations."""
    on_path = shutil.which("tesseract")
    if on_path:
        return on_path
    candidates = (os.environ.get("TESSERACT_CMD"), *WINDOWS_TESSERACT_PATHS)
    return next((c for c in candidates if c and Path(c).is_file()), None)


def ocr_page(page: pymupdf.Page, dpi: int = 300, language: str = "eng",
             timeout_seconds: int = 120) -> str:
    executable = find_tesseract()
    if executable is None:
        raise OCRUnavailableError(
            "Tesseract not found on PATH, in TESSERACT_CMD or in "
            + ", ".join(WINDOWS_TESSERACT_PATHS))
    try:
        import pytesseract
    except ImportError as error:
        raise OCRUnavailableError("The pytesseract package is not installed") from error
    pytesseract.pytesseract.tesseract_cmd = executable
    pixmap = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    image = Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)
    try:
        return pytesseract.image_to_string(image, lang=language, timeout=timeout_seconds)
    except (pytesseract.TesseractError, RuntimeError, OSError) as error:
        raise OCRError(f"OCR failed on page {page.number + 1}: {error}") from error
