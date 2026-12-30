"""Page-by-page text extraction with automatic OCR fallback.

Usage: python -m src.ingestion.text_extractor path/to/file.pdf
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from pydantic import BaseModel, ConfigDict, model_validator

from src.ingestion.document_cleaner import clean_text, count_non_whitespace
from src.ingestion.document_metadata import DocumentMetadata, PageText, build_metadata
from src.ingestion.ocr_engine import OCRError, ocr_page
from src.ingestion.pdf_loader import PDFError, open_pdf, read_pdf_bytes


@dataclass(frozen=True)
class IngestionConfig:
    min_text_chars: int = 30  # fewer non-whitespace characters triggers OCR
    ocr_dpi: int = 300
    ocr_language: str = "eng"
    ocr_timeout_seconds: int = 120
    allow_repaired: bool = False


class ExtractedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    metadata: DocumentMetadata
    pages: list[PageText]

    @model_validator(mode="after")
    def check_pages(self) -> "ExtractedDocument":
        numbers = [p.page_number for p in self.pages]
        if numbers != list(range(1, self.metadata.page_count + 1)):
            raise ValueError(f"pages must be 1..{self.metadata.page_count}, got {numbers}")
        return self


def extract_page(page: pymupdf.Page, config: IngestionConfig) -> PageText:
    number = page.number + 1
    raw = page.get_text("text")
    method = "pymupdf"
    warnings: list[str] = []
    native_count = count_non_whitespace(clean_text(raw))
    if native_count < config.min_text_chars:
        ocr_raw = ocr_page(page, config.ocr_dpi, config.ocr_language, config.ocr_timeout_seconds)
        # A genuinely short digital page must not be replaced by a poorer OCR reading.
        if count_non_whitespace(clean_text(ocr_raw)) >= native_count:
            raw, method = ocr_raw, "tesseract_ocr"
        else:
            warnings.append("OCR returned less text than the text layer; text layer kept")
    text = clean_text(raw)
    count = count_non_whitespace(text)
    if count < config.min_text_chars:
        warnings.append(f"Low text: {count} characters; review this page manually")
    return PageText(page_number=number, extraction_method=method, text=text, raw_text=raw,
                    char_count=count, warnings=warnings)


def extract_document(path: Path | str, config: IngestionConfig | None = None,
                     document_id: str | None = None) -> ExtractedDocument:
    """Validate and extract a PDF. Raises PDFError or OCRError; never returns partial output."""
    config = config or IngestionConfig()
    path = Path(path)
    data = read_pdf_bytes(path)
    with open_pdf(data, path.name, config.allow_repaired) as document:
        metadata = build_metadata(path, data, document, document_id)
        pages = [extract_page(page, config) for page in document]
    return ExtractedDocument(metadata=metadata, pages=pages)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m src.ingestion.text_extractor <file.pdf>")
    try:
        print(extract_document(sys.argv[1]).model_dump_json(indent=2))
    except (PDFError, OCRError) as error:
        raise SystemExit(f"{type(error).__name__}: {error}") from error


if __name__ == "__main__":
    main()
