"""Models describing an ingested document and its pages."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import pymupdf
from pydantic import BaseModel, ConfigDict, Field

PageMethod = Literal["pymupdf", "tesseract_ocr"]


class PageText(BaseModel):
    """Text of exactly one page. Pages are never merged."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    page_number: int = Field(ge=1)
    extraction_method: PageMethod
    text: str  # cleaned
    raw_text: str  # as returned by the extractor
    char_count: int = Field(ge=0)  # non-whitespace characters in text
    warnings: list[str] = []


class DocumentMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    document_id: str = Field(min_length=1)
    file_name: str = Field(min_length=1)
    file_size_bytes: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    page_count: int = Field(ge=1)
    pdf_title: str | None = None


def build_metadata(path: Path, data: bytes, document: pymupdf.Document,
                   document_id: str | None = None) -> DocumentMetadata:
    return DocumentMetadata(
        document_id=document_id or path.stem, file_name=path.name, file_size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(), page_count=document.page_count,
        pdf_title=(document.metadata or {}).get("title") or None)
