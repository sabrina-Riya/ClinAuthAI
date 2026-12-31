"""Extract a policy PDF page by page and check it is the document the metadata describes."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from src.retrieval.policy_metadata import PolicyMetadata

# Browser print header and footer (page is 792 pt tall).
TOP_MARGIN, BOTTOM_MARGIN = 30.0, 750.0


@dataclass(frozen=True)
class Line:
    start: int  # character offsets into PolicyPage.text
    end: int
    top: float
    size: float
    text: str


@dataclass(frozen=True)
class PolicyPage:
    number: int
    text: str  # exactly as PyMuPDF extracts it
    lines: tuple[Line, ...]  # body lines only (margins excluded)


def load_policy_pages(pdf_path: str | Path, metadata: PolicyMetadata) -> list[PolicyPage]:
    data = Path(pdf_path).read_bytes()
    if hashlib.sha256(data).hexdigest() != metadata.sha256:
        raise ValueError("PDF checksum does not match the policy metadata")
    pages: list[PolicyPage] = []
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        for number, page in enumerate(pdf, 1):
            text = page.get_text()
            lines, cursor = [], 0
            for block in page.get_text("dict")["blocks"]:
                for raw in block.get("lines", []):
                    content = "".join(span["text"] for span in raw["spans"])
                    start = text.find(content, cursor)
                    if start < 0:
                        raise ValueError(f"page {number}: cannot locate line {content!r}")
                    cursor = start + len(content)
                    top = raw["bbox"][1]
                    if content.strip() and TOP_MARGIN < top < BOTTOM_MARGIN:
                        lines.append(Line(start, cursor, top, raw["spans"][0]["size"], content))
            pages.append(PolicyPage(number, text, tuple(lines)))
    everything = "\n".join(p.text for p in pages)
    effective = metadata.effective_date.strftime("%m/%d/%Y")
    for marker in (metadata.policy_id, f"ver={metadata.version}", effective):
        if marker not in everything:
            raise ValueError(f"PDF does not contain expected marker {marker!r}")
    return pages
