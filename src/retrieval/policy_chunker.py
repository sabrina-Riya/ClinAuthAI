"""Split policy pages into heading-tagged chunks of verbatim text.

A chunk is one contiguous slice of one page's extracted text, so it never crosses a
page. A sentence that runs over a page break is therefore split across two chunks.

Usage: python -m src.retrieval.policy_chunker
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.retrieval.policy_loader import Line, PolicyPage, load_policy_pages
from src.retrieval.policy_metadata import PolicyMetadata, load_metadata

ROOT = Path(__file__).resolve().parents[2]
METADATA_PATH = ROOT / "data/raw/policies/L36593_metadata.json"
CHUNKS_PATH = ROOT / "data/processed/L36593_chunks.json"
MAX_CHARS = 900
PARAGRAPH_GAP = 24.0  # points between line tops; wrapped lines are about 18 apart
MAJOR_FONT = 14.0
# Section titles that the PDF sets in body-sized type (specific to the L36593 layout).
HEADING = re.compile(
    r"^(Issue Description|CMS National Coverage Policy|Coverage Indications, Limitations.*|"
    r"Criteria for coverage of Diagnostic Tests|Medical Conditions for Which Testing is Covered|"
    r"[1-5]\. (NARCOLEPSY|SLEEP APNEA|PARASOMNIA|Other Respiratory|Restless Legs).*|Summary of Evidence|"
    r"Limitation of Coverage:|PSG, HST and MSLT are not covered in the following situations:|"
    r"Accreditation|Technologist/Technician Credentials/Training|Unattended Sleep Testing|"
    r"Documentation Requirements|Utilization Guidelines|Bibliography)\s*$")


class PolicyChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str
    policy_id: str
    version: str
    effective_date: date
    page: int
    heading: str
    text: str


def _heading_of(line: Line) -> str | None:
    text = line.text.strip()
    if line.size >= MAJOR_FONT or HEADING.match(text):
        # Numbered headings can run on into body text; keep only up to the colon.
        numbered = re.match(r"[1-5]\. [^:]+:", text)
        return numbered.group(0) if numbered else text
    return None


def _paragraphs(page: PolicyPage, heading: str) -> list[tuple[str, list[Line]]]:
    groups: list[tuple[str, list[Line]]] = []
    previous: Line | None = None
    for line in page.lines:
        found = _heading_of(line)
        # Revision notes quote section titles; only a major heading ends that section.
        if heading == "Revision History Information" and line.size < MAJOR_FONT:
            found = None
        new = previous is None or line.top - previous.top > PARAGRAPH_GAP or line.top < previous.top - 40
        if found:
            heading, new = found, True
        if new:
            groups.append((heading, []))
        groups[-1][1].append(line)
        previous = line
    return groups


def chunk_pages(pages: list[PolicyPage], metadata: PolicyMetadata,
                max_chars: int = MAX_CHARS) -> list[PolicyChunk]:
    chunks: list[PolicyChunk] = []
    heading = "Document header"
    for page in pages:
        spans: list[tuple[str, int, int]] = []
        for group_heading, lines in _paragraphs(page, heading):
            heading = group_heading
            for index, line in enumerate(lines):
                last = spans[-1] if spans else None
                # Extend the open chunk; break at paragraph boundaries when it would overflow.
                limit = max_chars if index == 0 else int(max_chars * 1.25)
                end = lines[-1].end if index == 0 else line.end
                title_only = last is not None and page.text[last[1]:last[2]].strip() == last[0]
                if last and (title_only or (last[0] == heading and end - last[1] <= limit)):
                    spans[-1] = (heading, last[1], line.end)
                else:
                    spans.append((heading, line.start, line.end))
        for number, (title, start, end) in enumerate(spans, 1):
            chunks.append(PolicyChunk(
                chunk_id=f"{metadata.policy_id}-v{metadata.version}-p{page.number:02d}-c{number:02d}",
                policy_id=metadata.policy_id, version=metadata.version,
                effective_date=metadata.effective_date, page=page.number,
                heading=title, text=page.text[start:end]))
    return chunks


def build_chunks(metadata_path: Path = METADATA_PATH) -> list[PolicyChunk]:
    metadata = load_metadata(metadata_path)
    pdf = metadata_path.parent / metadata.source_file
    return chunk_pages(load_policy_pages(pdf, metadata), metadata)


def load_chunks(path: Path = CHUNKS_PATH) -> list[PolicyChunk]:
    return [PolicyChunk.model_validate(c) for c in json.loads(path.read_text(encoding="utf-8"))]


def main() -> None:
    chunks = build_chunks()
    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHUNKS_PATH.write_text(json.dumps([c.model_dump(mode="json") for c in chunks], indent=2,
                                      ensure_ascii=False), encoding="utf-8")
    print(f"{len(chunks)} chunks -> {CHUNKS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
