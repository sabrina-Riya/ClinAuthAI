from __future__ import annotations

import json

import pymupdf
import pytest

from helpers import ROOT
from src.retrieval.policy_chunker import METADATA_PATH, build_chunks, load_chunks
from src.retrieval.policy_loader import load_policy_pages
from src.retrieval.policy_metadata import load_metadata

PDF = ROOT / "data/raw/policies/LCD-L36593-v37.pdf"


def test_metadata_records_requested_values():
    m = load_metadata(METADATA_PATH)
    assert (m.policy_id, m.version, m.document_type) == ("L36593", "37", "LCD")
    assert (m.effective_date.isoformat(), m.retrieval_date.isoformat()) == ("2025-03-20", "2026-12-30")


def test_wrong_pdf_is_rejected(tmp_path):
    other = tmp_path / "x.pdf"
    other.write_bytes(PDF.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checksum"):
        load_policy_pages(other, load_metadata(METADATA_PATH))


def test_every_chunk_is_verbatim_from_its_page():
    with pymupdf.open(PDF) as pdf:
        pages = {n: p.get_text() for n, p in enumerate(pdf, 1)}
    chunks = build_chunks()
    assert {c.page for c in chunks} == set(pages)
    for c in chunks:
        assert c.text in pages[c.page], c.chunk_id
        assert c.heading and c.policy_id == "L36593" and c.version == "37"
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_no_body_line_is_dropped():
    chunks = build_chunks()
    for page in load_policy_pages(PDF, load_metadata(METADATA_PATH)):
        joined = "\n".join(c.text for c in chunks if c.page == page.number)
        for line in page.lines:
            assert line.text in joined, (page.number, line.text)


def test_saved_chunks_match_the_pdf():
    assert load_chunks() == build_chunks()


def test_eval_set_has_25_queries_with_known_ids():
    data = json.loads((ROOT / "data/evaluation/retrieval_eval_set.json").read_text())
    ids = {c.chunk_id for c in load_chunks()}
    assert len(data["queries"]) == 25
    assert all(q["relevant_chunk_ids"] and set(q["relevant_chunk_ids"]) <= ids for q in data["queries"])
