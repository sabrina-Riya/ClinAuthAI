"""Integrity tests for the Day 1 Batch 1 synthetic dataset."""
from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import pymupdf
import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common.document_templates import (FIXTURE_FIELDS, GoldField,  # noqa: E402
                                           GoldRecord)

BASE = ROOT / "data" / "synthetic_documents"
GOLD = ROOT / "data" / "evaluation" / "gold_labels"
SYNTHEA = ROOT / "data" / "raw" / "synthea"
MANIFEST = json.loads((BASE / "manifest.json").read_text(encoding="utf-8"))
RECORDS = {p.stem: GoldRecord.model_validate_json(p.read_text(encoding="utf-8"))
           for p in GOLD.glob("CA-*.json")}
flat = lambda s: " ".join(s.split())


def text_of(doc_id: str) -> str:
    return (BASE / "txt" / f"{doc_id}.txt").read_text(encoding="utf-8")


def test_counts() -> None:
    assert Counter(r.category for r in RECORDS.values()) == {
        "complete": 20, "omitted": 10, "ambiguous": 5, "inconsistent": 10}
    assert len(list((BASE / "txt").glob("*.txt"))) == len(MANIFEST) == 45
    assert Counter(m["type"] for m in MANIFEST.values()) == {
        "digital": 30, "multipage": 5, "varied_layout": 5, "scanned": 5}


def test_evidence_is_exact_and_on_stated_page() -> None:
    for doc_id, record in RECORDS.items():
        pages = text_of(doc_id).split("\f")
        for field in record.fields.values():
            if field.status != "missing":
                assert field.evidence in pages[field.page - 1], (doc_id, field.field_name)
                values = field.value if isinstance(field.value, list) else [field.value]
                assert all(v in field.evidence for v in values), (doc_id, field.field_name)


def test_complete_and_omitted() -> None:
    for doc_id, record in RECORDS.items():
        missing = [f for f in record.fields.values() if f.status == "missing"]
        if record.category == "complete":
            assert not missing, doc_id
        if record.category == "omitted":
            assert missing, doc_id
        if record.category == "ambiguous":
            assert any(f.status == "uncertain" for f in record.fields.values()), doc_id


def test_provenance_labels() -> None:
    for record in RECORDS.values():
        for name, field in record.fields.items():
            if name in FIXTURE_FIELDS:
                assert field.provenance == "test_fixture" and not field.source_resources


def test_synthea_values_trace_to_raw_bundle() -> None:
    cache: dict[str, dict] = {}
    for record in RECORDS.values():
        name = record.synthea_source_file
        if name not in cache:
            bundle = json.loads((SYNTHEA / name).read_text(encoding="utf-8"))
            cache[name] = {f"{e['resource']['resourceType']}/{e['resource']['id']}": e["resource"]
                           for e in bundle["entry"]}
        for field in record.fields.values():
            if field.provenance != "synthea" or field.value is None:
                continue
            assert field.source_resources
            blob = json.dumps([cache[name][r] for r in field.source_resources],
                              ensure_ascii=False)
            if field.field_name in ("active_conditions", "active_medications"):
                assert all(v in blob for v in field.value)
            elif field.field_name in ("patient_id", "date_of_birth", "sex", "encounter_date",
                                      "encounter_type"):
                assert field.value in blob
            elif field.field_name == "bmi":
                raw = cache[name][field.source_resources[0]]["valueQuantity"]["value"]
                assert field.value == f"{raw:.1f} kg/m2"


def test_conflicts_are_paired_and_only_deliberate() -> None:
    pair_files = list((GOLD / "pairs").glob("*.json"))
    assert len(pair_files) == 5
    for path in pair_files:
        pair = json.loads(path.read_text(encoding="utf-8"))
        assert pair["conflicts"]
        for conflict in pair["conflicts"]:
            a, b = conflict["competing_values"]
            assert a["value"] != b["value"]
            for side in (a, b):
                assert side["evidence"] in text_of(side["source_document_id"])
    by_patient: dict[tuple[str, str], set[str]] = {}
    for record in RECORDS.values():
        for name, field in record.fields.items():
            if field.value is not None and field.status != "conflicting":
                by_patient.setdefault((record.patient_id, name), set()).add(str(field.value))
    assert all(len(values) == 1 for values in by_patient.values())


def test_invalid_gold_is_rejected() -> None:
    with pytest.raises(ValidationError):
        GoldField(field_name="bmi", value="1", status="missing", evidence=None, page=None,
                  provenance="synthea", source_document_id="x", in_document_status="missing")


def test_digital_pdfs_contain_evidence_on_stated_page() -> None:
    for name, meta in MANIFEST.items():
        if meta["type"] == "scanned":
            continue
        record = RECORDS[Path(name).stem]
        with pymupdf.open(BASE / "pdfs" / name) as pdf:
            pages = [flat(p.get_text()) for p in pdf]
        for field in record.fields.values():
            if field.status != "missing":
                assert flat(field.evidence) in pages[field.page - 1], (name, field.field_name)


def test_scanned_pdfs_have_no_text_layer() -> None:
    for name, meta in MANIFEST.items():
        if meta["type"] == "scanned":
            with pymupdf.open(BASE / "pdfs" / name) as pdf:
                for page in pdf:
                    assert page.get_text() == "" and not page.get_fonts()
                    assert page.get_images()


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")
def test_scanned_pdfs_are_ocr_readable() -> None:
    pytesseract = pytest.importorskip("pytesseract")
    from PIL import Image
    for name, meta in MANIFEST.items():
        if meta["type"] == "scanned":
            with pymupdf.open(BASE / "pdfs" / name) as pdf:
                pix = pdf[0].get_pixmap(dpi=200, colorspace=pymupdf.csGRAY)
            out = pytesseract.image_to_string(
                Image.frombytes("L", (pix.width, pix.height), pix.samples))
            assert RECORDS[Path(name).stem].patient_id[:8] in out, name
