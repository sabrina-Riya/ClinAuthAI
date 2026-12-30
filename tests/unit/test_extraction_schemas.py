"""Unit tests for the strict extraction schemas."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.common.document_templates import FIELD_ORDER, GoldRecord  # noqa: E402
from src.extraction.schemas import (ClinicalDocument, ClinicalInformation,  # noqa: E402
                                    EvidenceReference, ExtractedField, ExtractionResult)

GOLD = sorted((ROOT / "data" / "evaluation" / "gold_labels").glob("CA-*.json"))
BASE = {"value": "7 months", "status": "explicit", "evidence": "Symptom duration: 7 months.",
        "source_document_id": "D1", "page_number": 1, "extraction_method": "test"}
MISSING = {**BASE, "value": None, "status": "missing", "evidence": None, "page_number": None}


def competing(value: str, document_id: str) -> dict:
    return {"value": value, "evidence": {"source_document_id": document_id, "page_number": 1,
                                         "quote": value, "extraction_method": "test"}}


def information(**changes) -> dict:
    fields = {name: ExtractedField(**MISSING) for name in FIELD_ORDER}
    fields.update(changes)
    return fields


@pytest.mark.parametrize("data", [BASE, {**BASE, "status": "uncertain"}, MISSING,
                                  {**BASE, "value": ["a", "b"]}])
def test_valid_fields(data: dict) -> None:
    assert ExtractedField(**data).status == data["status"]


@pytest.mark.parametrize("change", [
    {"status": "missing"},
    {**MISSING, "value": "x"}, {**MISSING, "evidence": "x"}, {**MISSING, "page_number": 1},
    {"evidence": None}, {"evidence": ""}, {"evidence": "   "},
    {"page_number": None}, {"page_number": 0}, {"page_number": -1},
    {"page_number": "1"}, {"page_number": True},
    {"value": None}, {"value": ""}, {"value": []}, {"value": 7},
    {"status": "uncertain", "evidence": None}, {"status": "guessed"},
    {"source_document_id": ""}, {"extraction_method": ""}, {"confidence": 0.9},
    {"status": "conflicting"},
    {"competing_values": [competing("a", "D1"), competing("b", "D2")]},
    {"status": "conflicting", "competing_values": [competing("a", "D1")]},
    {"status": "conflicting", "competing_values": [competing("a", "D1"), competing("a", "D2")]},
    {"status": "conflicting", "evidence": None,
     "competing_values": [competing("a", "D1"), competing("b", "D2")]},
])
def test_invalid_fields(change: dict) -> None:
    with pytest.raises(ValidationError):
        ExtractedField(**{**BASE, **change})


def test_conflicting_field_keeps_both_sources() -> None:
    field = ExtractedField(**{**MISSING, "status": "conflicting", "competing_values":
                              [competing("a", "D1"), competing("b", "D2")]})
    assert [c.evidence.source_document_id for c in field.competing_values] == ["D1", "D2"]


def test_evidence_reference_requires_quote() -> None:
    with pytest.raises(ValidationError):
        EvidenceReference(source_document_id="D1", page_number=1, quote=" ",
                          extraction_method="test")


def test_fields_match_templates() -> None:
    assert tuple(ClinicalInformation.model_fields) == FIELD_ORDER
    assert len(FIELD_ORDER) == 20


def test_information_requires_every_field_and_correct_types() -> None:
    fields = information()
    fields.pop("bmi")
    with pytest.raises(ValidationError):
        ClinicalInformation(**fields)
    with pytest.raises(ValidationError):
        ClinicalInformation(**information(bmi=ExtractedField(**{**BASE, "value": ["30"]})))
    with pytest.raises(ValidationError):
        ClinicalInformation(**information(active_medications=ExtractedField(**BASE)))


def test_result_rejects_foreign_source_and_round_trips() -> None:
    info = ClinicalInformation(**information())
    result = ExtractionResult(document_id="D1", extractor="test", information=info)
    assert ExtractionResult.model_validate_json(result.model_dump_json()) == result
    with pytest.raises(ValidationError):
        ExtractionResult(document_id="D2", extractor="test", information=info)


def test_clinical_document_rejects_merged_or_misnumbered_pages() -> None:
    metadata = {"document_id": "D1", "file_name": "D1.pdf", "file_size_bytes": 1,
                "sha256": "0" * 64, "page_count": 2}
    page = {"extraction_method": "pymupdf", "text": "t", "raw_text": "t", "char_count": 1}
    ClinicalDocument(metadata=metadata, pages=[{**page, "page_number": n} for n in (1, 2)])
    for numbers in ((1,), (2, 1), (1, 1)):
        with pytest.raises(ValidationError):
            ClinicalDocument(metadata=metadata, pages=[{**page, "page_number": n} for n in numbers])


def test_gold_labels_present() -> None:
    assert len(GOLD) == 45


@pytest.mark.parametrize("path", GOLD, ids=lambda p: p.stem)
def test_every_gold_label_fits_the_schema(path: Path) -> None:
    record = GoldRecord.model_validate_json(path.read_text(encoding="utf-8"))
    info = ClinicalInformation.from_gold(record)
    assert ExtractionResult(document_id=record.document_id, extractor="gold", information=info)
