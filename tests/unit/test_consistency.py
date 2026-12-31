"""Contradictory documents are organised, never resolved."""
from __future__ import annotations

import pytest

from helpers import document, note
from src.consistency.conflict_resolver import build_review_queue, to_conflicting_field
from src.consistency.consistency_checker import check_consistency
from src.extraction.regex_extractor import RegexExtractor


def result(document_id: str, **kwargs):
    return RegexExtractor().extract(document(note(**kwargs), document_id=document_id))


def test_conflict_keeps_both_sides_and_dates() -> None:
    later = result("B", symptom="Symptom duration: 26 months.", date="2026-03-01")
    report = check_consistency("P", [later, result("A")])
    conflict = next(c for c in report.conflicts if c.field_name == "symptom_duration")
    item = next(i for i in build_review_queue(report) if i.field_name == "symptom_duration")
    assert [o.encounter_date for o in item.observations] == ["2026-01-05", "2026-03-01"]
    assert item.selected_value is None and item.review_status == "pending_human_review"
    field = to_conflicting_field("P", conflict)
    assert field.value is None and len(field.competing_values) == 2


def test_absence_is_not_a_conflict() -> None:
    report = check_consistency("P", [result("A"), result("B", symptom="Nothing stated.")])
    assert report.conflicts == []
    assert "symptom_duration" in report.not_in_all_documents


def test_identity_mismatch_warns_and_single_document_rejected() -> None:
    report = check_consistency("P", [result("A"), result("B", patient_id="zzz-999")])
    assert any("same patient" in w for w in report.warnings)
    with pytest.raises(ValueError):
        check_consistency("P", [result("A")])
    with pytest.raises(ValueError):
        check_consistency("P", [result("A"), result("A")])
