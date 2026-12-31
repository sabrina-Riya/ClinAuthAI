"""Completeness findings."""
from __future__ import annotations

import pytest

from helpers import document, note
from src.extraction.regex_extractor import RegexExtractor
from src.validation.missing_field_validator import validate


def result(text: str):
    return RegexExtractor().extract(document(text))


def test_reports_missing_uncertain_and_conflicting() -> None:
    text = note("Symptom duration: 8 months.\nSymptoms have been present for 20 months.\n"
                "Snoring history: possibly loud nightly snoring; the patient could not confirm.")
    report = validate(result(text))
    assert "symptom_duration" in report.fields_with("conflicting")
    assert report.fields_with("uncertain") == ["snoring"]
    assert "bmi" in report.fields_with("missing")
    assert "patient_id" not in [f.field_name for f in report.findings]
    assert not report.complete


def test_missing_message_makes_no_negative_claim() -> None:
    finding = validate(result(note()), required_fields=["witnessed_apneas"]).findings[0]
    assert finding.evidence == [] and "says nothing about whether" in finding.message


def test_configurable_and_validated_requirements() -> None:
    assert validate(result(note()), required_fields=["sex"]).complete
    with pytest.raises(ValueError):
        validate(result(note()), required_fields=["diagnosis"])
