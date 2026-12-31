"""Behaviour shared by the three extraction methods."""
from __future__ import annotations

import pytest

from helpers import document, note
from src.extraction.llm_extractor import LLMExtractor
from src.extraction.llm_adapter import MockLLMAdapter
from src.extraction.nlp_extractor import NLPExtractor
from src.extraction.regex_extractor import RegexExtractor

METHODS = [RegexExtractor(), NLPExtractor(), LLMExtractor(MockLLMAdapter())]
IDS = ["regex", "nlp", "llm_mock"]


@pytest.mark.parametrize("extractor", METHODS, ids=IDS)
def test_extracts_values_with_page_and_quote(extractor) -> None:
    info = extractor.extract(document(note())).information
    assert info.patient_id.value == "abc-123"
    assert info.symptom_duration.value == "8 months"
    assert info.symptom_duration.page_number == 1
    assert info.symptom_duration.evidence == "Symptom duration: 8 months."
    assert info.active_medications.value == ["Drug A 10 MG", "Drug B 5 MG"]


@pytest.mark.parametrize("extractor", METHODS, ids=IDS)
def test_absent_fields_are_null_not_negative(extractor) -> None:
    field = extractor.extract(document(note())).information.snoring
    assert (field.value, field.status, field.evidence, field.page_number) == (
        None, "missing", None, None)


@pytest.mark.parametrize("extractor", METHODS[:2], ids=IDS[:2])
def test_hedged_statement_is_uncertain(extractor) -> None:
    text = note("Symptom duration: possibly about 9 months, but the patient is unsure.")
    field = extractor.extract(document(text)).information.symptom_duration
    assert (field.value, field.status) == ("9 months", "uncertain")
    assert "unsure" in field.evidence


@pytest.mark.parametrize("extractor", METHODS[:2], ids=IDS[:2])
def test_alternate_wording_and_second_page(extractor) -> None:
    second = "SLEEP HISTORY\nOn snoring, the history is: loud nightly snoring.\n" \
             "ESS total today was 14/24."
    info = extractor.extract(document("PATIENT\nSex: male", second)).information
    assert info.snoring.value == "loud nightly snoring"
    assert (info.epworth_score.value, info.epworth_score.page_number) == ("14/24", 2)


@pytest.mark.parametrize("extractor", METHODS[:2], ids=IDS[:2])
def test_contradiction_within_one_document(extractor) -> None:
    text = note("Symptom duration: 8 months.\nSymptoms have been present for 20 months.")
    field = extractor.extract(document(text)).information.symptom_duration
    assert field.status == "conflicting" and field.value is None
    assert sorted(c.value for c in field.competing_values) == ["20 months", "8 months"]


@pytest.mark.parametrize("extractor", METHODS[:2], ids=IDS[:2])
def test_wrapped_value_and_ocr_spaced_identifier(extractor) -> None:
    text = "PATIENT\nPatient name: Test\nPerson\nPatient ID:\nab12-3 4cd"
    info = extractor.extract(document(text)).information
    assert info.patient_name.value == "Test Person"
    assert info.patient_id.value == "ab12-34cd"
