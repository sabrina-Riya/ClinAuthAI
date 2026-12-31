"""Unsupported and fabricated claims must be flagged."""
from __future__ import annotations

import json

import pytest

from helpers import document, note
from src.common.document_templates import FIELD_ORDER
from src.extraction.evidence_verifier import value_in_quote
from src.extraction.extraction_pipeline import run_pipeline
from src.extraction.llm_adapter import MockLLMAdapter
from src.extraction.llm_extractor import LLMExtractor

NULL = {"value": None, "status": "missing", "page_number": None, "quote": None}


def run(value: str, quote: str, page: int = 1):
    fields = {n: NULL for n in FIELD_ORDER}
    fields["symptom_duration"] = {"value": value, "status": "explicit",
                                  "page_number": page, "quote": quote}
    extractor = LLMExtractor(MockLLMAdapter(json.dumps({"fields": fields})))
    return run_pipeline(document(note()), extractor)


@pytest.mark.parametrize("value,quote,page,outcome", [
    ("8 months", "Symptom duration: 8 months.", 1, "verified"),
    ("8 months", "Symptom duration:  8\nmonths.", 1, "verified"),
    ("8 months", "Symptom duration was 8 months.", 1, "quote_not_found"),
    ("8 months", "Symptom duration: 8 months.", 2, "page_not_found"),
    ("18 months", "Symptom duration: 8 months.", 1, "value_not_in_quote"),
])
def test_outcomes(value: str, quote: str, page: int, outcome: str) -> None:
    output = run(value, quote, page)
    assert [c.outcome for c in output.verification.checks] == [outcome]
    assert output.verification.requires_human_review is (outcome != "verified")
    if outcome != "verified":
        assert "symptom_duration" in output.validation.fields_with("uncertain")


def test_value_match_respects_token_boundaries() -> None:
    assert not value_in_quote("male", "Sex: female")
    assert value_in_quote("male", "Sex: male")
