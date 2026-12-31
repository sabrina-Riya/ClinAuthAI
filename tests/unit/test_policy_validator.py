from __future__ import annotations

import pytest
import yaml

from helpers import document
from src.extraction.regex_extractor import RegexExtractor
from src.retrieval.policy_chunker import load_chunks
from src.retrieval.retriever import PolicyRetriever
from src.validation.policy_validator import (REQUIREMENTS_PATH, load_requirements,
                                             validate_against_policy)

CHUNKS = load_chunks()


def review(text: str, **kwargs):
    doc = document(text)
    return validate_against_policy(
        RegexExtractor().extract(doc), load_requirements(REQUIREMENTS_PATH, CHUNKS),
        PolicyRetriever(CHUNKS, use_embeddings=False), kwargs.get("source", doc))


def by_id(result):
    return {f.requirement_id.removeprefix("L36593-"): f for f in result.findings}


APNEA = """Chief complaint: daytime sleepiness.
Epworth Sleepiness Scale score: 11/24.
Prior sleep study: none reported by the patient.
Suspected condition: obstructive sleep apnea.
Requested test: attended in-laboratory polysomnography."""


def test_all_requirements_are_pending_and_traceable():
    data = load_requirements(REQUIREMENTS_PATH, CHUNKS)
    assert data.requirements
    assert all(r.verification_status == "pending_human_review" for r in data.requirements)


@pytest.mark.parametrize("change", [{"source_quote": "Invented criterion."}, {"source_page": 2},
                                    {"extraction_fields": ["not_a_field"]}])
def test_unsupported_requirement_is_rejected(tmp_path, change):
    data = yaml.safe_load(REQUIREMENTS_PATH.read_text())
    data["requirements"][0].update(change)
    path = tmp_path / "r.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        load_requirements(path, CHUNKS)


def test_evidence_is_linked_and_no_decision_is_made():
    result = review(APNEA)
    findings = by_id(result)
    scale = findings["SLEEPINESS-SCALE"]
    assert scale.documentation_status == "documentation_located"
    assert scale.clinical_evidence[0].evidence[0].quote in APNEA
    for f in findings.values():
        assert f.requires_human_review
        assert f.cited_passage.page in (4, 5, 9, 13) and f.cited_passage.version == "37"
        assert " ".join(f.policy_quote.split()) in " ".join(f.cited_passage.text.split())
    assert findings["ORDERING"].documentation_status == "manual_review_required"
    assert {"L36593-NARC-SEVERITY", "L36593-REPEAT-APNEA"} <= set(result.not_indicated)
    assert "coverage or eligibility decision" in result.notice


def test_missing_is_not_treated_as_negative():
    findings = by_id(review("Suspected condition: obstructive sleep apnea."))
    assert findings["SLEEPINESS-SCALE"].documentation_status == "documentation_missing"
    assert findings["REPEAT-APNEA"].applicability == "undetermined"


def test_unknown_condition_keeps_condition_requirements():
    findings = by_id(review("Chief complaint: sleepiness."))
    assert findings["NARC-SEVERITY"].applicability == "undetermined"
    assert findings["PLMD"].applicability == "undetermined"


def test_contradiction_is_reported():
    findings = by_id(review(APNEA + "\nEpworth Sleepiness Scale score: 4/24."))
    assert findings["SLEEPINESS-SCALE"].documentation_status == "conflicting"


def test_unverifiable_quote_is_uncertain():
    result = review(APNEA, source=document("Different text."))
    assert by_id(result)["SLEEPINESS-SCALE"].documentation_status == "uncertain"
    assert result.warnings


def test_mismatched_document_rejected():
    with pytest.raises(ValueError):
        review(APNEA, source=document("x", document_id="OTHER"))
