"""Link extracted documentation to policy requirements, for human review.

This reports whether related statements were located in the clinical document and shows
the policy wording beside them. It never decides that a requirement is satisfied, or
that a test is covered or not covered. Every finding requires human review.
"""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

from src.common.document_templates import FIELD_ORDER
from src.extraction.evidence_verifier import verify
from src.extraction.schemas import (ClinicalDocument, EvidenceReference, ExtractedField,
                                    ExtractionResult, StrictModel)
from src.retrieval.policy_chunker import PolicyChunk
from src.retrieval.retriever import PolicyRetriever, RetrievedPassage

ROOT = Path(__file__).resolve().parents[2]
REQUIREMENTS_PATH = ROOT / "configs/policies/L36593_requirements.yaml"
NOTICE = ("Prototype output - not for clinical use. Not a coverage or eligibility decision. "
          "Policy applicability (payer, jurisdiction, date of service) is not verified.")

Applicability = Literal["all", "sleep_apnea", "narcolepsy", "plmd", "parasomnia", "home_test"]
DocumentationStatus = Literal["documentation_located", "documentation_missing", "uncertain",
                              "conflicting", "manual_review_required"]
# Which field and wording make a condition-specific requirement relevant.
TRIGGERS: dict[str, tuple[str, str]] = {
    "sleep_apnea": ("suspected_condition", r"sleep apn(o)?ea|\bosa\b"),
    "narcolepsy": ("suspected_condition", r"narcolepsy"),
    "plmd": ("suspected_condition", r"periodic limb|\bplmd\b"),
    "parasomnia": ("suspected_condition", r"parasomnia"),
    "home_test": ("requested_test", r"\bhome\b|\bhst\b|unattended|portable"),
}
NO_PRIOR_STUDY = r"^\s*(none|no)\b"


class Requirement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    requirement_id: str
    description: str
    applies_to: Applicability
    only_if: Literal["prior_study_reported"] | None = None
    source_page: int
    source_quote: str
    extraction_fields: list[str]
    check: Literal["field_presence", "manual_review"]
    verification_status: Literal["pending_human_review", "verified"]


class RequirementSet(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_id: str
    version: str
    effective_date: date
    requirements: list[Requirement]


class FieldEvidence(StrictModel):
    field_name: str
    status: str
    evidence: list[EvidenceReference]


class PolicyFinding(StrictModel):
    requirement_id: str
    description: str
    verification_status: str
    applicability: Literal["indicated_by_document", "undetermined"]
    documentation_status: DocumentationStatus
    notes: list[str]
    clinical_evidence: list[FieldEvidence]
    policy_quote: str
    cited_passage: RetrievedPassage  # the chunk holding the quote
    supporting_passages: list[RetrievedPassage]
    requires_human_review: Literal[True] = True


class PolicyReview(StrictModel):
    notice: str = NOTICE
    document_id: str
    extractor: str
    policy_id: str
    version: str
    findings: list[PolicyFinding]
    not_indicated: list[str]  # requirement IDs whose trigger wording is absent
    warnings: list[str]


def _flat(text: str) -> str:
    return " ".join(text.split())


def cited_chunk(requirement: Requirement, chunks: list[PolicyChunk]) -> PolicyChunk:
    quote = _flat(requirement.source_quote)
    for chunk in chunks:
        if chunk.page == requirement.source_page and quote in _flat(chunk.text):
            return chunk
    raise ValueError(f"{requirement.requirement_id}: quote not found on page "
                     f"{requirement.source_page}")


def load_requirements(path: str | Path, chunks: list[PolicyChunk]) -> RequirementSet:
    """Load and reject anything that does not trace to the indexed policy text."""
    data = RequirementSet.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    if {(c.policy_id, c.version) for c in chunks} != {(data.policy_id, data.version)}:
        raise ValueError("requirements and chunks are for different policy versions")
    ids = [r.requirement_id for r in data.requirements]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate requirement_id")
    for requirement in data.requirements:
        unknown = set(requirement.extraction_fields) - set(FIELD_ORDER)
        if unknown:
            raise ValueError(f"{requirement.requirement_id}: unknown fields {sorted(unknown)}")
        cited_chunk(requirement, chunks)
    return data


def _texts(field: ExtractedField) -> list[str]:
    values = [field.value, *(c.value for c in field.competing_values or [])]
    return [item for v in values if v is not None for item in (v if isinstance(v, list) else [v])]


def _applicability(requirement: Requirement,
                   result: ExtractionResult) -> tuple[str | None, list[str]]:
    """Return (None, _) only when the document's wording clearly does not trigger it."""
    applicability, notes = "indicated_by_document", []
    if requirement.applies_to != "all":
        name, pattern = TRIGGERS[requirement.applies_to]
        field: ExtractedField = getattr(result.information, name)
        matched = any(re.search(pattern, t, re.IGNORECASE) for t in _texts(field))
        if not matched and field.status == "explicit":
            return None, notes
        if not matched or field.status != "explicit":
            applicability = "undetermined"
            notes.append(f"{name} is {field.status}; applicability needs a reviewer.")
    if requirement.only_if == "prior_study_reported":
        prior = result.information.prior_sleep_study
        if prior.status == "explicit" and re.search(NO_PRIOR_STUDY, str(prior.value), re.IGNORECASE):
            return None, notes
        if prior.status != "explicit":
            applicability = "undetermined"
            notes.append(f"prior_sleep_study is {prior.status}; do not assume there was none.")
    return applicability, notes


def _field_evidence(name: str, field: ExtractedField) -> FieldEvidence:
    if field.competing_values:
        references = [c.evidence for c in field.competing_values]
    elif field.evidence is not None:
        references = [EvidenceReference(
            source_document_id=field.source_document_id, page_number=field.page_number,
            quote=field.evidence, extraction_method=field.extraction_method)]
    else:
        references = []
    return FieldEvidence(field_name=name, status=field.status, evidence=references)


def _status(requirement: Requirement, evidence: list[FieldEvidence],
            unverified: set[str]) -> DocumentationStatus:
    statuses = {e.status for e in evidence}
    if "conflicting" in statuses:
        return "conflicting"
    if "uncertain" in statuses or unverified & {e.field_name for e in evidence}:
        return "uncertain"
    if "missing" in statuses:
        return "documentation_missing"
    if requirement.check == "manual_review":
        return "manual_review_required"
    return "documentation_located"


def validate_against_policy(
        result: ExtractionResult, requirements: RequirementSet, retriever: PolicyRetriever,
        document: ClinicalDocument | None = None, method: str = "hybrid",
        top_k: int = 3) -> PolicyReview:
    warnings: list[str] = []
    unverified: set[str] = set()
    if document is None:
        warnings.append("No source document supplied: clinical quotes were not re-verified.")
    elif document.metadata.document_id != result.document_id:
        raise ValueError("document and extraction result have different IDs")
    else:
        unverified = set(verify(document, result).unverified_fields)
        if unverified:
            warnings.append(f"Unverified clinical evidence for: {', '.join(sorted(unverified))}")
    encounter = result.information.encounter_date
    try:
        if encounter.status == "explicit" and date.fromisoformat(
                str(encounter.value)) < requirements.effective_date:
            warnings.append("Encounter date precedes this policy version's effective date.")
    except ValueError:
        warnings.append("Encounter date is not in ISO format; effective date not compared.")

    findings, not_indicated = [], []
    for requirement in requirements.requirements:
        applicability, notes = _applicability(requirement, result)
        if applicability is None:
            not_indicated.append(requirement.requirement_id)
            continue
        evidence = [_field_evidence(n, getattr(result.information, n))
                    for n in requirement.extraction_fields]
        chunk = cited_chunk(requirement, retriever.chunks)
        passages = retriever.search(requirement.source_quote, method=method, top_k=top_k + 1)
        cited = next((p for p in passages if p.chunk_id == chunk.chunk_id), None) or (
            RetrievedPassage(**chunk.model_dump(), score=0.0, method="citation",
                             backend="source_quote_lookup"))
        findings.append(PolicyFinding(
            requirement_id=requirement.requirement_id, description=requirement.description,
            verification_status=requirement.verification_status, applicability=applicability,
            documentation_status=_status(requirement, evidence, unverified), notes=notes,
            clinical_evidence=evidence, policy_quote=requirement.source_quote,
            cited_passage=cited,
            supporting_passages=[p for p in passages if p.chunk_id != chunk.chunk_id][:top_k]))
    return PolicyReview(document_id=result.document_id, extractor=result.extractor,
                        policy_id=requirements.policy_id, version=requirements.version,
                        findings=findings, not_indicated=not_indicated, warnings=warnings)
