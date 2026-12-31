"""Report required documentation that is missing, uncertain or conflicting.

The default list is the project's 20-field template, NOT a payer or policy rule.
"""
from __future__ import annotations

from collections.abc import Sequence

from src.common.document_templates import FIELD_ORDER
from src.extraction.evidence_verifier import VerificationReport
from src.extraction.schemas import EvidenceReference, ExtractedField, ExtractionResult
from src.validation.validation_result import ValidationFinding, ValidationResult

MESSAGES = {
    "missing": "Not found by this extractor in this document. This says nothing about whether "
               "the finding or event exists or occurred.",
    "uncertain": "The document states this with uncertainty; confirm with a human reviewer.",
    "conflicting": "The document gives different values; no value has been chosen.",
}
UNVERIFIED = "Evidence could not be verified on the cited page; do not rely on this value."


def _evidence(field: ExtractedField) -> list[EvidenceReference]:
    if field.competing_values:
        return [c.evidence for c in field.competing_values]
    if field.evidence is None:
        return []
    return [EvidenceReference(source_document_id=field.source_document_id,
                              page_number=field.page_number, quote=field.evidence,
                              extraction_method=field.extraction_method)]


def validate(result: ExtractionResult, verification: VerificationReport | None = None,
             required_fields: Sequence[str] = FIELD_ORDER) -> ValidationResult:
    unknown = set(required_fields) - set(FIELD_ORDER)
    if unknown:
        raise ValueError(f"Unknown required fields: {sorted(unknown)}")
    if verification and (verification.document_id, verification.extractor) != (
            result.document_id, result.extractor):
        raise ValueError("verification report belongs to a different result")
    unverified = set(verification.unverified_fields) if verification else set()
    findings = []
    for name in required_fields:
        field: ExtractedField = getattr(result.information, name)
        if name in unverified:
            status, message = "uncertain", UNVERIFIED
        elif field.status == "explicit":
            continue
        else:
            status, message = field.status, MESSAGES[field.status]
        findings.append(ValidationFinding(field_name=name, status=status, message=message,
                                          evidence=_evidence(field)))
    return ValidationResult(document_id=result.document_id, extractor=result.extractor,
                            required_fields=list(required_fields), findings=findings)
