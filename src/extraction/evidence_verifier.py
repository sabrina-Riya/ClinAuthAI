"""Check every extracted quotation against the cited page, and every value against its quote.

This proves a statement is present where cited. It does not prove the statement is
clinically true, or that the quote belongs to the right field.
"""
from __future__ import annotations

import re
from typing import Literal

from src.common.document_templates import FIELD_ORDER
from src.extraction.base_extractor import collapse
from src.extraction.schemas import ClinicalDocument, ExtractionResult, StrictModel

Outcome = Literal["verified", "page_not_found", "quote_not_found", "value_not_in_quote",
                  "wrong_document"]


class EvidenceCheck(StrictModel):
    field_name: str
    page_number: int
    quote: str
    outcome: Outcome


class VerificationReport(StrictModel):
    document_id: str
    extractor: str
    checks: list[EvidenceCheck]

    @property
    def unverified_fields(self) -> list[str]:
        return sorted({c.field_name for c in self.checks if c.outcome != "verified"})

    @property
    def requires_human_review(self) -> bool:
        return bool(self.unverified_fields)


def value_in_quote(value: str, quote: str) -> bool:
    """Whole-token match that tolerates whitespace differences (wrapping, OCR spacing)."""
    chars = "".join(value.split())
    pattern = r"\s*".join(map(re.escape, chars))
    return bool(re.search(rf"(?<![A-Za-z0-9]){pattern}(?![A-Za-z0-9])", quote, re.IGNORECASE))


def check_quote(document: ClinicalDocument, source_id: str, page_number: int, quote: str,
                value: str | list[str]) -> Outcome:
    if source_id != document.metadata.document_id:
        return "wrong_document"
    page = next((p for p in document.pages if p.page_number == page_number), None)
    if page is None:
        return "page_not_found"
    if quote not in page.text and collapse(quote) not in collapse(page.text):
        return "quote_not_found"
    values = value if isinstance(value, list) else [value]
    if not all(value_in_quote(v, quote) for v in values):
        return "value_not_in_quote"
    return "verified"


def verify(document: ClinicalDocument, result: ExtractionResult) -> VerificationReport:
    checks: list[EvidenceCheck] = []
    for name in FIELD_ORDER:
        field = getattr(result.information, name)
        references = [(c.evidence.source_document_id, c.evidence.page_number, c.evidence.quote,
                       c.value) for c in field.competing_values or []]
        if field.evidence is not None:
            references.append((field.source_document_id, field.page_number, field.evidence,
                               field.value))
        for source_id, page, quote, value in references:
            checks.append(EvidenceCheck(
                field_name=name, page_number=page, quote=quote,
                outcome=check_quote(document, source_id, page, quote, value)))
    return VerificationReport(document_id=result.document_id, extractor=result.extractor,
                              checks=checks)
