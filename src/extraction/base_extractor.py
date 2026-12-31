"""Shared contract and helpers for the three extractors.

Extractors only report what a document states. They never read gold labels.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass

from src.common.document_templates import FIELD_ORDER
from src.extraction.schemas import (LIST_FIELDS, ClinicalDocument, ClinicalInformation,
                                    CompetingValue, EvidenceReference, ExtractedField,
                                    ExtractionResult)

_LEADING_HEDGE = re.compile(
    r"^(?:(?:possibly|probably|perhaps|approximately|about|roughly)\s+|may have tried\s+|"
    r"unclear;\s*|there may be\s+|cannot yet tell;\s*)", re.IGNORECASE)
_TRAILING_HEDGE = re.compile(
    r"(?:[;,][^;,]*\b(?:unsure|uncertain|could not confirm|illegible)\b[^;,]*|"
    r"\s+is one possibility)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class Candidate:
    """One statement of one field found on one page."""
    value: str | list[str]
    quote: str  # verbatim slice of the page text
    page: int
    uncertain: bool = False


def collapse(text: str) -> str:
    return " ".join(text.split())


def split_hedge(text: str) -> tuple[str, bool]:
    """Remove uncertainty wording from a statement and report whether any was present."""
    value = collapse(text).rstrip(".").strip()
    hedged = False
    while True:
        shorter = _TRAILING_HEDGE.sub("", _LEADING_HEDGE.sub("", value)).strip()
        if shorter == value:
            return value, hedged
        value, hedged = shorter, True


def repair_spacing(field: str, value: str) -> str:
    """Undo spaces that OCR inserts inside identifiers and ISO dates. Characters never change."""
    if field == "patient_id":
        return re.sub(r"\s+", "", value)
    if field in ("date_of_birth", "encounter_date", "recent_procedure"):
        return re.sub(r"\b\d ?\d ?\d ?\d ?- ?\d ?\d ?- ?\d ?\d\b",
                      lambda m: m.group(0).replace(" ", ""), value)
    return value


def clean_value(field: str, raw: str) -> tuple[str, bool]:
    value, hedged = split_hedge(raw)
    return repair_spacing(field, value), hedged


def missing_field(document_id: str, method: str) -> ExtractedField:
    return ExtractedField(value=None, status="missing", evidence=None, page_number=None,
                          source_document_id=document_id, extraction_method=method)


def _key(value: str | list[str]) -> object:
    if isinstance(value, list):
        return tuple(sorted(collapse(v).casefold() for v in value))
    return collapse(value).casefold()


def field_from_candidates(candidates: list[Candidate], document_id: str,
                          method: str) -> ExtractedField:
    """No candidate: missing. Disagreeing candidates: conflicting, with none preferred."""
    if not candidates:
        return missing_field(document_id, method)
    distinct = {_key(c.value): c for c in reversed(candidates)}
    if len(distinct) > 1:
        competing = [CompetingValue(value=c.value, evidence=EvidenceReference(
            source_document_id=document_id, page_number=c.page, quote=c.quote,
            extraction_method=method)) for c in reversed(list(distinct.values()))]
        return ExtractedField(value=None, status="conflicting", evidence=None, page_number=None,
                              source_document_id=document_id, extraction_method=method,
                              competing_values=competing)
    first = candidates[0]
    status = "uncertain" if any(c.uncertain for c in candidates) else "explicit"
    return ExtractedField(value=first.value, status=status, evidence=first.quote,
                          page_number=first.page, source_document_id=document_id,
                          extraction_method=method)


class BaseExtractor(ABC):
    name: str

    @abstractmethod
    def extract(self, document: ClinicalDocument) -> ExtractionResult:
        """Return all 20 fields; absent ones have status 'missing'."""

    def build_result(self, document: ClinicalDocument,
                     found: dict[str, list[Candidate]],
                     warnings: Iterable[str] = ()) -> ExtractionResult:
        document_id = document.metadata.document_id
        fields = {name: field_from_candidates(found.get(name, []), document_id, self.name)
                  for name in FIELD_ORDER}
        page_warnings = [f"page {p.page_number}: {w}" for p in document.pages for w in p.warnings]
        return ExtractionResult(document_id=document_id, extractor=self.name,
                                information=ClinicalInformation(**fields),
                                warnings=[*page_warnings, *warnings])


__all__ = ["BaseExtractor", "Candidate", "LIST_FIELDS", "clean_value", "collapse",
           "field_from_candidates", "missing_field", "repair_spacing", "split_hedge"]
