"""Compare several ExtractionResults belonging to one patient.

A field absent from one document is not a disagreement. Differences may reflect
real change over time; only a human reviewer can decide.
"""
from __future__ import annotations

from collections.abc import Sequence

from src.common.document_templates import FIELD_ORDER
from src.extraction.base_extractor import collapse
from src.extraction.schemas import EvidenceReference, ExtractionResult, StrictModel, Value

IDENTITY_FIELDS = ("patient_id", "patient_name", "date_of_birth")


class Observation(StrictModel):
    value: Value
    status: str
    evidence: EvidenceReference
    encounter_date: str | None  # as stated in the same document


class FieldConflict(StrictModel):
    field_name: str
    observations: list[Observation]


class ConsistencyReport(StrictModel):
    patient_key: str
    document_ids: list[str]
    conflicts: list[FieldConflict]
    not_in_all_documents: list[str]
    warnings: list[str]


def _key(value: str | list[str]) -> object:
    if isinstance(value, list):
        return frozenset(collapse(v).casefold() for v in value)
    return collapse(value).casefold()


def observations_for(result: ExtractionResult, name: str) -> list[Observation]:
    field = getattr(result.information, name)
    encounter = result.information.encounter_date.value
    if field.competing_values:
        return [Observation(value=c.value, status="conflicting", evidence=c.evidence,
                            encounter_date=encounter) for c in field.competing_values]
    if field.value is None:
        return []
    evidence = EvidenceReference(
        source_document_id=field.source_document_id, page_number=field.page_number,
        quote=field.evidence, extraction_method=field.extraction_method)
    return [Observation(value=field.value, status=field.status, evidence=evidence,
                        encounter_date=encounter)]


def check_consistency(patient_key: str,
                      results: Sequence[ExtractionResult]) -> ConsistencyReport:
    ids = [r.document_id for r in results]
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("at least two results from different documents are required")
    conflicts, partial, warnings = [], [], []
    for name in FIELD_ORDER:
        per_document = [observations_for(r, name) for r in results]
        observations = [o for group in per_document for o in group]
        if observations and not all(per_document):
            partial.append(name)
        if len({_key(o.value) for o in observations}) > 1:
            conflicts.append(FieldConflict(field_name=name, observations=observations))
            if name in IDENTITY_FIELDS:
                warnings.append(f"{name} differs: confirm these documents are the same patient")
    if any(r.information.patient_id.value is None for r in results):
        warnings.append("patient_id not extracted from every document: grouping unconfirmed")
    return ConsistencyReport(patient_key=patient_key, document_ids=ids, conflicts=conflicts,
                             not_in_all_documents=partial, warnings=warnings)
