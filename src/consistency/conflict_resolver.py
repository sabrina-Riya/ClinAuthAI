"""Organise competing evidence for a human reviewer. Nothing here selects a value."""
from __future__ import annotations

from typing import Literal

from src.consistency.consistency_checker import ConsistencyReport, FieldConflict, Observation
from src.extraction.schemas import CompetingValue, ExtractedField, StrictModel


class ReviewItem(StrictModel):
    patient_key: str
    field_name: str
    observations: list[Observation]  # ordered by encounter date for reading, not ranking
    review_status: Literal["pending_human_review"] = "pending_human_review"
    selected_value: None = None


def build_review_queue(report: ConsistencyReport) -> list[ReviewItem]:
    order = lambda o: (o.encounter_date or "9999", o.evidence.source_document_id)
    return [ReviewItem(patient_key=report.patient_key, field_name=c.field_name,
                       observations=sorted(c.observations, key=order))
            for c in report.conflicts]


def to_conflicting_field(patient_key: str, conflict: FieldConflict) -> ExtractedField:
    """A schema field holding every competing value and no preferred one."""
    return ExtractedField(
        value=None, status="conflicting", evidence=None, page_number=None,
        source_document_id=patient_key, extraction_method="cross_document_comparison",
        competing_values=[CompetingValue(value=o.value, evidence=o.evidence)
                          for o in conflict.observations])
