"""Strict Pydantic schemas for extracted clinical documentation.

These describe what a document states. They make no clinical or coverage judgement.
"""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from src.common.document_templates import FIELD_ORDER, GoldRecord
from src.ingestion.text_extractor import ExtractedDocument

Status = Literal["explicit", "missing", "uncertain", "conflicting"]
NonBlank = Annotated[str, StringConstraints(pattern=r"\S")]
PageNumber = Annotated[int, Field(ge=1)]
Value = NonBlank | Annotated[list[NonBlank], Field(min_length=1)]
LIST_FIELDS = frozenset({"active_conditions", "active_medications"})


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class EvidenceReference(StrictModel):
    """A verbatim quotation and where it came from."""
    source_document_id: NonBlank
    page_number: PageNumber
    quote: NonBlank
    extraction_method: NonBlank


class CompetingValue(StrictModel):
    value: Value
    evidence: EvidenceReference


class ExtractedField(StrictModel):
    value: Value | None
    status: Status
    evidence: NonBlank | None
    source_document_id: NonBlank
    page_number: PageNumber | None
    extraction_method: NonBlank
    competing_values: list[CompetingValue] | None = None

    @model_validator(mode="after")
    def check_status_rules(self) -> "ExtractedField":
        parts = (self.value, self.evidence, self.page_number)
        if self.status == "missing" and any(p is not None for p in parts):
            raise ValueError("missing: value, evidence and page_number must all be null")
        if self.status in ("explicit", "uncertain") and any(p is None for p in parts):
            raise ValueError(f"{self.status}: value, evidence and page_number are required")
        if self.status != "conflicting":
            if self.competing_values is not None:
                raise ValueError("competing_values is only allowed when status is conflicting")
            return self
        if any(p is None for p in parts) and any(p is not None for p in parts):
            raise ValueError("conflicting: give value, evidence and page_number together or not at all")
        competing = self.competing_values or []
        if len(competing) < 2 or all(c.value == competing[0].value for c in competing):
            raise ValueError("conflicting: at least two different competing values are required")
        return self


class ClinicalInformation(StrictModel):
    """The 20 template fields. All are required; absent data uses status 'missing'."""
    patient_name: ExtractedField
    patient_id: ExtractedField
    date_of_birth: ExtractedField
    sex: ExtractedField
    encounter_date: ExtractedField
    encounter_type: ExtractedField
    active_conditions: ExtractedField
    active_medications: ExtractedField
    recent_procedure: ExtractedField
    bmi: ExtractedField
    blood_pressure: ExtractedField
    chief_complaint: ExtractedField
    symptom_duration: ExtractedField
    snoring: ExtractedField
    witnessed_apneas: ExtractedField
    epworth_score: ExtractedField
    previous_treatment: ExtractedField
    prior_sleep_study: ExtractedField
    suspected_condition: ExtractedField
    requested_test: ExtractedField

    @model_validator(mode="after")
    def check_value_types(self) -> "ClinicalInformation":
        for name in type(self).model_fields:
            field: ExtractedField = getattr(self, name)
            values = [field.value, *(c.value for c in field.competing_values or [])]
            expected = list if name in LIST_FIELDS else str
            if any(v is not None and not isinstance(v, expected) for v in values):
                raise ValueError(f"{name}: value must be of type {expected.__name__}")
        return self

    @classmethod
    def from_gold(cls, record: GoldRecord) -> "ClinicalInformation":
        """Convert a gold label so predictions and gold share one shape."""
        fields = {}
        for name in FIELD_ORDER:
            gold = record.fields[name]
            competing = None
            if gold.competing_values is not None:
                competing = [CompetingValue(value=c.value, evidence=EvidenceReference(
                    source_document_id=c.source_document_id, page_number=c.page,
                    quote=c.evidence, extraction_method=gold.extraction_method))
                    for c in gold.competing_values]
            fields[name] = ExtractedField(
                value=gold.value, status=gold.status, evidence=gold.evidence,
                source_document_id=gold.source_document_id, page_number=gold.page,
                extraction_method=gold.extraction_method, competing_values=competing)
        return cls(**fields)


class ClinicalDocument(ExtractedDocument):
    """An ingested source document: metadata plus original text kept page by page."""


class ExtractionResult(StrictModel):
    document_id: NonBlank
    extractor: NonBlank  # which extraction implementation produced this result
    information: ClinicalInformation
    warnings: list[str] = []

    @model_validator(mode="after")
    def check_sources(self) -> "ExtractionResult":
        for name in ClinicalInformation.model_fields:
            source = getattr(self.information, name).source_document_id
            if source != self.document_id:
                raise ValueError(f"{name}: source_document_id {source} != {self.document_id}")
        return self
