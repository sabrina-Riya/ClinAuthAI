"""Request and response models. There is deliberately no verdict field anywhere."""
from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from src.common.document_templates import FIELD_ORDER
from src.extraction.schemas import LIST_FIELDS

DISCLAIMER = ("PROTOTYPE - SYNTHETIC DATA ONLY - NOT FOR CLINICAL USE. This system does not "
              "diagnose, recommend treatment, or approve or deny care or coverage. All findings "
              "require human review.")

Decision = Literal["accepted", "needs_review", "corrected"]
Method = Literal["regex", "nlp", "llm"]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]

# Heuristic guard on reviewer free text. It catches common verdict wording, not every phrasing.
# "denies" is left out on purpose: it is ordinary clinical wording ("denies any prior study").
_ORDER = r"(?:approve[sd]?|approval|deny|denial|authori[sz]ed?|certified)"
_OUTCOME = r"(?:approved|denied|authori[sz]ed|certified|covered)"
_OBJECT = r"(?:request|authori[sz]ation|coverage|claim|test|study|psg|hst|service|procedure|care)"
VERDICT = re.compile(
    rf"^\W*(?:{_ORDER}|{_OUTCOME})\W*$|\b{_ORDER}\b[^.\n]{{0,30}}\b{_OBJECT}\b|"
    rf"\b{_OBJECT}\b\s+(?:is\s+|was\s+|should\s+be\s+|has\s+been\s+)?{_OUTCOME}\b|"
    r"\bmedically\s+(?:un)?necessary\b|\bnot\s+covered\b", re.IGNORECASE)


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Response(BaseModel):
    disclaimer: str = DISCLAIMER


class ExtractRequest(Request):
    method: Method = "regex"


class ValidateRequest(Request):
    compare_with: list[str] | None = Field(
        default=None, description="Document IDs to compare. Default: same extracted patient_id.")


class SearchRequest(Request):
    query: Text
    method: Literal["bm25", "tfidf", "vector", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)


class ReviewRequest(Request):
    document_id: Name
    field_name: str
    decision: Decision
    reviewer: Name
    record_id: int | None = Field(default=None, description="Rejects review of a stale result")
    corrected_value: Text | list[Text] | None = None
    comment: Text | None = None

    @model_validator(mode="after")
    def check(self) -> "ReviewRequest":
        if self.field_name not in FIELD_ORDER:
            raise ValueError("unknown field_name")
        if self.decision == "corrected":
            if not self.corrected_value:
                raise ValueError("corrected_value is required for 'corrected'")
            if isinstance(self.corrected_value, list) != (self.field_name in LIST_FIELDS):
                raise ValueError("corrected_value must be a list only for list fields")
        elif self.corrected_value is not None:
            raise ValueError("corrected_value is only allowed for 'corrected'")
        values = self.corrected_value
        texts = [self.comment, *(values if isinstance(values, list) else [values])]
        if any(t and VERDICT.search(t) for t in texts):
            raise ValueError("approval, denial, coverage or necessity verdicts are not accepted")
        return self


class DocumentOut(Response):
    document_id: str
    file_name: str
    sha256: str
    file_size_bytes: int
    page_count: int
    uploaded_at: str
    extraction_methods: list[str]  # page text method: pymupdf or tesseract_ocr
    page_warnings: list[str]


class DocumentList(Response):
    documents: list[DocumentOut]


class ExtractionOut(Response):
    record_id: int
    document_id: str
    method: str
    extractor: str
    created_at: str
    requires_human_review: bool
    result: dict[str, Any]
    verification: dict[str, Any]
    missing_fields: dict[str, Any]


class ResultsOut(Response):
    document_id: str
    record_id: int
    validated: bool
    stale: bool = False  # a newer extraction exists for this or a compared document
    validated_at: str | None = None
    missing_fields: dict[str, Any] | None = None
    consistency: dict[str, Any] | None = None
    compared_records: list[dict[str, Any]] = []
    policy_review: dict[str, Any] | None = None
    warnings: list[str] = []
    reviews: list[dict[str, Any]] = []


class SearchOut(Response):
    policy: dict[str, str]
    vector_backend: str
    fallback_reason: str | None
    notice: str
    passages: list[dict[str, Any]]


class ReviewOut(Response):
    review: dict[str, Any]
