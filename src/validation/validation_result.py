"""Result models for documentation completeness."""
from __future__ import annotations

from typing import Literal

from src.extraction.schemas import EvidenceReference, StrictModel

IssueStatus = Literal["missing", "uncertain", "conflicting"]


class ValidationFinding(StrictModel):
    field_name: str
    status: IssueStatus
    message: str
    evidence: list[EvidenceReference] = []


class ValidationResult(StrictModel):
    document_id: str
    extractor: str
    required_fields: list[str]
    findings: list[ValidationFinding]

    def fields_with(self, status: IssueStatus) -> list[str]:
        return [f.field_name for f in self.findings if f.status == status]

    @property
    def complete(self) -> bool:
        return not self.findings
