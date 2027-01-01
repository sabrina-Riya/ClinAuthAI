"""All reads and writes. Callers own the session, so each request is one transaction."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.database.models import (AuditLog, ClinicalRecord, Document, EvidenceItem, Policy,
                                 PolicyChunkRow, ReviewAction, ValidationRow)
from src.extraction.evidence_verifier import VerificationReport
from src.extraction.schemas import ExtractionResult
from src.retrieval.policy_chunker import PolicyChunk
from src.retrieval.policy_metadata import PolicyMetadata


class Repository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def _add(self, row):
        self.session.add(row)
        self.session.flush()
        return row

    def audit(self, event: str, document_id: str | None = None, actor: str = "system",
              **details: Any) -> None:
        self._add(AuditLog(event=event, document_id=document_id, actor=actor, details=details))

    def audit_logs(self, document_id: str | None = None) -> list[AuditLog]:
        query = select(AuditLog).order_by(AuditLog.id)
        if document_id:
            query = query.where(AuditLog.document_id == document_id)
        return list(self.session.scalars(query))

    def add_document(self, **values: Any) -> Document:
        return self._add(Document(**values))

    def document(self, document_id: str) -> Document | None:
        return self.session.get(Document, document_id)

    def documents(self) -> list[Document]:
        return list(self.session.scalars(select(Document).order_by(Document.uploaded_at)))

    def add_record(self, method: str, result: ExtractionResult,
                   verification: VerificationReport,
                   missing_fields: dict[str, Any]) -> ClinicalRecord:
        record = self._add(ClinicalRecord(
            document_id=result.document_id, method=method, extractor=result.extractor,
            result=result.model_dump(mode="json"),
            verification=verification.model_dump(mode="json"), missing_fields=missing_fields))
        outcomes = {(c.field_name, c.page_number, c.quote): c.outcome
                    for c in verification.checks}
        for name, field in result.information:
            references = [(c.value, c.evidence.quote, c.evidence.page_number,
                           c.evidence.source_document_id)
                          for c in field.competing_values or []]
            if not references:
                references = [(field.value, field.evidence, field.page_number,
                               field.source_document_id)]
            for value, quote, page, source in references:
                self.session.add(EvidenceItem(
                    record_id=record.id, document_id=result.document_id, field_name=name,
                    value=value, status=field.status, quote=quote, page_number=page,
                    source_document_id=source, extraction_method=field.extraction_method,
                    verification_outcome=outcomes.get((name, page, quote))))
        self.session.flush()
        return record

    def latest_record(self, document_id: str,
                      method: str | None = None) -> ClinicalRecord | None:
        query = select(ClinicalRecord).where(ClinicalRecord.document_id == document_id)
        if method:
            query = query.where(ClinicalRecord.method == method)
        return self.session.scalars(query.order_by(ClinicalRecord.id.desc()).limit(1)).first()

    def evidence_items(self, record_id: int) -> list[EvidenceItem]:
        return list(self.session.scalars(select(EvidenceItem).where(
            EvidenceItem.record_id == record_id).order_by(EvidenceItem.id)))

    def save_policy(self, metadata: PolicyMetadata, chunks: Sequence[PolicyChunk]) -> str:
        """Insert once per version. Changed text under the same version is an error."""
        ref = f"{metadata.policy_id}:v{metadata.version}"
        existing = self.session.get(Policy, ref)
        if existing:
            stored = {c.chunk_id: c.text for c in self.policy_chunks(ref)}
            if existing.sha256 != metadata.sha256 or stored != {c.chunk_id: c.text for c in chunks}:
                raise ValueError(f"{ref}: stored policy differs from supplied files")
            return ref
        data = metadata.model_dump(mode="json")
        self._add(Policy(id=ref, **{k: data[k] for k in (
            "policy_id", "version", "title", "source", "jurisdiction", "effective_date",
            "retrieval_date", "source_url", "sha256")}))
        for c in chunks:
            self.session.add(PolicyChunkRow(chunk_id=c.chunk_id, policy_ref=ref,
                                            version=c.version, page=c.page,
                                            heading=c.heading, text=c.text))
        self.session.flush()
        return ref

    def policy(self, ref: str) -> Policy | None:
        return self.session.get(Policy, ref)

    def policy_chunks(self, ref: str) -> list[PolicyChunkRow]:
        return list(self.session.scalars(select(PolicyChunkRow).where(
            PolicyChunkRow.policy_ref == ref).order_by(PolicyChunkRow.chunk_id)))

    def add_validation(self, **values: Any) -> ValidationRow:
        return self._add(ValidationRow(**values))

    def latest_validation(self, document_id: str) -> ValidationRow | None:
        return self.session.scalars(select(ValidationRow).where(
            ValidationRow.document_id == document_id).order_by(
            ValidationRow.id.desc()).limit(1)).first()

    def add_review(self, **values: Any) -> ReviewAction:
        return self._add(ReviewAction(**values))

    def reviews(self, document_id: str) -> list[ReviewAction]:
        return list(self.session.scalars(select(ReviewAction).where(
            ReviewAction.document_id == document_id).order_by(ReviewAction.id)))
