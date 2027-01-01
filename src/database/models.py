"""Tables. Timestamps are ISO-8601 UTC strings because SQLite drops time zones.

Quotations are stored exactly as extracted. Rows are appended, not rewritten: a new
extraction or review adds rows, so earlier evidence stays available.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import JSON, CheckConstraint, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    file_name: Mapped[str] = mapped_column(String)
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    file_size_bytes: Mapped[int] = mapped_column(Integer)
    page_count: Mapped[int] = mapped_column(Integer)
    stored_path: Mapped[str] = mapped_column(String)
    pages: Mapped[list[dict[str, Any]]] = mapped_column(JSON)  # per-page text, never merged
    uploaded_at: Mapped[str] = mapped_column(String, default=utc_now)


class ClinicalRecord(Base):
    """One extraction run."""
    __tablename__ = "clinical_records"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id"), index=True)
    method: Mapped[str] = mapped_column(String)
    extractor: Mapped[str] = mapped_column(String)
    result: Mapped[dict[str, Any]] = mapped_column(JSON)
    verification: Mapped[dict[str, Any]] = mapped_column(JSON)
    missing_fields: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[str] = mapped_column(String, default=utc_now)


class EvidenceItem(Base):
    """One field (or one competing value of a field) with its provenance."""
    __tablename__ = "evidence_items"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    record_id: Mapped[int] = mapped_column(ForeignKey("clinical_records.id"), index=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id"), index=True)
    field_name: Mapped[str] = mapped_column(String)
    value: Mapped[Any] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String)
    quote: Mapped[str | None] = mapped_column(Text, nullable=True)  # verbatim
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_document_id: Mapped[str] = mapped_column(String)
    extraction_method: Mapped[str] = mapped_column(String)
    verification_outcome: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[str] = mapped_column(String, default=utc_now)


class Policy(Base):
    __tablename__ = "policies"
    id: Mapped[str] = mapped_column(String, primary_key=True)  # policy_id:vN
    policy_id: Mapped[str] = mapped_column(String)
    version: Mapped[str] = mapped_column(String)
    title: Mapped[str] = mapped_column(String)
    source: Mapped[str] = mapped_column(String)
    jurisdiction: Mapped[str] = mapped_column(String)
    effective_date: Mapped[str] = mapped_column(String)
    retrieval_date: Mapped[str] = mapped_column(String)
    source_url: Mapped[str] = mapped_column(String)
    sha256: Mapped[str] = mapped_column(String(64))
    loaded_at: Mapped[str] = mapped_column(String, default=utc_now)


class PolicyChunkRow(Base):
    __tablename__ = "policy_chunks"
    chunk_id: Mapped[str] = mapped_column(String, primary_key=True)
    policy_ref: Mapped[str] = mapped_column(ForeignKey("policies.id"), index=True)
    version: Mapped[str] = mapped_column(String)
    page: Mapped[int] = mapped_column(Integer)
    heading: Mapped[str] = mapped_column(String)
    text: Mapped[str] = mapped_column(Text)  # verbatim


class ValidationRow(Base):
    __tablename__ = "validation_results"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id"), index=True)
    record_id: Mapped[int] = mapped_column(ForeignKey("clinical_records.id"))
    policy_ref: Mapped[str] = mapped_column(ForeignKey("policies.id"))
    missing_fields: Mapped[dict[str, Any]] = mapped_column(JSON)
    consistency: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    compared_records: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    policy_review: Mapped[dict[str, Any]] = mapped_column(JSON)
    warnings: Mapped[list[str]] = mapped_column(JSON)
    created_at: Mapped[str] = mapped_column(String, default=utc_now)


class ReviewAction(Base):
    __tablename__ = "review_actions"
    __table_args__ = (CheckConstraint(
        "decision IN ('accepted','needs_review','corrected')", name="ck_review_decision"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id"), index=True)
    record_id: Mapped[int] = mapped_column(ForeignKey("clinical_records.id"))
    field_name: Mapped[str] = mapped_column(String)
    decision: Mapped[str] = mapped_column(String)
    original_value: Mapped[Any] = mapped_column(JSON, nullable=True)
    original_status: Mapped[str] = mapped_column(String)
    corrected_value: Mapped[Any] = mapped_column(JSON, nullable=True)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewer: Mapped[str] = mapped_column(String)  # self-declared; there is no authentication
    created_at: Mapped[str] = mapped_column(String, default=utc_now)


class AuditLog(Base):
    __tablename__ = "audit_logs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    event: Mapped[str] = mapped_column(String, index=True)
    document_id: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    actor: Mapped[str] = mapped_column(String)
    details: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[str] = mapped_column(String, default=utc_now)
