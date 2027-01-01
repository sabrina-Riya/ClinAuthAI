"""Shared state and orchestration over the existing pipeline modules."""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request

from src.database.connection import Database, default_db_path
from src.database.models import ClinicalRecord, Document, ReviewAction
from src.database.repository import Repository
from src.extraction.schemas import ClinicalDocument, ExtractionResult
from src.retrieval.policy_chunker import CHUNKS_PATH, METADATA_PATH, load_chunks
from src.retrieval.policy_metadata import PolicyMetadata, load_metadata
from src.retrieval.retriever import PolicyRetriever
from src.validation.policy_validator import (REQUIREMENTS_PATH, RequirementSet,
                                             load_requirements)


def env_flag(name: str, default: bool) -> bool:
    return os.environ.get(name, "1" if default else "0").strip().lower() in ("1", "true", "yes")


@dataclass
class Settings:
    db_path: Path = field(default_factory=default_db_path)
    upload_dir: Path | None = None
    max_upload_bytes: int = 10 * 1024 * 1024
    use_embeddings: bool = field(
        default_factory=lambda: env_flag("CLINAUTH_EMBEDDINGS", True))
    require_synthetic_marker: bool = field(
        default_factory=lambda: env_flag("CLINAUTH_REQUIRE_SYNTHETIC_MARKER", True))

    def __post_init__(self) -> None:
        self.db_path = Path(self.db_path)
        self.upload_dir = Path(self.upload_dir or os.environ.get(
            "CLINAUTH_UPLOAD_DIR", self.db_path.parent / "uploads"))


class Services:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db = Database(settings.db_path)
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        self.metadata: PolicyMetadata = load_metadata(METADATA_PATH)
        self.chunks = load_chunks(CHUNKS_PATH)
        self.requirements: RequirementSet = load_requirements(REQUIREMENTS_PATH, self.chunks)
        with self.db.session() as session:
            self.policy_ref = Repository(session).save_policy(self.metadata, self.chunks)
        self._retriever: PolicyRetriever | None = None
        self._lock = threading.Lock()

    @property
    def retriever(self) -> PolicyRetriever:
        with self._lock:  # built on first use: loading an embedding model is slow
            if self._retriever is None:
                self._retriever = PolicyRetriever(
                    self.chunks, use_embeddings=self.settings.use_embeddings)
            return self._retriever


def get_services(request: Request) -> Services:
    return request.app.state.services


def require_document(repo: Repository, document_id: str) -> Document:
    document = repo.document(document_id)
    if document is None:
        raise HTTPException(404, f"Document not found: {document_id}")
    return document


def require_record(repo: Repository, document_id: str) -> ClinicalRecord:
    require_document(repo, document_id)
    record = repo.latest_record(document_id)
    if record is None:
        raise HTTPException(409, "Run extraction on this document first")
    return record


def clinical_document(row: Document) -> ClinicalDocument:
    return ClinicalDocument(
        metadata={"document_id": row.id, "file_name": row.file_name, "sha256": row.sha256,
                  "file_size_bytes": row.file_size_bytes, "page_count": row.page_count},
        pages=row.pages)


def stored_result(record: ClinicalRecord) -> ExtractionResult:
    return ExtractionResult.model_validate(record.result)


def review_dict(review: ReviewAction) -> dict[str, Any]:
    return {key: getattr(review, key) for key in (
        "id", "document_id", "record_id", "field_name", "decision", "original_value",
        "original_status", "corrected_value", "comment", "reviewer", "created_at")}


def is_stale(repo: Repository, compared: list[dict[str, Any]], document_id: str,
             record_id: int) -> bool:
    """True if any record used by a validation has since been replaced."""
    pairs = [(document_id, record_id),
             *((c["document_id"], c["record_id"]) for c in compared)]
    return any(repo.latest_record(d).id != r for d, r in pairs)
