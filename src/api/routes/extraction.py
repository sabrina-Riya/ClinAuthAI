"""Run and read extraction."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from src.api import schemas
from src.api.services import (Services, clinical_document, get_services, require_document,
                              require_record)
from src.database.models import ClinicalRecord
from src.database.repository import Repository
from src.extraction.extraction_pipeline import EXTRACTORS, run_pipeline
from src.extraction.llm_adapter import LLMError
from src.extraction.llm_extractor import LLMOutputError

router = APIRouter(prefix="/documents", tags=["extraction"])


def _out(record: ClinicalRecord) -> schemas.ExtractionOut:
    unverified = any(c["outcome"] != "verified" for c in record.verification["checks"])
    return schemas.ExtractionOut(
        record_id=record.id, document_id=record.document_id, method=record.method,
        extractor=record.extractor, created_at=record.created_at,
        requires_human_review=unverified or bool(record.missing_fields["findings"]),
        result=record.result, verification=record.verification,
        missing_fields=record.missing_fields)


@router.post("/{document_id}/extract", response_model=schemas.ExtractionOut)
def extract(document_id: str, body: schemas.ExtractRequest | None = None,
            services: Services = Depends(get_services)):
    method = (body or schemas.ExtractRequest()).method
    with services.db.session() as session:
        document = clinical_document(require_document(Repository(session), document_id))
    try:  # outside any transaction: an LLM call can be slow
        output = run_pipeline(document, EXTRACTORS[method]())
    except (LLMError, LLMOutputError) as error:
        with services.db.session() as session:
            Repository(session).audit("extraction_failed", document_id, method=method,
                                      error=type(error).__name__)
        raise HTTPException(502, f"Extraction failed: {type(error).__name__}")
    with services.db.session() as session:
        repo = Repository(session)
        record = repo.add_record(method, output.result, output.verification,
                                 output.validation.model_dump(mode="json"))
        repo.audit("extraction_completed", document_id, record_id=record.id,
                   extractor=record.extractor)
        return _out(record)


@router.get("/{document_id}/extraction", response_model=schemas.ExtractionOut)
def get_extraction(document_id: str, services: Services = Depends(get_services)):
    with services.db.session() as session:
        return _out(require_record(Repository(session), document_id))
