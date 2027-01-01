"""Completeness, cross-document consistency and policy documentation checks."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from src.api import schemas
from src.api.services import (Services, clinical_document, get_services, is_stale,
                              require_document, require_record, review_dict, stored_result)
from src.consistency.consistency_checker import check_consistency
from src.database.models import ClinicalRecord, ValidationRow
from src.database.repository import Repository
from src.extraction.evidence_verifier import VerificationReport
from src.validation.missing_field_validator import validate
from src.validation.policy_validator import validate_against_policy

router = APIRouter(prefix="/documents", tags=["validation"])


def _patient_id(record: ClinicalRecord) -> str | None:
    field = record.result["information"]["patient_id"]
    return " ".join(field["value"].split()).casefold() if field["status"] == "explicit" else None


def _others(repo: Repository, record: ClinicalRecord,
            requested: list[str] | None, warnings: list[str]) -> list[ClinicalRecord]:
    """Records to compare. Comparison only uses results from the same extractor."""
    if requested is not None:
        ids = [i for i in dict.fromkeys(requested) if i != record.document_id]
        chosen = []
        for other_id in ids:
            require_document(repo, other_id)
            other = repo.latest_record(other_id, record.method)
            if other is None:
                raise HTTPException(409, f"Extract {other_id} with '{record.method}' first")
            chosen.append(other)
        return chosen
    key = _patient_id(record)
    if key is None:
        warnings.append("patient_id is not explicit: no documents were grouped automatically.")
        return []
    matches = []
    for document in repo.documents():
        if document.id == record.document_id:
            continue
        latest = repo.latest_record(document.id)
        if latest is None or _patient_id(latest) != key:
            continue
        if latest.method != record.method:
            warnings.append(f"{document.id} was not compared: extracted with '{latest.method}'.")
            continue
        matches.append(latest)
    return matches


def _results(repo: Repository, record: ClinicalRecord,
             row: ValidationRow | None) -> schemas.ResultsOut:
    reviews = [review_dict(r) for r in repo.reviews(record.document_id)]
    if row is None:
        return schemas.ResultsOut(document_id=record.document_id, record_id=record.id,
                                  validated=False, reviews=reviews)
    return schemas.ResultsOut(
        document_id=record.document_id, record_id=row.record_id, validated=True,
        stale=is_stale(repo, row.compared_records, record.document_id, row.record_id),
        validated_at=row.created_at, missing_fields=row.missing_fields,
        consistency=row.consistency, compared_records=row.compared_records,
        policy_review=row.policy_review, warnings=row.warnings, reviews=reviews)


@router.post("/{document_id}/validate", response_model=schemas.ResultsOut)
def run_validation(document_id: str, body: schemas.ValidateRequest | None = None,
                   services: Services = Depends(get_services)):
    requested = body.compare_with if body else None
    retriever = services.retriever
    with services.db.session() as session:
        repo = Repository(session)
        record = require_record(repo, document_id)
        result = stored_result(record)
        document = clinical_document(require_document(repo, document_id))
        warnings: list[str] = []
        others = _others(repo, record, requested, warnings)
        consistency = None
        if others:
            key = _patient_id(record) or "unconfirmed"
            report = check_consistency(key, [result, *map(stored_result, others)])
            consistency = report.model_dump(mode="json")
            warnings.extend(report.warnings)
        else:
            warnings.append("No other document was compared; consistency was not assessed.")
        missing = validate(result, VerificationReport.model_validate(record.verification))
        review = validate_against_policy(result, services.requirements, retriever, document)
        row = repo.add_validation(
            document_id=document_id, record_id=record.id, policy_ref=services.policy_ref,
            missing_fields=missing.model_dump(mode="json"), consistency=consistency,
            compared_records=[{"document_id": o.document_id, "record_id": o.id}
                              for o in others],
            policy_review=review.model_dump(mode="json"),
            warnings=[*warnings, *review.warnings])
        repo.audit("validation_completed", document_id, validation_id=row.id,
                   record_id=record.id, compared=[o.document_id for o in others])
        return _results(repo, record, row)


@router.get("/{document_id}/results", response_model=schemas.ResultsOut)
def get_results(document_id: str, services: Services = Depends(get_services)):
    with services.db.session() as session:
        repo = Repository(session)
        record = require_record(repo, document_id)
        return _results(repo, record, repo.latest_validation(document_id))
