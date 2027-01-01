"""Record human reviewer actions. Original extraction rows are never changed."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from src.api import schemas
from src.api.services import Services, get_services, require_record, review_dict
from src.database.repository import Repository

router = APIRouter(prefix="/reviews", tags=["reviews"])


@router.post("", response_model=schemas.ReviewOut, status_code=201)
def create_review(body: schemas.ReviewRequest, services: Services = Depends(get_services)):
    with services.db.session() as session:
        repo = Repository(session)
        record = require_record(repo, body.document_id)
        if body.record_id is not None and body.record_id != record.id:
            raise HTTPException(409, "The extraction changed. Reload before reviewing.")
        original = record.result["information"][body.field_name]
        value = original["value"]
        if value is None and original["competing_values"]:
            value = [c["value"] for c in original["competing_values"]]
        review = repo.add_review(
            document_id=body.document_id, record_id=record.id, field_name=body.field_name,
            decision=body.decision, original_value=value, original_status=original["status"],
            corrected_value=body.corrected_value, comment=body.comment,
            reviewer=body.reviewer)
        repo.audit("review_recorded", body.document_id, actor=body.reviewer,
                   review_id=review.id, field_name=body.field_name, decision=body.decision)
        return schemas.ReviewOut(review=review_dict(review))
