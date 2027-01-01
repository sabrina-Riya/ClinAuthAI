"""Assemble report data from the database. Nothing is inferred, summarised or scored."""
from __future__ import annotations

from typing import Any

from src.api.schemas import DISCLAIMER
from src.api.services import is_stale, review_dict
from src.database.models import utc_now
from src.database.repository import Repository


def build_report(repo: Repository, document_id: str) -> dict[str, Any]:
    document = repo.document(document_id)
    if document is None:
        raise ValueError(f"Document not found: {document_id}")
    record = repo.latest_record(document_id)
    data: dict[str, Any] = {
        "disclaimer": DISCLAIMER,
        "generated_at": utc_now(),
        "document": {
            "document_id": document.id, "file_name": document.file_name,
            "sha256": document.sha256, "page_count": document.page_count,
            "uploaded_at": document.uploaded_at,
            "text_methods": [f"page {p['page_number']}: {p['extraction_method']}"
                             for p in document.pages]},
        "extraction": None, "fields": [], "issues": [], "validation": None, "policy": None,
        "reviews": [review_dict(r) for r in repo.reviews(document_id)],
    }
    if record is None:
        return data
    data["extraction"] = {
        "record_id": record.id, "method": record.method, "extractor": record.extractor,
        "processed_at": record.created_at, "warnings": record.result["warnings"]}
    data["fields"] = [
        {"field_name": i.field_name, "value": i.value, "status": i.status, "quote": i.quote,
         "page_number": i.page_number, "source_document_id": i.source_document_id,
         "extraction_method": i.extraction_method, "verification": i.verification_outcome}
        for i in repo.evidence_items(record.id)]
    data["issues"] = record.missing_fields["findings"]

    row = repo.latest_validation(document_id)
    if row is None:
        return data
    current = row.record_id == record.id
    data["validation"] = {
        "validated_at": row.created_at, "record_id": row.record_id,
        "applies_to_current_extraction": current,
        "stale": is_stale(repo, row.compared_records, document_id, row.record_id),
        "compared_records": row.compared_records, "consistency": row.consistency,
        "warnings": row.warnings,
        "policy_review": row.policy_review if current else None}
    ids = [document_id, *(c["document_id"] for c in row.compared_records)]
    data["validation"]["ocr_documents"] = [
        i for i in ids
        if any(p["extraction_method"] == "tesseract_ocr" for p in repo.document(i).pages)]
    policy = repo.policy(row.policy_ref)
    data["policy"] = {key: getattr(policy, key) for key in (
        "policy_id", "version", "title", "jurisdiction", "effective_date", "retrieval_date",
        "source_url")}
    return data
