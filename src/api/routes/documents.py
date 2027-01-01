"""Upload, inspect and report on documents."""
from __future__ import annotations

import re
import uuid
from pathlib import Path, PurePosixPath
from typing import Literal

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response

from src.api import schemas
from src.api.services import Services, get_services, require_document
from src.database.models import Document
from src.database.repository import Repository
from src.ingestion.ocr_engine import OCRError, OCRUnavailableError
from src.ingestion.pdf_loader import NotAPDFError, PDFError
from src.ingestion.text_extractor import extract_document
from src.reporting.report_builder import build_report
from src.reporting.report_exporter import render_html, render_pdf

router = APIRouter(prefix="/documents", tags=["documents"])
SYNTHETIC_MARKER = "SYNTHETIC TEST DOCUMENT"


def _safe_name(name: str | None) -> str:
    base = PurePosixPath((name or "").replace("\\", "/")).name
    return re.sub(r"[^A-Za-z0-9._ -]", "_", base)[:120] or "upload.pdf"


def _out(row: Document) -> schemas.DocumentOut:
    return schemas.DocumentOut(
        document_id=row.id, file_name=row.file_name, sha256=row.sha256,
        file_size_bytes=row.file_size_bytes, page_count=row.page_count,
        uploaded_at=row.uploaded_at,
        extraction_methods=sorted({p["extraction_method"] for p in row.pages}),
        page_warnings=[f"page {p['page_number']}: {w}" for p in row.pages for w in p["warnings"]])


@router.post("/upload", response_model=schemas.DocumentOut, status_code=201)
def upload(file: UploadFile = File(...), services: Services = Depends(get_services)):
    settings = services.settings
    data = file.file.read(settings.max_upload_bytes + 1)
    name = _safe_name(file.filename)

    def reject(status: int, reason: str) -> HTTPException:
        with services.db.session() as session:
            Repository(session).audit("upload_rejected", file_name=name, reason=reason)
        return HTTPException(status, reason)

    if len(data) > settings.max_upload_bytes:
        raise reject(413, f"File exceeds {settings.max_upload_bytes} bytes")
    document_id = f"DOC-{uuid.uuid4().hex[:12]}"
    path: Path = settings.upload_dir / f"{document_id}.pdf"
    path.write_bytes(data)  # the original is kept byte for byte
    stored = False
    try:
        try:
            extracted = extract_document(path, document_id=document_id)
        except NotAPDFError:
            raise reject(415, "Not a PDF file")
        except PDFError as error:
            raise reject(400, f"Unreadable PDF: {type(error).__name__}")
        except OCRUnavailableError:
            raise reject(503, "This PDF needs OCR, but Tesseract is not available")
        except OCRError:
            raise reject(422, "OCR failed for this PDF")
        if settings.require_synthetic_marker and not all(
                SYNTHETIC_MARKER in " ".join(p.text.split()).upper() for p in extracted.pages):
            raise reject(422, f"Every page must carry the marker '{SYNTHETIC_MARKER}'. "
                              "This prototype accepts synthetic documents only.")
        with services.db.session() as session:
            repo = Repository(session)
            row = repo.add_document(
                id=document_id, file_name=name, sha256=extracted.metadata.sha256,
                file_size_bytes=len(data), page_count=extracted.metadata.page_count,
                stored_path=str(path), pages=[p.model_dump(mode="json") for p in extracted.pages])
            repo.audit("document_uploaded", document_id, sha256=row.sha256,
                       pages=row.page_count)
            out = _out(row)
        stored = True
        return out
    finally:
        if not stored:
            path.unlink(missing_ok=True)


@router.get("", response_model=schemas.DocumentList)
def list_documents(services: Services = Depends(get_services)):
    with services.db.session() as session:
        return schemas.DocumentList(documents=[_out(d) for d in Repository(session).documents()])


@router.get("/{document_id}", response_model=schemas.DocumentOut)
def get_document(document_id: str, services: Services = Depends(get_services)):
    with services.db.session() as session:
        return _out(require_document(Repository(session), document_id))


@router.get("/{document_id}/report")
def report(document_id: str, format: Literal["html", "pdf", "json"] = "html",
           services: Services = Depends(get_services)):
    with services.db.session() as session:
        repo = Repository(session)
        require_document(repo, document_id)
        data = build_report(repo, document_id)
        repo.audit("report_generated", document_id, format=format)
    if format == "json":
        return data
    headers = {"Content-Disposition":
               f'attachment; filename="{document_id}-report.{format}"',
               "X-Content-Type-Options": "nosniff"}
    if format == "pdf":
        return Response(render_pdf(data), media_type="application/pdf", headers=headers)
    return HTMLResponse(render_html(data), headers={
        **headers, "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"})
