"""Search the supplied policy. Passages are returned verbatim."""
from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api import schemas
from src.api.services import Services, get_services
from src.database.repository import Repository
from src.validation.policy_validator import NOTICE

router = APIRouter(prefix="/policies", tags=["policies"])


@router.post("/search", response_model=schemas.SearchOut)
def search(body: schemas.SearchRequest, services: Services = Depends(get_services)):
    retriever = services.retriever
    passages = retriever.search(body.query, method=body.method, top_k=body.top_k)
    meta = services.metadata
    with services.db.session() as session:
        Repository(session).audit("policy_searched", method=body.method,
                                  query_length=len(body.query), results=len(passages))
    return schemas.SearchOut(
        policy={k: str(v) for k, v in meta.model_dump(mode="json").items() if k in (
            "policy_id", "version", "title", "jurisdiction", "effective_date",
            "retrieval_date", "source_url")},
        vector_backend=retriever.vector_backend, fallback_reason=retriever.fallback_reason,
        notice=NOTICE, passages=[p.model_dump(mode="json") for p in passages])
