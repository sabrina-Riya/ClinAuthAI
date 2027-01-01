"""Application factory.

Run: python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
There is no authentication: bind to localhost only.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api.routes import documents, extraction, policies, reviews, validation
from src.api.schemas import DISCLAIMER
from src.api.services import Services, Settings
from src.database.repository import Repository


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = Services(settings or Settings())
        yield
        app.state.services.db.close()

    app = FastAPI(title="ClinAuth AI (prototype)", description=DISCLAIMER, lifespan=lifespan)
    for module in (documents, extraction, validation, policies, reviews):
        app.include_router(module.router)

    @app.middleware("http")
    async def prototype_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Prototype-Notice"] = "Synthetic data only. Not for clinical use."
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
        # Only locations and messages are returned or logged, never submitted values.
        detail = [{"loc": [str(p) for p in e["loc"]], "msg": e["msg"]} for e in error.errors()]
        if request.url.path == "/reviews":
            with request.app.state.services.db.session() as session:
                Repository(session).audit("review_rejected", errors=detail)
        return JSONResponse({"detail": detail, "disclaimer": DISCLAIMER}, status_code=422)

    return app


app = create_app()
