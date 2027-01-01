"""Shared fixtures. All documents here are rendered from supplied synthetic text."""
from __future__ import annotations

import sys
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api.main import create_app  # noqa: E402
from src.api.services import Settings  # noqa: E402

TXT_DIR = ROOT / "data/synthetic_documents/txt"


def render_pdf_from_text(text: str) -> bytes:
    """One PDF page per form-feed block, as plain text."""
    with pymupdf.open() as document:
        for page_text in text.split("\f"):
            page = document.new_page()
            left = page.insert_textbox(pymupdf.Rect(40, 40, 555, 800), page_text.strip("\n"),
                                       fontsize=9)
            assert left >= 0, "text does not fit on one page"
        return document.tobytes()


def synthetic_pdf(name: str) -> bytes:
    return render_pdf_from_text((TXT_DIR / f"{name}.txt").read_text(encoding="utf-8-sig"))


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(db_path=tmp_path / "test.db", upload_dir=tmp_path / "uploads",
                    use_embeddings=False, require_synthetic_marker=True)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture
def upload(client):
    def _upload(name: str) -> str:
        response = client.post("/documents/upload", files={
            "file": (f"{name}.pdf", synthetic_pdf(name), "application/pdf")})
        assert response.status_code == 201, response.text
        return response.json()["document_id"]
    return _upload
