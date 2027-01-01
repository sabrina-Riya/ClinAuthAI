"""Runs the real Streamlit script against an in-process API."""
from __future__ import annotations

from contextlib import nullcontext

from streamlit.testing.v1 import AppTest

from app.components import api_client
from conftest import ROOT


def _app(client, monkeypatch) -> AppTest:
    monkeypatch.setattr(api_client, "make_client", lambda: nullcontext(client))
    return AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=60)


def _button(app: AppTest, label: str):
    return next(b for b in app.button if b.label == label)


def test_empty_dashboard_shows_banner(client, monkeypatch):
    app = _app(client, monkeypatch).run()
    assert not app.exception
    assert any("PROTOTYPE — SYNTHETIC DATA ONLY — NOT FOR CLINICAL USE" in m.value
               for m in app.markdown)


def test_extract_review_validate_and_search(client, upload, monkeypatch):
    document_id = upload("CA-P001A")
    second = upload("CA-P001B")
    client.post(f"/documents/{second}/extract")
    app = _app(client, monkeypatch).run()
    app.selectbox(key="document_id").select(document_id).run()
    _button(app, "Extract fields").click().run()
    app.text_input(key="reviewer").input("Tester").run()
    _button(app, "Save review").click().run()
    _button(app, "Run validation").click().run()
    next(t for t in app.text_input if t.label == "Search the CMS policy").input("sleepiness")
    _button(app, "Search policy").click().run()
    assert not app.exception and not app.error
    results = client.get(f"/documents/{document_id}/results").json()
    assert results["validated"] and results["reviews"][0]["decision"] == "accepted"
    assert any(e.label.startswith("L36593-") for e in app.expander)
    page_text = " ".join(str(m.value) for m in [*app.markdown, *app.caption]).lower()
    assert "accuracy" not in page_text and "confidence" not in page_text
