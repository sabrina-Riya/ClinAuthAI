from __future__ import annotations

import html

import pymupdf

from src.database.repository import Repository
from src.reporting.report_builder import build_report
from src.reporting.report_exporter import render_html


def _ready(client, upload) -> str:
    first, second = upload("CA-P001A"), upload("CA-P001B")
    for document_id in (second, first):
        client.post(f"/documents/{document_id}/extract")
    client.post(f"/documents/{first}/validate")
    client.post("/reviews", json={
        "document_id": first, "field_name": "symptom_duration", "decision": "needs_review",
        "reviewer": "Tester", "comment": "Check <script>alert(1)</script> wording"})
    return first


def test_html_report_contents_and_escaping(client, upload):
    document_id = _ready(client, upload)
    response = client.get(f"/documents/{document_id}/report")
    text = response.text
    assert response.status_code == 200 and "attachment" in response.headers["content-disposition"]
    for expected in (
            "NOT FOR CLINICAL USE", document_id, "Processing date:", "Extraction method: regex",
            "Extracted fields", "Missing, uncertain and conflicting fields",
            "Cross-document inconsistencies", "Cited policy passages", "L36593 version 37",
            "page 13", "Human review actions", "needs review"):
        assert expected in text, expected
    assert "<script>" not in text and "&lt;script&gt;" in text
    assert "http-equiv" not in text and "<link" not in text and "src=" not in text
    data = client.get(f"/documents/{document_id}/report", params={"format": "json"}).json()
    for field in data["fields"]:
        if field["quote"]:
            assert html.escape(field["quote"]) in text


def test_pdf_report_has_notice_on_every_page(client, upload):
    document_id = _ready(client, upload)
    response = client.get(f"/documents/{document_id}/report", params={"format": "pdf"})
    assert response.status_code == 200
    with pymupdf.open(stream=response.content, filetype="pdf") as pdf:
        pages = [" ".join(p.get_text().split()) for p in pdf]
    assert all("NOT FOR CLINICAL USE" in p for p in pages)
    everything = " ".join(pages)
    for expected in (document_id, "Cited policy passages", "Human review actions"):
        assert expected in everything


def test_report_before_extraction_says_so(client, upload):
    document_id = upload("CA-C001")
    text = client.get(f"/documents/{document_id}/report").text
    assert "not processed" in text and "No extraction has been run." in text


def test_report_does_not_reuse_validation_of_old_extraction(client, upload):
    document_id = _ready(client, upload)
    client.post(f"/documents/{document_id}/extract")
    with client.app.state.services.db.session() as session:
        data = build_report(Repository(session), document_id)
    assert data["validation"]["applies_to_current_extraction"] is False
    text = render_html(data)
    assert "Validate again" in text and "Not assessed for the current extraction." in text
    assert "made on an earlier extraction" in text


def test_ocr_sourced_comparison_is_flagged(client, upload):
    document_id = _ready(client, upload)
    with client.app.state.services.db.session() as session:
        data = build_report(Repository(session), document_id)
    assert data["validation"]["ocr_documents"] == []
    data["validation"]["ocr_documents"] = ["DOC-x"]
    assert "may be a reading error" in render_html(data)
