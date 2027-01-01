from __future__ import annotations

import pymupdf
import pytest

from conftest import render_pdf_from_text, synthetic_pdf
from src.database.repository import Repository


def _events(client) -> list[str]:
    with client.app.state.services.db.session() as session:
        return [a.event for a in Repository(session).audit_logs()]


def _processed(client, upload, name: str, method: str = "regex") -> str:
    document_id = upload(name)
    response = client.post(f"/documents/{document_id}/extract", json={"method": method})
    assert response.status_code == 200, response.text
    return document_id


def _pdf_post(client, data: bytes, name: str = "a.pdf"):
    return client.post("/documents/upload", files={"file": (name, data, "application/pdf")})


def test_upload_and_get_keeps_original_bytes(client, settings, upload):
    document_id = upload("CA-C001")
    body = client.get(f"/documents/{document_id}").json()
    assert "NOT FOR CLINICAL USE" in body["disclaimer"]
    assert body["extraction_methods"] == ["pymupdf"]
    assert (settings.upload_dir / f"{document_id}.pdf").read_bytes().startswith(b"%PDF")
    assert [d["document_id"] for d in client.get("/documents").json()["documents"]] == [document_id]
    assert "document_uploaded" in _events(client)


@pytest.mark.parametrize("data,status", [
    (b"hello", 415), (b"", 415), (b"%PDF-1.7 broken", 400),
    (render_pdf_from_text("A real looking note without any marker line at all."), 422),
])
def test_bad_uploads_are_rejected_and_not_kept(client, settings, data, status):
    response = _pdf_post(client, data)
    assert response.status_code in ((status, 400) if not data else (status,)), response.text
    assert list(settings.upload_dir.iterdir()) == []
    assert "upload_rejected" in _events(client)


def test_oversized_and_encrypted_uploads(client, settings):
    with pymupdf.open(stream=synthetic_pdf("CA-C001"), filetype="pdf") as document:
        locked = document.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x")
    assert _pdf_post(client, locked).status_code == 400
    settings.max_upload_bytes = 10
    assert _pdf_post(client, synthetic_pdf("CA-C001")).status_code == 413


def test_filename_cannot_escape_upload_folder(client, settings):
    body = _pdf_post(client, synthetic_pdf("CA-C001"), "../../evil<b>.pdf").json()
    assert "/" not in body["file_name"] and "<" not in body["file_name"]
    assert [p.name for p in settings.upload_dir.iterdir()] == [f"{body['document_id']}.pdf"]


def test_unknown_document_and_order_of_steps(client, upload):
    for path in ("", "/extraction", "/results", "/report"):
        assert client.get(f"/documents/DOC-nope{path}").status_code == 404
    document_id = upload("CA-C001")
    assert client.get(f"/documents/{document_id}/extraction").status_code == 409
    assert client.post(f"/documents/{document_id}/validate").status_code == 409


@pytest.mark.parametrize("method", ["regex", "nlp", "llm"])
def test_extraction_evidence_traces_to_stored_pages(client, upload, monkeypatch, method):
    monkeypatch.setenv("CLINAUTH_LLM_PROVIDER", "mock")
    document_id = _processed(client, upload, "CA-C001", method)
    body = client.get(f"/documents/{document_id}/extraction").json()
    assert len(body["result"]["information"]) == 20
    assert body["verification"]["checks"]
    assert all(c["outcome"] == "verified" for c in body["verification"]["checks"])


def test_bad_method_and_llm_failure(client, upload, monkeypatch):
    document_id = upload("CA-C001")
    url = f"/documents/{document_id}/extract"
    assert client.post(url, json={"method": "magic"}).status_code == 422
    monkeypatch.setenv("CLINAUTH_LLM_PROVIDER", "nonsense")
    assert client.post(url, json={"method": "llm"}).status_code == 502
    assert "extraction_failed" in _events(client)


def test_validate_single_document(client, upload):
    document_id = _processed(client, upload, "CA-C001")
    assert client.get(f"/documents/{document_id}/results").json()["validated"] is False
    body = client.post(f"/documents/{document_id}/validate").json()
    assert body["validated"] and body["consistency"] is None and not body["stale"]
    assert body["policy_review"]["version"] == "37"
    for finding in body["policy_review"]["findings"]:
        assert finding["requires_human_review"] is True
        flat = " ".join(finding["cited_passage"]["text"].split())
        assert " ".join(finding["policy_quote"].split()) in flat


def test_pair_is_compared_without_choosing_a_value(client, upload):
    first = _processed(client, upload, "CA-P001A")
    second = _processed(client, upload, "CA-P001B")
    body = client.post(f"/documents/{first}/validate").json()
    assert body["compared_records"][0]["document_id"] == second
    assert body["consistency"]["conflicts"]
    for conflict in body["consistency"]["conflicts"]:
        sources = {o["evidence"]["source_document_id"] for o in conflict["observations"]}
        assert sources == {first, second}
    # re-extracting a compared document marks the stored comparison as out of date
    client.post(f"/documents/{second}/extract")
    assert client.get(f"/documents/{first}/results").json()["stale"] is True


def test_compare_with_needs_same_method(client, upload):
    first = _processed(client, upload, "CA-P001A")
    second = _processed(client, upload, "CA-P001B", "nlp")
    response = client.post(f"/documents/{first}/validate", json={"compare_with": [second]})
    assert response.status_code == 409
    body = client.post(f"/documents/{first}/validate").json()
    assert body["consistency"] is None
    assert any("was not compared" in w for w in body["warnings"])


def test_policy_search_returns_verbatim_passages(client):
    body = client.post("/policies/search", json={"query": "sleepiness scale"}).json()
    services = client.app.state.services
    texts = {c.chunk_id: c.text for c in services.chunks}
    assert body["passages"]
    assert all(p["text"] == texts[p["chunk_id"]] and p["page"] >= 1 for p in body["passages"])
    assert body["vector_backend"] == "tfidf_fallback"
    assert client.post("/policies/search", json={"query": "  "}).status_code == 422


def _review(document_id: str, **changes):
    return {"document_id": document_id, "field_name": "bmi", "decision": "accepted",
            "reviewer": "Tester", **changes}


def test_review_correction_keeps_original(client, upload):
    document_id = _processed(client, upload, "CA-C001")
    url = f"/documents/{document_id}/extraction"
    before = client.get(url).json()["result"]
    response = client.post("/reviews", json=_review(
        document_id, decision="corrected", corrected_value="31 kg/m2"))
    assert response.status_code == 201, response.text
    assert response.json()["review"]["original_value"] == before["information"]["bmi"]["value"]
    assert client.get(url).json()["result"] == before
    assert "review_recorded" in _events(client)


@pytest.mark.parametrize("changes", [
    {"decision": "approved"}, {"decision": "denied"}, {"verdict": "approve"},
    {"comment": "Approved"}, {"comment": "Request is denied"},
    {"comment": "The test is covered"}, {"comment": "Not covered"},
    {"comment": "This PSG is not medically necessary"},
    {"decision": "corrected", "corrected_value": "deny coverage"},
    {"decision": "corrected"}, {"corrected_value": "x"}, {"field_name": "nope"},
])
def test_verdicts_and_invalid_reviews_rejected(client, upload, changes):
    document_id = _processed(client, upload, "CA-C001")
    assert client.post("/reviews", json=_review(document_id, **changes)).status_code == 422
    assert client.get(f"/documents/{document_id}/results").json()["reviews"] == []
    assert "review_rejected" in _events(client)


def test_clinical_wording_is_not_mistaken_for_a_verdict(client, upload):
    document_id = _processed(client, upload, "CA-C001")
    for comment in ("Patient denies snoring on page 2.", "Patient denies any prior sleep study.",
                    "Note says the leg was covered in a dressing."):
        body = _review(document_id, comment=comment)
        assert client.post("/reviews", json=body).status_code == 201, comment


def test_stale_record_review_is_refused(client, upload):
    document_id = _processed(client, upload, "CA-C001")
    old = client.get(f"/documents/{document_id}/extraction").json()["record_id"]
    client.post(f"/documents/{document_id}/extract")
    assert client.post("/reviews", json=_review(document_id, record_id=old)).status_code == 409


def test_openapi_has_no_verdict_route(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert not [p for p in paths if any(w in p for w in ("approve", "deny", "decision"))]
    assert client.get("/documents").headers["X-Prototype-Notice"]
