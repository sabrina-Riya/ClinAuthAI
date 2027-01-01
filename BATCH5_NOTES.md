# Batch 5 (Steps 34-37)

PROTOTYPE - SYNTHETIC DATA ONLY - NOT FOR CLINICAL USE

## Run (from the project root)
    python -m pip install -r requirements.txt
    python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
    python -m streamlit run app/streamlit_app.py
    python -m pytest -q
    python scripts/render_test_pdfs.py     # makes synthetic PDFs to upload

## Settings (environment variables)
- CLINAUTH_DB_PATH (default data/app/clinauth.db), CLINAUTH_UPLOAD_DIR (beside the database)
- CLINAUTH_EMBEDDINGS=0 skips the embedding model (vector ranking becomes TF-IDF)
- CLINAUTH_REQUIRE_SYNTHETIC_MARKER (default 1): every page needs "SYNTHETIC TEST DOCUMENT"
- CLINAUTH_API_URL (dashboard only)

## Added beyond the request
- GET /documents, ?format=pdf|json on the report, the synthetic-marker check.

## Limitations
- No authentication; reviewer names are self-declared. Keep it on localhost.
- The verdict filter on reviewer text is a wording heuristic and can be evaded or over-match.
- Corrections are stored beside the extraction. Validation and comparison use the original.
- Documents are grouped by exact extracted patient_id, or by the IDs you pick.
- OCR errors can appear as false conflicts (seen on CA-P001B: "Fentanyl!").
- Policy applicability is not verified; the requirement mapping is pending human review.
- Audit log is an ordinary table, not tamper-proof. No database migrations.
- Embedding retrieval was not exercised; tests use the TF-IDF fallback.
- Add data/app/ to .gitignore.
