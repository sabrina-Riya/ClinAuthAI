"""Build small in-memory ClinicalDocuments for tests (invented, non-patient text)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.extraction.schemas import ClinicalDocument  # noqa: E402


def document(*pages: str, document_id: str = "T1") -> ClinicalDocument:
    return ClinicalDocument(
        metadata={"document_id": document_id, "file_name": f"{document_id}.pdf",
                  "file_size_bytes": 1, "sha256": "0" * 64, "page_count": len(pages)},
        pages=[{"page_number": n, "extraction_method": "pymupdf", "text": text,
                "raw_text": text, "char_count": len("".join(text.split()))}
               for n, text in enumerate(pages, 1)])


def note(symptom: str = "Symptom duration: 8 months.", patient_id: str = "abc-123",
         date: str = "2026-01-05") -> str:
    return f"""PATIENT
Patient name: Test Person
Patient ID: {patient_id}
Sex: female
RECORD HISTORY
Most recent encounter date: {date}
MEDICATIONS
Active medications on record:
- Drug A 10 MG
- Drug B 5 MG
SLEEP HISTORY
{symptom}"""
