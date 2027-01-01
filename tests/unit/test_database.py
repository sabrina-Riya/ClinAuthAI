from __future__ import annotations

from datetime import datetime

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from helpers import document, note
from src.database.connection import Database
from src.database.repository import Repository
from src.extraction.extraction_pipeline import run_pipeline
from src.extraction.regex_extractor import RegexExtractor
from src.retrieval.policy_chunker import CHUNKS_PATH, METADATA_PATH, load_chunks
from src.retrieval.policy_metadata import load_metadata


@pytest.fixture
def db(tmp_path):
    database = Database(tmp_path / "t.db")
    yield database
    database.close()


def _add(repo: Repository) -> str:
    repo.add_document(id="T1", file_name="T1.pdf", sha256="0" * 64, file_size_bytes=1,
                      page_count=1, stored_path="x", pages=[])
    return "T1"


def test_all_tables_exist(db):
    assert set(inspect(db.engine).get_table_names()) == {
        "documents", "clinical_records", "evidence_items", "policies", "policy_chunks",
        "validation_results", "review_actions", "audit_logs"}


def test_evidence_is_stored_verbatim_with_page_and_time(db):
    output = run_pipeline(document(note()), RegexExtractor())
    with db.session() as session:
        repo = Repository(session)
        _add(repo)
        record_id = repo.add_record("regex", output.result, output.verification,
                                    output.validation.model_dump(mode="json")).id
    with db.session() as session:
        items = {i.field_name: i for i in Repository(session).evidence_items(record_id)}
    assert len(items) == 20
    bmi, name = items["bmi"], items["patient_name"]
    assert bmi.status == "missing" and bmi.quote is None and bmi.value is None
    assert name.quote == output.result.information.patient_name.evidence
    assert name.page_number == 1 and name.verification_outcome == "verified"
    assert datetime.fromisoformat(name.created_at).utcoffset() is not None


def test_policy_saved_once_and_changes_refused(db):
    metadata, chunks = load_metadata(METADATA_PATH), load_chunks(CHUNKS_PATH)
    with db.session() as session:
        repo = Repository(session)
        ref = repo.save_policy(metadata, chunks)
        assert repo.save_policy(metadata, chunks) == ref
        assert repo.policy(ref).version == "37"
        assert {c.chunk_id: c.text for c in repo.policy_chunks(ref)} == {
            c.chunk_id: c.text for c in chunks}
        changed = [chunks[0].model_copy(update={"text": "altered"}), *chunks[1:]]
        with pytest.raises(ValueError):
            repo.save_policy(metadata, changed)


def test_constraints_and_rollback(db):
    with pytest.raises(IntegrityError):
        with db.session() as session:
            repo = Repository(session)
            _add(repo)
            repo.add_review(document_id="T1", record_id=999, field_name="bmi",
                            decision="approved", original_status="missing", reviewer="r")
    with db.session() as session:
        assert Repository(session).document("T1") is None
