"""Versioned metadata for a supplied policy document."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

NonBlank = Annotated[str, StringConstraints(pattern=r"\S")]


class PolicyMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_id: NonBlank
    version: NonBlank
    title: NonBlank
    source: NonBlank
    document_type: NonBlank
    jurisdiction: NonBlank
    effective_date: date
    retrieval_date: date
    source_url: NonBlank
    source_file: NonBlank
    sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


def load_metadata(path: str | Path) -> PolicyMetadata:
    return PolicyMetadata.model_validate_json(Path(path).read_text(encoding="utf-8"))
