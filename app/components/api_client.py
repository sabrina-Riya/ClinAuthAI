"""Thin HTTP client for the ClinAuth API (CLINAUTH_API_URL)."""
from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

DEFAULT_URL = "http://127.0.0.1:8000"


class APIError(Exception):
    """The request failed; the message is safe to show to the reviewer."""


def make_client() -> httpx.Client:
    return httpx.Client(base_url=os.environ.get("CLINAUTH_API_URL", DEFAULT_URL), timeout=180)


def _send(method: str, path: str, **kwargs: Any):
    try:
        with make_client() as client:
            response = client.request(method, path, **kwargs)
    except httpx.HTTPError as error:
        raise APIError(f"Cannot reach the API ({type(error).__name__}). "
                       "Start the FastAPI server, then reload.") from error
    if response.status_code >= 400:
        try:
            detail = response.json()["detail"]
        except (ValueError, KeyError):
            detail = response.reason_phrase
        if isinstance(detail, list):
            detail = "; ".join(d["msg"] for d in detail)
        raise APIError(str(detail))
    return response


def get(path: str, **kwargs: Any) -> dict[str, Any]:
    return _send("GET", path, **kwargs).json()


def post(path: str, **kwargs: Any) -> dict[str, Any]:
    return _send("POST", path, **kwargs).json()


def download(path: str, **kwargs: Any) -> bytes:
    return _send("GET", path, **kwargs).content


def show_value(value: Any) -> str:
    if value is None:
        return "not extracted"
    return "; ".join(value) if isinstance(value, list) else str(value)


def quote_block(text: str) -> None:
    """Verbatim text, never interpreted as markdown or HTML."""
    st.code(text, language=None, wrap_lines=True)
