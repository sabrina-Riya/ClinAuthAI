"""Reviewer dashboard.

Run from the project root: python -m streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components import (evidence_view, extraction_view, review_panel,  # noqa: E402
                            upload_panel, validation_view)
from app.components import api_client as api  # noqa: E402

BANNER = "PROTOTYPE — SYNTHETIC DATA ONLY — NOT FOR CLINICAL USE"

st.set_page_config(page_title="ClinAuth AI reviewer", layout="wide")
# Static markup only; no document text is ever passed to unsafe_allow_html.
st.markdown(
    f"""<div role="alert" style="background:repeating-linear-gradient(135deg,#17222b 0 14px,
#ffd23f 14px 28px);padding:8px;margin-bottom:12px">
<div style="background:#ffd23f;color:#111;font-weight:800;font-size:1.25rem;text-align:center;
padding:10px">{BANNER}</div></div>""",
    unsafe_allow_html=True)
st.title("Documentation review")
st.caption("Shows what documents state and what policy says. It does not diagnose, recommend "
           "treatment, or approve or deny anything.")


def main() -> None:
    document_id = upload_panel.render()
    review_tab, check_tab, policy_tab, export_tab = st.tabs(
        ["Fields and evidence", "Missing and conflicts", "Policy search", "Report"])
    with policy_tab:
        evidence_view.render_policy_search()
    if document_id is None:
        with review_tab:
            st.info("Upload a synthetic PDF from the sidebar to begin.")
        return
    with export_tab:
        review_panel.render_export(document_id)
    try:
        extraction = api.get(f"/documents/{document_id}/extraction")
    except api.APIError as error:
        for tab in (review_tab, check_tab):
            with tab:
                st.info(str(error))
        return
    with review_tab:
        left, right = st.columns([3, 2], gap="large")
        with left:
            extraction_view.render(extraction)
        with right:
            name = evidence_view.render_field(extraction)
            st.divider()
            review_panel.render(document_id, extraction, name)
    with check_tab:
        validation_view.render(document_id, extraction)


try:
    main()
except api.APIError as error:
    st.error(str(error))
