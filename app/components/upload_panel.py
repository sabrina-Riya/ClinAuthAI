"""Sidebar: upload a PDF and choose the working document."""
from __future__ import annotations

import streamlit as st

from app.components import api_client as api


def render() -> str | None:
    st.sidebar.header("Documents")
    upload = st.sidebar.file_uploader("Synthetic PDF", type=["pdf"])
    if st.sidebar.button("Upload document", disabled=upload is None) and upload:
        try:
            created = api.post("/documents/upload", files={
                "file": (upload.name, upload.getvalue(), "application/pdf")})
            st.session_state["document_id"] = created["document_id"]
            st.sidebar.success(f"Uploaded {created['file_name']}")
        except api.APIError as error:
            st.sidebar.error(str(error))

    documents = api.get("/documents")["documents"]
    if not documents:
        return None
    names = {d["document_id"]: f"{d['file_name']} ({d['document_id']})" for d in documents}
    ids = list(names)
    if st.session_state.get("document_id") not in ids:
        st.session_state["document_id"] = ids[-1]
    selected = st.sidebar.selectbox("Working document", ids, format_func=names.get,
                                    key="document_id")

    method = st.sidebar.selectbox(
        "Extraction method", ["regex", "nlp", "llm"],
        help="llm uses an offline mock unless a provider is configured on the server.")
    if st.sidebar.button("Extract fields", type="primary"):
        try:
            api.post(f"/documents/{selected}/extract", json={"method": method})
            st.sidebar.success("Extraction stored")
        except api.APIError as error:
            st.sidebar.error(str(error))
    return selected
