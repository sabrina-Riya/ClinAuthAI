"""Record reviewer decisions and export the report."""
from __future__ import annotations

from typing import Any

import streamlit as st

from app.components import api_client as api

LIST_FIELDS = ("active_conditions", "active_medications")
DECISIONS = {"accepted": "Accept extraction", "needs_review": "Needs review",
             "corrected": "Correct value"}


def render(document_id: str, extraction: dict[str, Any], name: str) -> None:
    fields = extraction["result"]["information"]
    reviewer = st.text_input("Reviewer name", key="reviewer",
                             help="Self-declared. This prototype has no sign-in.")
    st.markdown(f"**Reviewing: {name.replace('_', ' ')}**")
    st.text(f"Extracted value: {api.show_value(fields[name]['value'])}")
    scope = f"{document_id}-{extraction['record_id']}-{name}"  # inputs never carry over
    decision = st.radio("Decision about the extraction", list(DECISIONS),
                        format_func=DECISIONS.get, horizontal=True,
                        key=f"decision-{scope}")
    corrected = None
    if decision == "corrected":
        if name in LIST_FIELDS:
            text = st.text_area("Corrected items, one per line", key=f"items-{scope}")
            corrected = [line.strip() for line in text.splitlines() if line.strip()] or None
        else:
            corrected = st.text_input("Corrected value", key=f"value-{scope}").strip() or None
    comment = st.text_area("Comment (optional)", key=f"comment-{scope}").strip() or None
    if st.button("Save review", type="primary"):
        if not reviewer.strip():
            st.error("Enter your name before saving.")
        else:
            try:
                api.post("/reviews", json={
                    "document_id": document_id, "record_id": extraction["record_id"],
                    "field_name": name, "decision": decision, "reviewer": reviewer,
                    "corrected_value": corrected, "comment": comment})
                st.success("Review saved. The original extraction is unchanged.")
            except api.APIError as error:
                st.error(str(error))

    history = api.get(f"/documents/{document_id}/results")["reviews"]
    if history:
        st.subheader("Saved reviews")
        st.dataframe([{"Field": r["field_name"].replace("_", " "),
                       "Decision": r["decision"].replace("_", " "),
                       "Correction": "" if r["corrected_value"] is None
                       else api.show_value(r["corrected_value"]),
                       "Comment": r["comment"] or "", "Reviewer": r["reviewer"],
                       "Time (UTC)": r["created_at"][:19]} for r in history],
                     hide_index=True, width="stretch")


def render_export(document_id: str) -> None:
    st.write("The report reflects what is stored at the moment you prepare it.")
    kind = st.radio("Format", ["html", "pdf"], horizontal=True, format_func=str.upper)
    if st.button("Prepare report"):
        try:
            content = api.download(f"/documents/{document_id}/report", params={"format": kind})
        except api.APIError as error:
            st.error(str(error))
            return
        st.download_button(
            f"Download {kind.upper()} report", content, f"{document_id}-report.{kind}",
            "application/pdf" if kind == "pdf" else "text/html")
