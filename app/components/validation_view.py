"""Missing fields, cross-document comparison and policy documentation findings."""
from __future__ import annotations

from typing import Any

import streamlit as st

from app.components import api_client as api


def render(document_id: str, extraction: dict[str, Any]) -> None:
    others = [d for d in api.get("/documents")["documents"] if d["document_id"] != document_id]
    names = {d["document_id"]: f"{d['file_name']} ({d['document_id']})" for d in others}
    chosen = st.multiselect(
        "Compare with (leave empty to group by extracted patient ID)", list(names),
        format_func=names.get,
        key=f"compare-{document_id}")
    if st.button("Run validation", type="primary"):
        try:
            api.post(f"/documents/{document_id}/validate",
                     json={"compare_with": chosen or None})
        except api.APIError as error:
            st.error(str(error))

    st.subheader("Missing, uncertain or conflicting in this document")
    issues = extraction["missing_fields"]["findings"]
    if issues:
        st.dataframe([{"Field": i["field_name"].replace("_", " "), "Status": i["status"],
                       "Meaning": i["message"]} for i in issues],
                     hide_index=True, width="stretch")
    else:
        st.write("None of the 20 template fields was reported.")

    results = api.get(f"/documents/{document_id}/results")
    if not results["validated"]:
        st.info("Run validation to compare documents and check policy documentation.")
        return
    if results["stale"]:
        st.warning("A newer extraction exists. These results are out of date; validate again.")
    for warning in results["warnings"]:
        st.warning(warning)

    st.subheader("Differences between documents")
    consistency = results["consistency"]
    scanned = [d["file_name"] for d in api.get("/documents")["documents"]
               if "tesseract_ocr" in d["extraction_methods"] and consistency
               and d["document_id"] in consistency["document_ids"]]
    if scanned:
        st.warning(f"Text read by OCR: {', '.join(scanned)}. A difference may be a reading "
                   "error; check the original.")
    if consistency is None:
        st.write("Not assessed: no other document was compared.")
    elif not consistency["conflicts"]:
        st.write("No differing values among the extracted fields.")
    else:
        for conflict in consistency["conflicts"]:
            with st.expander(conflict["field_name"].replace("_", " "), expanded=True):
                observations = conflict["observations"]
                for column, o in zip(st.columns(len(observations)), observations):
                    with column:
                        e = o["evidence"]
                        st.text(api.show_value(o["value"]))
                        st.caption(f"{e['source_document_id']}, page {e['page_number']}, "
                                   f"encounter {o['encounter_date'] or 'not stated'}")
                        api.quote_block(e["quote"])
    if consistency and consistency["not_in_all_documents"]:
        st.caption("Found in some documents but not all (not a conflict): "
                   + ", ".join(consistency["not_in_all_documents"]).replace("_", " "))

    st.subheader("Policy documentation findings")
    review = results["policy_review"]
    st.caption(review["notice"])
    for f in review["findings"]:
        status = f["documentation_status"].replace("_", " ")
        with st.expander(f"{f['requirement_id']}: {status}"):
            st.write(f["description"])
            st.caption(f"Applicability: {f['applicability'].replace('_', ' ')}. Mapping "
                       f"{f['verification_status'].replace('_', ' ')}.")
            for note in f["notes"]:
                st.write(note)
            st.markdown(f"**Policy wording, page {f['cited_passage']['page']}**")
            api.quote_block(f["policy_quote"])
            st.markdown("**Full cited passage**")
            api.quote_block(f["cited_passage"]["text"])
            for item in f["clinical_evidence"]:
                st.markdown(f"**Document: {item['field_name'].replace('_', ' ')}** "
                            f"({item['status']})")
                for e in item["evidence"]:
                    api.quote_block(f"p.{e['page_number']}: {e['quote']}")
