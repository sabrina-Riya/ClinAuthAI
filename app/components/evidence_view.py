"""Field-by-field evidence inspection and the policy passage viewer."""
from __future__ import annotations

from typing import Any

import streamlit as st

from app.components import api_client as api


def render_field(extraction: dict[str, Any]) -> str:
    """Show one field's evidence and return its name so the review applies to it."""
    fields = extraction["result"]["information"]
    name = st.selectbox("Field to inspect", list(fields),
                        format_func=lambda n: f"{n.replace('_', ' ')} ({fields[n]['status']})")
    field = fields[name]
    references = [(c["value"], c["evidence"]["page_number"], c["evidence"]["quote"])
                  for c in field["competing_values"] or []]
    if not references and field["evidence"]:
        references = [(field["value"], field["page_number"], field["evidence"])]
    if not references:
        st.info("No value and no quotation were extracted for this field.")
    outcomes = {(c["page_number"], c["quote"]): c["outcome"]
                for c in extraction["verification"]["checks"] if c["field_name"] == name}
    for value, page, quote in references:
        st.markdown(f"**Page {page}**, quote check: {outcomes.get((page, quote), 'not run')}")
        st.text(f"Extracted value: {api.show_value(value)}")
        api.quote_block(quote)
    return name


def render_policy_search() -> None:
    query = st.text_input("Search the CMS policy", placeholder="documentation requirements")
    method = st.radio("Ranking method", ["hybrid", "bm25", "tfidf", "vector"], horizontal=True)
    if st.button("Search policy"):
        if not query.strip():
            st.warning("Enter a search term.")
            return
        try:
            st.session_state["search"] = api.post(
                "/policies/search", json={"query": query, "method": method, "top_k": 5})
        except api.APIError as error:
            st.error(str(error))
    found = st.session_state.get("search")
    if not found:
        return
    policy = found["policy"]
    st.markdown(f"**{policy['policy_id']} version {policy['version']}**, effective "
                f"{policy['effective_date']}. Jurisdiction: {policy['jurisdiction']}.")
    st.caption(found["notice"])
    if found["fallback_reason"]:
        st.info("No embedding model: vector ranking uses TF-IDF, which is not semantic search.")
    if not found["passages"]:
        st.write("No passage shares a term with that query. Try other wording.")
    for rank, passage in enumerate(found["passages"], 1):
        with st.expander(f"{rank}. Page {passage['page']}: {passage['heading']}",
                         expanded=rank == 1):
            st.caption(passage["chunk_id"])
            api.quote_block(passage["text"])
