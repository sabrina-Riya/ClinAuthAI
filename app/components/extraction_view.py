"""All extracted fields with their status."""
from __future__ import annotations

from typing import Any

import streamlit as st

from app.components import api_client as api

STATUS = {"explicit": "Stated", "missing": "Missing", "uncertain": "Uncertain",
          "conflicting": "Conflicting"}


def render(extraction: dict[str, Any]) -> None:
    result = extraction["result"]
    st.caption(f"Extractor {result['extractor']}, record {extraction['record_id']}, "
               f"processed {extraction['created_at']}")
    for warning in result["warnings"]:
        st.warning(warning)
    checks = {c["field_name"] for c in extraction["verification"]["checks"]
              if c["outcome"] != "verified"}
    rows = []
    for name, field in result["information"].items():
        value = field["value"]
        if field["competing_values"]:
            value = " | ".join(api.show_value(c["value"]) for c in field["competing_values"])
        rows.append({"Field": name.replace("_", " "), "Status": STATUS[field["status"]],
                     "Value": api.show_value(value), "Page": str(field["page_number"] or ""),
                     "Quote check": "Failed" if name in checks else ""})
    st.dataframe(rows, hide_index=True, width="stretch", height=740)
    st.caption("Missing means this extractor did not find the field. It does not mean the "
               "event or finding did not occur.")
