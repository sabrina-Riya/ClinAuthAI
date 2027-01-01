"""Render report data as self-contained HTML or PDF.

Both formats are drawn from one list of blocks, so their content cannot drift apart.
All document and policy text is escaped: it is data, never markup.
"""
from __future__ import annotations

import html
import io
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

Block = tuple[str, str]  # (kind, text); kinds: h1 notice h2 h3 p quote
FONT_FILES = ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "C:/Windows/Fonts/arial.ttf")


def _value(value: Any) -> str:
    if value is None:
        return "null (not extracted)"
    return "; ".join(value) if isinstance(value, list) else str(value)


def _label(name: str) -> str:
    return name.replace("_", " ")


def _field_blocks(data: dict[str, Any]) -> list[Block]:
    blocks: list[Block] = [("h2", "Extracted fields")]
    if not data["fields"]:
        return [*blocks, ("p", "No extraction has been run.")]
    for f in data["fields"]:
        competing = " (competing value)" if f["status"] == "conflicting" else ""
        blocks.append(("h3", f"{_label(f['field_name'])} [{f['status']}]{competing}"))
        blocks.append(("p", f"Value: {_value(f['value'])}"))
        if f["quote"] is None:
            blocks.append(("p", "No source quotation."))
            continue
        blocks.append(("p", f"Source {f['source_document_id']}, page {f['page_number']}, "
                            f"method {f['extraction_method']}, quote check: "
                            f"{f['verification'] or 'not run'}"))
        blocks.append(("quote", f["quote"]))
    return blocks


def _issue_blocks(data: dict[str, Any]) -> list[Block]:
    blocks: list[Block] = [("h2", "Missing, uncertain and conflicting fields")]
    if data["extraction"] is None:
        return [*blocks, ("p", "Not assessed: no extraction has been run.")]
    if not data["issues"]:
        blocks.append(("p", "None reported for the 20 template fields. This is not a "
                            "statement that the record is clinically complete."))
    blocks += [("p", f"{_label(i['field_name'])} [{i['status']}]: {i['message']}")
               for i in data["issues"]]
    return blocks


def _consistency_blocks(data: dict[str, Any]) -> list[Block]:
    blocks: list[Block] = [("h2", "Cross-document inconsistencies")]
    validation = data["validation"]
    if validation is None:
        return [*blocks, ("p", "Not assessed: validation has not been run.")]
    if not validation["applies_to_current_extraction"]:
        blocks.append(("notice", "These comparisons used an earlier extraction. Validate again."))
    elif validation["stale"]:
        blocks.append(("notice", "A compared document was re-extracted since. Validate again."))
    consistency = validation["consistency"]
    if consistency is None:
        return [*blocks, ("p", "Not assessed: no other document was compared.")]
    blocks.append(("p", f"Compared documents: {', '.join(consistency['document_ids'])}"))
    if not consistency["conflicts"]:
        blocks.append(("p", "No differing values among the fields that were extracted."))
    if validation["ocr_documents"]:
        blocks.append(("notice", "Text read by OCR: " + ", ".join(validation["ocr_documents"])
                       + ". A difference may be a reading error; check the original."))
    for conflict in consistency["conflicts"]:
        blocks.append(("h3", _label(conflict["field_name"])))
        for o in conflict["observations"]:
            e = o["evidence"]
            blocks.append(("p", f"{_value(o['value'])} ({e['source_document_id']}, page "
                                f"{e['page_number']}, encounter "
                                f"{o['encounter_date'] or 'not stated'})"))
            blocks.append(("quote", e["quote"]))
    return blocks


def _policy_blocks(data: dict[str, Any]) -> list[Block]:
    blocks: list[Block] = [("h2", "Cited policy passages")]
    validation, policy = data["validation"], data["policy"]
    review = validation and validation["policy_review"]
    if not review:
        return [*blocks, ("p", "Not assessed for the current extraction.")]
    blocks += [("p", f"{policy['policy_id']} version {policy['version']}: {policy['title']}. "
                     f"Effective {policy['effective_date']}; retrieved "
                     f"{policy['retrieval_date']}. Jurisdiction: {policy['jurisdiction']}."),
               ("p", f"Source: {policy['source_url']}"), ("notice", review["notice"])]
    passages: dict[str, dict[str, Any]] = {}
    for f in review["findings"]:
        chunk = f["cited_passage"]
        passages[chunk["chunk_id"]] = chunk
        blocks.append(("h3", f"{f['requirement_id']}: {f['description']}"))
        blocks.append(("p", f"Documentation status: {_label(f['documentation_status'])}. "
                            f"Applicability: {_label(f['applicability'])}. Requirement mapping: "
                            f"{_label(f['verification_status'])}."))
        blocks += [("p", note) for note in f["notes"]]
        blocks.append(("p", f"Policy wording, page {chunk['page']} ({chunk['chunk_id']}):"))
        blocks.append(("quote", f["policy_quote"]))
    if review["not_indicated"]:
        blocks.append(("p", "Trigger wording absent, not listed: "
                            + ", ".join(review["not_indicated"])))
    blocks.append(("h2", "Full cited passages (verbatim)"))
    for chunk_id, chunk in passages.items():
        blocks.append(("h3", f"{chunk_id}, page {chunk['page']}: {chunk['heading']}"))
        blocks.append(("quote", chunk["text"]))
    return blocks


def _review_blocks(data: dict[str, Any]) -> list[Block]:
    blocks: list[Block] = [("h2", "Human review actions")]
    if not data["reviews"]:
        return [*blocks, ("p", "No reviewer actions recorded.")]
    current = data["extraction"] and data["extraction"]["record_id"]
    for r in data["reviews"]:
        old = "" if r["record_id"] == current else " (made on an earlier extraction)"
        blocks.append(("h3", f"{_label(r['field_name'])}: {_label(r['decision'])}{old}"))
        blocks.append(("p", f"By {r['reviewer']} at {r['created_at']}, extraction record "
                            f"{r['record_id']}. Extracted: {_value(r['original_value'])} "
                            f"[{r['original_status']}]"))
        if r["corrected_value"] is not None:
            blocks.append(("p", "Reviewer-entered correction (no source quotation): "
                                + _value(r["corrected_value"])))
        if r["comment"]:
            blocks.append(("p", f"Comment: {r['comment']}"))
    return blocks


def report_blocks(data: dict[str, Any]) -> list[Block]:
    doc, extraction = data["document"], data["extraction"]
    blocks: list[Block] = [
        ("h1", "ClinAuth AI documentation validation report"),
        ("notice", data["disclaimer"]),
        ("p", f"Document ID: {doc['document_id']}"),
        ("p", f"File: {doc['file_name']} ({doc['page_count']} pages)"),
        ("p", f"SHA-256: {doc['sha256']}"),
        ("p", f"Uploaded: {doc['uploaded_at']}"),
        ("p", "Processing date: "
              + (extraction["processed_at"] if extraction else "not processed")),
        ("p", "Report generated: " + data["generated_at"]),
        ("p", "Extraction method: " + (
            f"{extraction['method']} ({extraction['extractor']})" if extraction else "none")),
        ("p", "Page text method: " + "; ".join(doc["text_methods"])),
    ]
    if extraction:
        blocks += [("p", f"Warning: {w}") for w in extraction["warnings"]]
    if data["validation"]:
        blocks.append(("p", f"Validated: {data['validation']['validated_at']}"))
        blocks += [("p", f"Warning: {w}") for w in data["validation"]["warnings"]]
    return [*blocks, *_field_blocks(data), *_issue_blocks(data), *_consistency_blocks(data),
            *_policy_blocks(data), *_review_blocks(data), ("notice", data["disclaimer"])]


CSS = """
body{font:15px/1.55 Georgia,serif;color:#17222b;background:#fff;max-width:48rem;margin:2rem auto;
padding:0 1rem}
h1,h2,h3,.notice{font-family:"Segoe UI",Arial,sans-serif}
h2{border-top:2px solid #17222b;padding-top:.6rem;margin-top:2rem}
h3{font-size:1rem;margin:1.2rem 0 .2rem}
p{margin:.25rem 0;overflow-wrap:anywhere}
blockquote{margin:.4rem 0 .8rem;padding:.5rem .8rem;background:#f1f4f5;border-left:4px solid #56707f;
white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.45 Consolas,monospace}
.notice{border:3px solid #17222b;background:#ffd23f;color:#111;padding:.6rem .8rem;font-weight:700}
@media print{h3{break-after:avoid}.notice{print-color-adjust:exact;-webkit-print-color-adjust:exact}}
"""


def render_html(data: dict[str, Any]) -> str:
    tags = {"h1": "<h1>{}</h1>", "h2": "<h2>{}</h2>", "h3": "<h3>{}</h3>", "p": "<p>{}</p>",
            "quote": "<blockquote>{}</blockquote>", "notice": '<p class="notice">{}</p>'}
    body = "\n".join(tags[kind].format(html.escape(text)) for kind, text in report_blocks(data))
    return ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>ClinAuth AI report {html.escape(data['document']['document_id'])}</title>"
            f"<style>{CSS}</style></head><body>\n{body}\n</body></html>\n")


def _pdf_font() -> str:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    for path in FONT_FILES:
        if Path(path).is_file():
            pdfmetrics.registerFont(TTFont("ReportUnicode", path))
            return "ReportUnicode"
    return "Helvetica"


def _printable(text: str, font: str) -> str:
    """Make characters the built-in font lacks visible instead of silently dropping them."""
    if font != "Helvetica":
        return text
    return "".join(c if c == "\n" or c.encode("cp1252", "ignore") else f"[U+{ord(c):04X}]"
                   for c in text)


def render_pdf(data: dict[str, Any]) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph, SimpleDocTemplate

    font = _pdf_font()
    base = ParagraphStyle("p", fontName=font, fontSize=9.5, leading=13, spaceAfter=3,
                          wordWrap="LTR", splitLongWords=1)
    styles = {
        "p": base,
        "h1": ParagraphStyle("h1", parent=base, fontSize=16, leading=20, spaceAfter=8),
        "h2": ParagraphStyle("h2", parent=base, fontSize=13, leading=17, spaceBefore=12,
                             keepWithNext=1),
        "h3": ParagraphStyle("h3", parent=base, fontSize=10.5, leading=14, spaceBefore=7,
                             keepWithNext=1, textColor=colors.HexColor("#1d4e66")),
        "quote": ParagraphStyle("q", parent=base, leftIndent=12, fontSize=8.5, leading=11.5,
                                backColor=colors.HexColor("#f1f4f5"), borderPadding=4,
                                spaceBefore=4, spaceAfter=8),
        "notice": ParagraphStyle("n", parent=base, backColor=colors.HexColor("#ffd23f"),
                                 borderPadding=6, spaceBefore=8, spaceAfter=10),
    }
    story = [Paragraph("<br/>".join(xml_escape(line) for line in
                                    _printable(text, font).split("\n")), styles[kind])
             for kind, text in report_blocks(data)]

    def stamp(canvas, document) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica-Bold", 8)
        for y in (A4[1] - 24, 22):
            canvas.drawCentredString(
                A4[0] / 2, y, "PROTOTYPE - SYNTHETIC DATA ONLY - NOT FOR CLINICAL USE")
        canvas.setFont("Helvetica", 8)
        canvas.drawRightString(A4[0] - 40, 34, f"Page {document.page}")
        canvas.restoreState()

    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, leftMargin=44, rightMargin=44, topMargin=44,
                      bottomMargin=50, title="ClinAuth AI validation report").build(
        story, onFirstPage=stamp, onLaterPages=stamp)
    return buffer.getvalue()
