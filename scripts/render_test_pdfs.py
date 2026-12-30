"""Step 17: render the synthetic text documents to digital and scanned-style PDFs."""
from __future__ import annotations

import io
import json
import random
import sys
import time
from pathlib import Path
from xml.sax.saxutils import escape

import pymupdf
from PIL import Image, ImageFilter
from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape, letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (BaseDocTemplate, Frame, FrameBreak, PageBreak, PageTemplate, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "synthetic_documents"
TXT_DIR, PDF_DIR = BASE / "txt", BASE / "pdfs"
rl_config.invariant = 1  # reproducible PDF bytes

VARIED = {"CA-C003": "sidebar", "CA-C009": "boxed", "CA-C015": "table",
          "CA-A002": "letter", "CA-P004B": "columns"}
SCANNED = ("CA-C005", "CA-C011", "CA-O002", "CA-A001", "CA-P001B")


def paragraph(text: str, font: str = "Helvetica", size: float = 10) -> Paragraph:
    style = ParagraphStyle("body", fontName=font, fontSize=size, leading=size * 1.35)
    return Paragraph("<br/>".join(escape(line) for line in text.split("\n")), style)


def pages_of(text: str) -> list[list[str]]:
    return [[b for b in page.strip("\n").split("\n\n") if b] for page in text.split("\f")]


def story_for(pages: list[list[str]], layout: str, width: float) -> list:
    story: list = []
    for index, blocks in enumerate(pages):
        if index:
            story.append(PageBreak())
        head, body = blocks[0], blocks[1:]
        if layout == "boxed":
            story.append(paragraph(head, "Helvetica-Bold"))
            for block in body:
                box = Table([[paragraph(block)]], colWidths=[width])
                box.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, colors.black),
                                         ("BACKGROUND", (0, 0), (-1, -1), colors.whitesmoke)]))
                story += [Spacer(1, 6), box]
        elif layout == "table":
            story += [paragraph(head, "Helvetica-Bold"), Spacer(1, 8)]
            rows = [[paragraph(b.split("\n")[0], "Helvetica-Bold", 9),
                     paragraph(b.split("\n", 1)[1], size=9)] for b in body]
            table = Table(rows, colWidths=[width * 0.22, width * 0.78])
            table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                                       ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story.append(table)
        else:
            font = "Times-Roman" if layout == "letter" else "Helvetica"
            size = 11 if layout == "letter" else 10
            for block in blocks:
                story += [paragraph(block, font, size), Spacer(1, 8)]
    return story


def render_digital(text: str, path: Path, layout: str = "plain") -> None:
    pages = pages_of(text)
    if layout in ("sidebar", "columns"):
        render_two_column(pages, path, layout)
        return
    size = letter if layout == "letter" else A4
    margin = 72 if layout == "letter" else 48
    doc = SimpleDocTemplate(str(path), pagesize=size, leftMargin=margin, rightMargin=margin,
                            topMargin=40, bottomMargin=40, title=path.stem)
    doc.build(story_for(pages, layout, doc.width - 12))


def render_two_column(pages: list[list[str]], path: Path, layout: str) -> None:
    """sidebar: narrow left column of record data. columns: two equal landscape columns."""
    size = landscape(A4) if layout == "columns" else A4
    width, height = size
    head, body = pages[0][0], pages[0][1:]
    left_width = (width - 92) * (0.40 if layout == "sidebar" else 0.5)
    frames = [Frame(36, 36, left_width, height - 150, id="left"),
              Frame(56 + left_width, 36, width - 92 - left_width, height - 150, id="right")]

    def decorate(canvas: Canvas, _doc: BaseDocTemplate) -> None:
        if layout == "sidebar":
            canvas.setFillColor(colors.HexColor("#e8eef5"))
            canvas.rect(30, 30, left_width + 12, height - 135, stroke=0, fill=1)
            canvas.setFillColor(colors.black)
        top = paragraph(head, "Helvetica-Bold", 10)
        _, used = top.wrap(width - 72, 90)
        top.drawOn(canvas, 36, height - 30 - used)

    doc = BaseDocTemplate(str(path), pagesize=size, title=path.stem)
    doc.addPageTemplates(PageTemplate(frames=frames, onPage=decorate))
    story: list = []
    for block in body:
        if block.startswith("SLEEP HISTORY"):
            story.append(FrameBreak())
        story += [paragraph(block, size=9), Spacer(1, 7)]
    doc.build(story)


def render_scanned(text: str, path: Path, seed: int) -> None:
    """Rasterise, degrade and re-wrap as an image-only PDF (no text layer)."""
    temp = path.with_suffix(".tmp.pdf")
    try:
        render_digital(text, temp)
        rng = random.Random(seed)
        images = []
        with pymupdf.open(temp) as source:
            for page in source:
                pix = page.get_pixmap(dpi=200, colorspace=pymupdf.csGRAY)
                image = Image.frombytes("L", (pix.width, pix.height), pix.samples)
                angle = rng.choice((-1, 1)) * rng.uniform(0.6, 1.8)
                image = image.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=245)
                noise = Image.frombytes("L", image.size,
                                        rng.randbytes(image.width * image.height))
                images.append(Image.blend(image, noise, 0.10).filter(ImageFilter.GaussianBlur(0.6)))
        fixed = time.gmtime(0)  # fixed dates keep the output reproducible
        images[0].save(path, "PDF", resolution=200, quality=70, save_all=True,
                       append_images=images[1:], title=path.stem,
                       creationDate=fixed, modDate=fixed)
    finally:
        temp.unlink(missing_ok=True)


def main() -> None:
    texts = sorted(TXT_DIR.glob("CA-*.txt"))
    if not texts:
        raise SystemExit("No text documents. Run generate_synthetic_documents.py first.")
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    for old in PDF_DIR.glob("CA-*.pdf"):
        old.unlink()
    manifest = {}
    for index, source in enumerate(texts):
        doc_id = source.stem
        text = source.read_text(encoding="utf-8")
        target = PDF_DIR / f"{doc_id}.pdf"
        if doc_id in SCANNED:
            kind, layout = "scanned", "plain"
            render_scanned(text, target, seed=1000 + index)
        else:
            layout = VARIED.get(doc_id, "plain")
            kind = ("varied_layout" if doc_id in VARIED
                    else "multipage" if "\f" in text else "digital")
            render_digital(text, target, layout)
        with pymupdf.open(target) as pdf:
            page_count = pdf.page_count
        expected = text.count("\f") + 1
        if page_count != expected:
            raise RuntimeError(f"{target.name}: {page_count} pages, expected {expected}")
        manifest[target.name] = {
            "source_txt": f"data/synthetic_documents/txt/{source.name}",
            "type": kind, "layout": layout, "pages": page_count,
            "gold_label": f"data/evaluation/gold_labels/{doc_id}.json"}
    (BASE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                        encoding="utf-8", newline="\n")
    print(f"Wrote {len(manifest)} PDFs and manifest.json")


if __name__ == "__main__":
    main()
