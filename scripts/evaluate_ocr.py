"""Step 20: character and word error rates of PDF extraction against the source .txt files.

Text is compared after collapsing all whitespace (line wrapping is not an error).
Comparison is case- and punctuation-sensitive and order-sensitive. Rates are
micro-averaged: total edit distance divided by total reference length.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ingestion.ocr_engine import OCRError, find_tesseract  # noqa: E402
from src.ingestion.pdf_loader import PDFError  # noqa: E402
from src.ingestion.text_extractor import IngestionConfig, extract_document  # noqa: E402

CATEGORIES = ("digital", "multipage", "varied_layout", "scanned")
COUNTS = ("char_edits", "ref_chars", "word_edits", "ref_words")


def edit_distance(reference: Sequence, hypothesis: Sequence) -> int:
    """Levenshtein distance (substitutions, insertions and deletions cost 1)."""
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, 1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ref_item != hyp_item)))
        previous = current
    return previous[-1]


def page_counts(reference: str, hypothesis: str) -> dict[str, int]:
    ref_words, hyp_words = reference.split(), hypothesis.split()
    ref, hyp = " ".join(ref_words), " ".join(hyp_words)
    return {"char_edits": edit_distance(ref, hyp), "ref_chars": len(ref),
            "word_edits": edit_distance(ref_words, hyp_words), "ref_words": len(ref_words)}


def summarise(rows: list[dict]) -> dict:
    total = {key: sum(row[key] for row in rows) for key in COUNTS}
    return {"documents": len(rows), **total,
            "cer": total["char_edits"] / total["ref_chars"] if total["ref_chars"] else None,
            "wer": total["word_edits"] / total["ref_words"] if total["ref_words"] else None}


def evaluate(root: Path, config: IngestionConfig) -> dict:
    base = root / "data" / "synthetic_documents"
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    documents: dict[str, dict] = {}
    failures: dict[str, str] = {}
    for name, meta in sorted(manifest.items()):
        try:
            extracted = extract_document(base / "pdfs" / name, config)
            truth = (root / meta["source_txt"]).read_text(encoding="utf-8").split("\f")
            if len(truth) != len(extracted.pages):
                raise ValueError(f"{len(extracted.pages)} PDF pages vs {len(truth)} text pages")
        except (PDFError, OCRError, OSError, ValueError) as error:
            failures[name] = f"{type(error).__name__}: {error}"
            continue
        pages = [page_counts(t, p.text) for t, p in zip(truth, extracted.pages)]
        row = {key: sum(page[key] for page in pages) for key in COUNTS}
        row.update(category=meta["type"], cer=row["char_edits"] / row["ref_chars"],
                   wer=row["word_edits"] / row["ref_words"],
                   page_methods=[p.extraction_method for p in extracted.pages])
        documents[name] = row
    by_category = {c: summarise([r for r in documents.values() if r["category"] == c])
                   for c in CATEGORIES}
    return {
        "settings": {"min_text_chars": config.min_text_chars, "ocr_dpi": config.ocr_dpi,
                     "ocr_language": config.ocr_language, "pymupdf": pymupdf.VersionBind,
                     "tesseract": tesseract_version()},
        "complete": not failures and len(documents) == len(manifest),
        "by_category": by_category, "overall": summarise(list(documents.values())),
        "failures": failures, "documents": documents}


def tesseract_version() -> str | None:
    executable = find_tesseract()
    if executable is None:
        return None
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = executable
    return str(pytesseract.get_tesseract_version())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results" / "metrics" / "ocr_metrics.json")
    parser.add_argument("--samples", nargs="*", default=[],
                        help="document IDs whose page-level JSON is saved to results/samples")
    args = parser.parse_args()
    report = evaluate(args.root, IngestionConfig())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    sample_dir = args.output.parents[1] / "samples"
    for document_id in args.samples:
        sample_dir.mkdir(parents=True, exist_ok=True)
        pdf = args.root / "data" / "synthetic_documents" / "pdfs" / f"{document_id}.pdf"
        (sample_dir / f"{document_id}.json").write_text(
            extract_document(pdf).model_dump_json(indent=2) + "\n",
            encoding="utf-8", newline="\n")
    print(f"{'category':<15}{'docs':>5}{'chars':>8}{'edits':>7}{'CER':>9}"
          f"{'words':>8}{'edits':>7}{'WER':>9}")
    for label, row in [*report["by_category"].items(), ("overall", report["overall"])]:
        if not row["documents"]:
            print(f"{label:<15}{0:>5}  no documents evaluated")
            continue
        print(f"{label:<15}{row['documents']:>5}{row['ref_chars']:>8}{row['char_edits']:>7}"
              f"{row['cer']:>9.3%}{row['ref_words']:>8}{row['word_edits']:>7}{row['wer']:>9.3%}")
    print(f"Saved {args.output}")
    if report["failures"]:
        for name, reason in report["failures"].items():
            print(f"FAILED {name}: {reason}")
        raise SystemExit(f"{len(report['failures'])} document(s) not evaluated")


if __name__ == "__main__":
    main()
