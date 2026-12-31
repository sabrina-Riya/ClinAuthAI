"""Steps 25-26: score Method A, B and C against gold labels on ingested PDFs.

A field instance is "present" when gold in_document_status is not "missing".
  TP: present and the predicted value matches.
  FP: a value was predicted but gold is missing or the value differs.
  FN: gold is present but no value or a different value was predicted.
exact_match: value and in-document status both match, over all field instances.
document_exact_match: all 20 fields of a document are exact.
missing_field_accuracy: gold-missing instances predicted missing.
evidence_support_rate: predicted values whose quote is on the cited page AND contains them.
Values compare after whitespace and case folding; lists ignore order.

Gold labels and documents come from the same templates that the rules were written
for, so these scores are not evidence of performance on unseen documents.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common.document_templates import FIELD_ORDER, GoldRecord  # noqa: E402
from src.consistency.conflict_resolver import build_review_queue  # noqa: E402
from src.consistency.consistency_checker import check_consistency  # noqa: E402
from src.extraction.base_extractor import BaseExtractor, collapse  # noqa: E402
from src.extraction.extraction_pipeline import (NOTICE, load_clinical_document,  # noqa: E402
                                                run_pipeline)
from src.extraction.llm_adapter import MockLLMAdapter, adapter_from_env  # noqa: E402
from src.extraction.llm_extractor import LLMExtractor  # noqa: E402
from src.extraction.nlp_extractor import NLPExtractor  # noqa: E402
from src.extraction.regex_extractor import RegexExtractor  # noqa: E402

COUNTS = ("tp", "fp", "fn", "n", "exact", "gold_missing", "missing_ok", "values", "supported")
SAMPLES = ("CA-C002", "CA-O001", "CA-A001")


def normal(value: str | list[str] | None) -> object:
    if value is None:
        return None
    if isinstance(value, list):
        return sorted(collapse(v).casefold() for v in value)
    return collapse(value).casefold()


def score(field, gold, unverified: bool) -> dict[str, int]:
    predicted, truth = normal(field.value), normal(gold.value)
    present = gold.in_document_status != "missing"
    has_value = field.status != "missing"
    match = present and predicted == truth
    return {"tp": int(match), "fp": int(has_value and not match),
            "fn": int(present and not match), "n": 1,
            "exact": int(predicted == truth and field.status == gold.in_document_status),
            "gold_missing": int(not present), "missing_ok": int(not present and not has_value),
            "values": int(has_value), "supported": int(has_value and not unverified)}


def add(total: dict[str, int], row: dict[str, int]) -> None:
    for key in COUNTS:
        total[key] = total.get(key, 0) + row[key]


def rates(c: dict[str, int]) -> dict:
    ratio = lambda a, b: round(a / b, 4) if b else None
    return {"precision": ratio(c["tp"], c["tp"] + c["fp"]),
            "recall": ratio(c["tp"], c["tp"] + c["fn"]),
            "f1": ratio(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"]),
            "exact_match": ratio(c["exact"], c["n"]),
            "missing_field_accuracy": ratio(c["missing_ok"], c["gold_missing"]),
            "evidence_support_rate": ratio(c["supported"], c["values"]), "counts": dict(c)}


def evaluate_method(extractor: BaseExtractor, documents: dict, gold: dict,
                    manifest: dict) -> tuple[dict, dict]:
    total: dict[str, int] = {}
    by_field: dict[str, dict] = {}
    by_type: dict[str, dict] = {}
    errors, outputs, exact_documents = [], {}, 0
    for document_id, document in documents.items():
        output = run_pipeline(document, extractor)
        outputs[document_id] = output
        unverified = set(output.verification.unverified_fields)
        kind = manifest[f"{document_id}.pdf"]["type"]
        all_exact = True
        for name in FIELD_ORDER:
            field = getattr(output.result.information, name)
            truth = gold[document_id].fields[name]
            row = score(field, truth, name in unverified)
            add(total, row)
            add(by_field.setdefault(name, {}), row)
            add(by_type.setdefault(kind, {}), row)
            if not row["exact"]:
                all_exact = False
                errors.append({"document_id": document_id, "field": name,
                               "gold": [truth.value, truth.in_document_status],
                               "predicted": [field.value, field.status]})
        exact_documents += all_exact
    report = {"extractor": extractor.name, **rates(total),
              "document_exact_match": round(exact_documents / len(documents), 4),
              "by_field": {k: rates(v) for k, v in by_field.items()},
              "by_document_type": {k: rates(v) for k, v in sorted(by_type.items())},
              "errors": errors}
    return report, outputs


def evaluate_pairs(root: Path, outputs: dict) -> tuple[dict, dict]:
    """Do the detected cross-document conflicts match the gold pair labels?"""
    tp = fp = fn = 0
    reviews = {}
    for path in sorted((root / "data" / "evaluation" / "gold_labels" / "pairs").glob("*.json")):
        pair = json.loads(path.read_text(encoding="utf-8"))
        report = check_consistency(pair["pair_id"],
                                   [outputs[d].result for d in pair["document_ids"]])
        found = {c.field_name for c in report.conflicts}
        expected = {c["field_name"] for c in pair["conflicts"]}
        tp, fp, fn = tp + len(found & expected), fp + len(found - expected), fn + len(expected - found)
        reviews[pair["pair_id"]] = {
            "notice": NOTICE, "report": report.model_dump(),
            "review_queue": [i.model_dump() for i in build_review_queue(report)]}
    return {"expected_conflicts": tp + fn, "detected_correct": tp, "false_alarms": fp,
            "missed": fn}, reviews


def write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    base = args.root / "data" / "synthetic_documents"
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    missing_pdfs = [n for n in manifest if not (base / "pdfs" / n).is_file()]
    if missing_pdfs:
        raise SystemExit(f"{len(missing_pdfs)} PDFs absent; run scripts/render_test_pdfs.py")
    gold = {p.stem: GoldRecord.model_validate_json(p.read_text(encoding="utf-8"))
            for p in sorted((args.root / "data" / "evaluation" / "gold_labels").glob("CA-*.json"))}
    documents = {i: load_clinical_document(str(base / "pdfs" / f"{i}.pdf")) for i in gold}
    adapter = adapter_from_env()
    extractors = {"regex": RegexExtractor(), "nlp": NLPExtractor(), "llm": LLMExtractor(adapter)}
    report = {"notice": NOTICE, "documents": len(documents), "definitions": __doc__,
              "llm_is_mock": isinstance(adapter, MockLLMAdapter), "methods": {}}
    results = args.root / "results"
    for label, extractor in extractors.items():
        metrics, outputs = evaluate_method(extractor, documents, gold, manifest)
        metrics["cross_document_conflicts"], reviews = evaluate_pairs(args.root, outputs)
        report["methods"][label] = metrics
        for document_id in SAMPLES:
            write(results / "samples" / "extraction" / f"{document_id}_{label}.json",
                  outputs[document_id].model_dump())
        for pair_id, review in reviews.items():
            write(results / "consistency" / label / f"{pair_id}.json", review)
    write(results / "metrics" / "extraction_metrics.json", report)

    print(f"{'metric':<26}{'regex':>9}{'nlp':>9}{'llm' + ('(mock)' if report['llm_is_mock'] else ''):>11}")
    for key in ("precision", "recall", "f1", "exact_match", "document_exact_match",
                "missing_field_accuracy", "evidence_support_rate"):
        row = [report["methods"][m][key] for m in extractors]
        print(f"{key:<26}" + "".join(f"{'n/a' if v is None else format(v, '.4f'):>9}" for v in row))
    for label in extractors:
        m = report["methods"][label]
        print(label, "conflicts", m["cross_document_conflicts"], "errors", len(m["errors"]))


if __name__ == "__main__":
    main()
