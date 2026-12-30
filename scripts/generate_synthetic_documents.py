"""Steps 15-16: generate synthetic text documents and gold labels (deterministic)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.document_templates import (CaseSpec, Patient, build_document,  # noqa: E402
                                           load_patient, mark_conflicts, seed_of)

TXT_DIR = ROOT / "data" / "synthetic_documents" / "txt"
GOLD_DIR = ROOT / "data" / "evaluation" / "gold_labels"
SCENARIO_CYCLE = ("osa", "osa", "osa", "narcolepsy", "plmd")
OMISSIONS = (("symptom_duration",), ("previous_treatment",), ("epworth_score",),
             ("bmi",), ("active_medications",), ("symptom_duration", "previous_treatment"),
             ("witnessed_apneas",), ("requested_test",), ("prior_sleep_study",),
             ("snoring", "blood_pressure"))
HEDGED = (("symptom_duration",), ("previous_treatment",), ("snoring", "witnessed_apneas"),
          ("epworth_score",), ("suspected_condition", "symptom_duration"))
MULTIPAGE_IDS = {"CA-C002", "CA-C007", "CA-C012", "CA-O003", "CA-O006"}


def scenario_for(patient: Patient) -> str:
    """Scenario is fixed per patient so repeat documents stay consistent."""
    return SCENARIO_CYCLE[seed_of(patient.patient_id, "scenario") % len(SCENARIO_CYCLE)]


def pair_overrides(index: int, patient: Patient, scenario: str) -> tuple[tuple[str, str], ...]:
    """Fixture values that make document B disagree with document A."""
    from src.common.document_templates import TREATMENTS, fixture_facts
    base = {**patient.facts, **fixture_facts(patient.patient_id, scenario)}
    months = int(str(base["symptom_duration"].value).split()[0])
    ess = int(str(base["epworth_score"].value).split("/")[0])
    other_tx = TREATMENTS[(TREATMENTS.index(str(base["previous_treatment"].value)) + 1)
                          % len(TREATMENTS)]
    bmi = float(str(base["bmi"].value).split()[0])
    flipped_snoring = ("no snoring reported" if base["snoring"].value != "no snoring reported"
                       else "loud nightly snoring")
    return (
        (("symptom_duration", f"{months + 18} months"),),
        (("previous_treatment", other_tx),),
        (("epworth_score", f"{ess - 7}/24"),),
        (("snoring", flipped_snoring),),
        (("bmi", f"{bmi + 6.0:.1f} kg/m2"), ("symptom_duration", f"{months + 12} months")),
    )[index]


def build_specs(patients: list[Patient]) -> list[CaseSpec]:
    specs: list[CaseSpec] = []

    def add(document_id: str, category: str, patient: Patient, **kwargs) -> None:
        kwargs.setdefault("variant", len(specs))
        specs.append(CaseSpec(document_id, category, patient, scenario_for(patient),
                              multipage=document_id in MULTIPAGE_IDS, **kwargs))

    n = len(patients)
    for i in range(20):
        repeat = i >= n  # a repeated patient gets a different note type, same facts
        add(f"CA-C{i + 1:03d}", "complete", patients[i % n],
            **({"title": "Sleep Clinic Intake Summary"} if repeat else {}))
    for i, omitted in enumerate(OMISSIONS):
        add(f"CA-O{i + 1:03d}", "omitted", patients[(i + 3) % n], omitted=omitted)
    for i, hedged in enumerate(HEDGED):
        add(f"CA-A{i + 1:03d}", "ambiguous", patients[(i + 13) % n], hedged=hedged)
    for i in range(5):
        patient = patients[(i * 3 + 1) % n]
        pair = f"CA-P{i + 1:03d}"
        add(f"{pair}A", "inconsistent", patient, pair_id=pair, variant=0)
        add(f"{pair}B", "inconsistent", patient, pair_id=pair, variant=1,
            title="Sleep Clinic Intake Summary",
            overrides=pair_overrides(i, patient, scenario_for(patient)))
    return specs


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthea-dir", type=Path, default=ROOT / "data" / "raw" / "synthea")
    args = parser.parse_args()
    files = sorted(args.synthea_dir.glob("*.json"))
    if not files:
        raise SystemExit(f"No FHIR bundles found in {args.synthea_dir}")
    loaded = [p for p in map(load_patient, files) if p is not None]
    # "Complete" documents need every record field, so require all of them.
    patients = [p for p in loaded if {"active_conditions", "active_medications", "bmi",
                                      "blood_pressure", "recent_procedure"} <= p.facts.keys()]
    if len(patients) < 15:
        raise SystemExit(f"Only {len(patients)} eligible patients; need at least 15")

    specs = build_specs(patients)
    built = {s.document_id: build_document(s) for s in specs}
    pair_dir = GOLD_DIR / "pairs"
    for directory, pattern in ((TXT_DIR, "CA-*.txt"), (GOLD_DIR, "CA-*.json"),
                               (pair_dir, "CA-*.json")):
        directory.mkdir(parents=True, exist_ok=True)
        for old in directory.glob(pattern):
            old.unlink()
    for i in range(1, 6):
        pair = f"CA-P{i:03d}"
        first, second = built[f"{pair}A"][1], built[f"{pair}B"][1]
        names = mark_conflicts(first, second)
        if not names:
            raise RuntimeError(f"{pair}: no conflict was produced")
        write_json(pair_dir / f"{pair}.json", {
            "pair_id": pair, "document_ids": [first.document_id, second.document_id],
            "patient_id": first.patient_id,
            "conflicts": [{"field_name": n, "competing_values":
                           [c.model_dump() for c in first.fields[n].competing_values]}
                          for n in names]})
    for document_id, (text, record) in built.items():
        (TXT_DIR / f"{document_id}.txt").write_text(text, encoding="utf-8", newline="\n")
        write_json(GOLD_DIR / f"{document_id}.json", record.model_dump())
    print(f"Bundles: {len(files)}; living adults seen in 2026: {len(loaded)}; "
          f"with all record fields: {len(patients)}")
    print(f"Wrote {len(built)} text files, {len(built)} gold labels, 5 pair labels")


if __name__ == "__main__":
    main()
