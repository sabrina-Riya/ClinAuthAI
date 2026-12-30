"""Deterministic templates and gold-label schema for ClinAuth AI synthetic test documents.

Prototype only - not for clinical use.

Record history (demographics, encounter, conditions, medications, procedure, vitals)
is read from Synthea FHIR R4 bundles (provenance "synthea"). The supplied bundles
contain no sleep-disorder content, so every sleep-related statement is generated
here and labelled provenance "test_fixture". Gold labels are built from the same
case specification as the text; they are never produced by parsing the text.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator

Status = Literal["explicit", "missing", "uncertain", "conflicting"]
Provenance = Literal["synthea", "test_fixture"]
Value = str | list[str] | None

NOTICE = "SYNTHETIC TEST DOCUMENT - NOT FOR CLINICAL USE"
ORIGIN_LINE = "Record history: Synthea synthetic data. Sleep-related statements: test fixtures."


class CompetingValue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: str
    evidence: str
    source_document_id: str
    page: int
    provenance: Provenance


class GoldField(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field_name: str
    value: Value
    status: Status
    evidence: str | None
    provenance: Provenance
    source_document_id: str
    page: int | None
    extraction_method: Literal["gold_by_construction"] = "gold_by_construction"
    source_resources: list[str] = []
    in_document_status: Literal["explicit", "missing", "uncertain"]
    competing_values: list[CompetingValue] | None = None

    @model_validator(mode="after")
    def check_consistency(self) -> "GoldField":
        if self.status == "missing":
            if self.value is not None or self.evidence is not None or self.page is not None:
                raise ValueError(f"{self.field_name}: missing fields must be null")
        elif self.value is None or not self.evidence or self.page is None:
            raise ValueError(f"{self.field_name}: {self.status} needs value, evidence and page")
        if (self.status == "conflicting") != (self.competing_values is not None):
            raise ValueError(f"{self.field_name}: competing_values only for conflicting")
        if self.competing_values is not None and len(self.competing_values) != 2:
            raise ValueError(f"{self.field_name}: exactly two competing values required")
        return self


class GoldRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_id: str
    pair_id: str | None
    category: Literal["complete", "omitted", "ambiguous", "inconsistent"]
    source_txt: str
    synthetic_document: Literal[True] = True
    patient_id: str
    synthea_source_file: str
    scenario: str
    fields: dict[str, GoldField]


@dataclass(frozen=True)
class Fact:
    value: Value
    provenance: Provenance
    resources: tuple[str, ...] = ()


@dataclass(frozen=True)
class Patient:
    patient_id: str
    source_file: str
    facts: dict[str, Fact]


SYNTHEA_FIELDS = ("patient_name", "patient_id", "date_of_birth", "sex", "encounter_date",
                  "encounter_type", "active_conditions", "active_medications",
                  "recent_procedure", "bmi", "blood_pressure")
FIXTURE_FIELDS = ("chief_complaint", "symptom_duration", "snoring", "witnessed_apneas",
                  "epworth_score", "previous_treatment", "prior_sleep_study",
                  "suspected_condition", "requested_test")
FIELD_ORDER = SYNTHEA_FIELDS + FIXTURE_FIELDS
# Conditions tagged "(finding)" that are clinical rather than social history.
CLINICAL_FINDINGS = ("Body mass index", "Prediabetes", "Chronic pain", "Chronic low back pain",
                     "Chronic neck pain")


def load_patient(path: Path) -> Patient | None:
    """Return a Patient for a living adult seen in 2026, otherwise None."""
    bundle = json.loads(path.read_text(encoding="utf-8"))
    if bundle.get("resourceType") != "Bundle":
        raise ValueError(f"{path.name}: not a FHIR Bundle")
    res = [e["resource"] for e in bundle["entry"]]
    of = lambda kind: [r for r in res if r["resourceType"] == kind]
    ref = lambda r: f"{r['resourceType']}/{r['id']}"
    patient = of("Patient")[0]
    encounters = of("Encounter")
    if patient.get("deceasedDateTime") or patient["birthDate"] > "2007-12-31" or not encounters:
        return None
    encounter = max(encounters, key=lambda r: (r["period"]["start"], r["id"]))
    if encounter["period"]["start"] < "2026":
        return None

    name = next((n for n in patient["name"] if n.get("use") == "official"), patient["name"][0])
    conditions: dict[str, str] = {}
    for c in of("Condition"):
        text = c["code"]["text"]
        clinical = "(disorder)" in text or text.startswith(CLINICAL_FINDINGS)
        if clinical and c["clinicalStatus"]["coding"][0]["code"] == "active":
            conditions.setdefault(text, ref(c))
    meds: dict[str, str] = {}
    for m in of("MedicationRequest"):
        if m["status"] == "active" and "medicationCodeableConcept" in m:
            meds.setdefault(m["medicationCodeableConcept"]["text"], ref(m))

    def latest(code: str) -> dict[str, Any] | None:
        hits = [o for o in of("Observation") if o["code"]["coding"][0]["code"] == code]
        return max(hits, key=lambda o: (o["effectiveDateTime"], o["id"])) if hits else None

    facts: dict[str, Fact] = {}

    def put(key: str, value: Value, resource: dict[str, Any]) -> None:
        facts[key] = Fact(value, "synthea", (ref(resource),))

    put("patient_name", " ".join([*name["given"], name["family"]]), patient)
    put("patient_id", patient["id"], patient)
    put("date_of_birth", patient["birthDate"], patient)
    put("sex", patient["gender"], patient)
    put("encounter_date", encounter["period"]["start"][:10], encounter)
    put("encounter_type", encounter["type"][0]["text"], encounter)
    if conditions:
        facts["active_conditions"] = Fact(sorted(conditions), "synthea",
                                          tuple(conditions[k] for k in sorted(conditions)))
    if meds:
        facts["active_medications"] = Fact(sorted(meds), "synthea",
                                           tuple(meds[k] for k in sorted(meds)))
    procedures = of("Procedure")
    if procedures:
        start = lambda p: p.get("performedPeriod", {}).get("start") or p.get("performedDateTime", "")
        proc = max(procedures, key=lambda p: (start(p), p["id"]))
        put("recent_procedure", f"{proc['code']['text']} on {start(proc)[:10]}", proc)
    bmi = latest("39156-5")
    if bmi:
        put("bmi", f"{bmi['valueQuantity']['value']:.1f} kg/m2", bmi)
    bp = latest("85354-9")
    if bp:
        parts = {c["code"]["coding"][0]["code"]: c["valueQuantity"]["value"] for c in bp["component"]}
        put("blood_pressure", f"{parts['8480-6']:.0f}/{parts['8462-4']:.0f} mmHg", bp)
    return Patient(patient["id"], path.name, facts)


SCENARIOS: dict[str, dict[str, str]] = {
    "osa": {"chief_complaint": "excessive daytime sleepiness and unrefreshing sleep",
            "suspected_condition": "obstructive sleep apnea",
            "requested_test": "attended in-laboratory polysomnography"},
    "narcolepsy": {"chief_complaint": "sudden daytime sleep episodes",
                   "suspected_condition": "narcolepsy",
                   "requested_test": "polysomnography followed by multiple sleep latency test"},
    "plmd": {"chief_complaint": "repetitive limb movements during sleep with frequent awakenings",
             "suspected_condition": "periodic limb movement disorder",
             "requested_test": "attended in-laboratory polysomnography"},
}
TREATMENTS = ("sleep hygiene counselling", "positional therapy", "an over-the-counter nasal strip",
              "a weight management program", "a fixed sleep schedule")


def seed_of(patient_id: str, salt: str = "") -> int:
    return int(hashlib.sha256(f"{patient_id}{salt}".encode()).hexdigest()[:8], 16)


def fixture_facts(patient_id: str, scenario: str) -> dict[str, Fact]:
    """Same patient always gets the same fixtures, so only deliberate conflicts differ."""
    s = seed_of(patient_id)
    values = dict(SCENARIOS[scenario])
    values.update({
        "symptom_duration": f"{3 + s % 16} months",
        "snoring": "loud nightly snoring" if scenario == "osa" else "no snoring reported",
        "witnessed_apneas": ("breathing pauses observed by a bed partner" if scenario == "osa"
                             else "no breathing pauses observed by a bed partner"),
        "epworth_score": f"{11 + seed_of(patient_id, 'ess') % 9}/24",
        "previous_treatment": TREATMENTS[seed_of(patient_id, "tx") % len(TREATMENTS)],
        "prior_sleep_study": "none reported by the patient",
    })
    return {k: Fact(v, "test_fixture") for k, v in values.items()}


PHRASES: dict[str, tuple[str, str]] = {
    "chief_complaint": ("Chief complaint: {v}.", "Reason for visit: {v}."),
    "symptom_duration": ("Symptom duration: {v}.", "Symptoms have been present for {v}."),
    "snoring": ("Snoring history: {v}.", "On snoring, the history is: {v}."),
    "witnessed_apneas": ("Observed breathing: {v}.", "Bed partner report: {v}."),
    "epworth_score": ("Epworth Sleepiness Scale score: {v}.", "ESS total today was {v}."),
    "previous_treatment": ("Previous treatment: {v}.", "The patient previously tried {v}."),
    "prior_sleep_study": ("Prior sleep study: {v}.", "Earlier sleep testing: {v}."),
    "suspected_condition": ("Suspected condition: {v}.", "Evaluation is for suspected {v}."),
    "requested_test": ("Requested test: {v}.", "Order requested for {v}."),
}
HEDGES: dict[str, str] = {
    "symptom_duration": "Symptom duration: possibly about {v}, but the patient is unsure.",
    "snoring": "Snoring history: possibly {v}; the patient could not confirm.",
    "witnessed_apneas": "Observed breathing: unclear; there may be {v}.",
    "epworth_score": "Epworth Sleepiness Scale score: approximately {v}, form partly illegible.",
    "previous_treatment": "Previous treatment: may have tried {v}; details uncertain.",
    "suspected_condition": "Suspected condition: cannot yet tell; {v} is one possibility.",
}
SIMPLE_LABELS = {"patient_name": "Patient name", "patient_id": "Patient ID",
                 "date_of_birth": "Date of birth", "sex": "Sex",
                 "encounter_date": "Most recent encounter date",
                 "encounter_type": "Encounter type", "recent_procedure": "Most recent procedure",
                 "bmi": "BMI (latest recorded)",
                 "blood_pressure": "Blood pressure (latest recorded)"}
LIST_LABELS = {"active_conditions": "Active conditions on record:",
               "active_medications": "Active medications on record:"}
SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("PATIENT", ("patient_name", "patient_id", "date_of_birth", "sex")),
    ("RECORD HISTORY", ("encounter_date", "encounter_type", "recent_procedure")),
    ("CONDITIONS", ("active_conditions",)),
    ("MEDICATIONS", ("active_medications",)),
    ("VITALS", ("bmi", "blood_pressure")),
    ("SLEEP HISTORY", ("chief_complaint", "symptom_duration", "snoring", "witnessed_apneas",
                       "epworth_score")),
    ("PRIOR CARE", ("previous_treatment", "prior_sleep_study")),
    ("REQUEST", ("suspected_condition", "requested_test")),
)
PAGE_TWO_STARTS = "SLEEP HISTORY"


def render_field(name: str, value: Value, variant: int, hedged: bool) -> str:
    """Return the exact text (also the gold evidence) that states one field."""
    if isinstance(value, list):
        return "\n".join([LIST_LABELS[name], *(f"- {item}" for item in value)])
    if name in SIMPLE_LABELS:
        return f"{SIMPLE_LABELS[name]}: {value}"
    template = HEDGES[name] if hedged else PHRASES[name][variant % 2]
    return template.format(v=value)


@dataclass(frozen=True)
class CaseSpec:
    document_id: str
    category: str
    patient: Patient
    scenario: str
    title: str = "Sleep Medicine Referral Note"
    pair_id: str | None = None
    variant: int = 0
    omitted: tuple[str, ...] = ()
    hedged: tuple[str, ...] = ()
    overrides: tuple[tuple[str, str], ...] = ()
    multipage: bool = False


def build_document(spec: CaseSpec) -> tuple[str, GoldRecord]:
    facts = {**spec.patient.facts, **fixture_facts(spec.patient.patient_id, spec.scenario)}
    for name, value in spec.overrides:
        facts[name] = Fact(value, "test_fixture")
    header = f"{NOTICE}\n{ORIGIN_LINE}\nDocument ID: {spec.document_id}\n{spec.title}"
    pages: list[list[str]] = [[header]]
    fields: dict[str, GoldField] = {}
    for heading, names in SECTIONS:
        if spec.multipage and heading == PAGE_TWO_STARTS:
            pages.append([f"{NOTICE}\nDocument ID: {spec.document_id} (continued)"])
        lines = [heading]
        for name in names:
            fact = facts.get(name)
            base = {"field_name": name, "source_document_id": spec.document_id,
                    "provenance": fact.provenance if fact else "synthea"}
            if fact is None or name in spec.omitted:
                fields[name] = GoldField(**base, value=None, status="missing", evidence=None,
                                         page=None, in_document_status="missing")
                continue
            hedged = name in spec.hedged
            text = render_field(name, fact.value, spec.variant, hedged)
            lines.append(text)
            state = "uncertain" if hedged else "explicit"
            fields[name] = GoldField(**base, value=fact.value, status=state, evidence=text,
                                     page=len(pages), in_document_status=state,
                                     source_resources=list(fact.resources))
        if len(lines) > 1:
            pages[-1].append("\n".join(lines))
    document = "\f".join("\n\n".join(blocks) + "\n" for blocks in pages)
    record = GoldRecord(
        document_id=spec.document_id, pair_id=spec.pair_id, category=spec.category,
        source_txt=f"data/synthetic_documents/txt/{spec.document_id}.txt",
        patient_id=spec.patient.patient_id, synthea_source_file=spec.patient.source_file,
        scenario=spec.scenario, fields={n: fields[n] for n in FIELD_ORDER})
    return document, record


def mark_conflicts(first: GoldRecord, second: GoldRecord) -> list[str]:
    """Flag fields whose stated values differ between two documents of a pair."""
    conflicts = []
    for name in FIELD_ORDER:
        a, b = first.fields[name], second.fields[name]
        if a.value is None or b.value is None or a.value == b.value:
            continue
        competing = [CompetingValue(value=f.value, evidence=f.evidence, page=f.page,
                                    source_document_id=f.source_document_id,
                                    provenance=f.provenance) for f in (a, b)]
        for record, field in ((first, a), (second, b)):
            record.fields[name] = GoldField(**{**field.model_dump(), "status": "conflicting",
                                               "competing_values": competing})
        conflicts.append(name)
    return conflicts
