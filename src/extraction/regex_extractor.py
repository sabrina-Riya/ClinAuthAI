"""Method A: deterministic, label-anchored regular expressions.

The labels are the wording used by the synthetic templates. Unknown wording is
reported as missing rather than guessed.
"""
from __future__ import annotations

import re

from src.extraction.base_extractor import BaseExtractor, Candidate, clean_value, collapse
from src.extraction.schemas import LIST_FIELDS, ClinicalDocument, ExtractionResult

LABELS: dict[str, tuple[str, ...]] = {
    "patient_name": (r"Patient name:",),
    "patient_id": (r"Patient ID:",),
    "date_of_birth": (r"Date of birth:",),
    "sex": (r"Sex:",),
    "encounter_date": (r"Most recent encounter date:",),
    "encounter_type": (r"Encounter type:",),
    "active_conditions": (r"Active conditions on record:",),
    "active_medications": (r"Active medications on record:",),
    "recent_procedure": (r"Most recent procedure:",),
    "bmi": (r"BMI \(latest recorded\):",),
    "blood_pressure": (r"Blood pressure \(latest recorded\):",),
    "chief_complaint": (r"Chief complaint:", r"Reason for visit:"),
    "symptom_duration": (r"Symptom duration:", r"Symptoms have been present for"),
    "snoring": (r"Snoring history:", r"On snoring, the history is:"),
    "witnessed_apneas": (r"Observed breathing:", r"Bed partner report:"),
    "epworth_score": (r"Epworth Sleepiness Scale score:", r"ESS total today was"),
    "previous_treatment": (r"Previous treatment:", r"The patient previously tried"),
    "prior_sleep_study": (r"Prior sleep study:", r"Earlier sleep testing:"),
    "suspected_condition": (r"Suspected condition:", r"Evaluation is for suspected"),
    "requested_test": (r"Requested test:", r"Order requested for"),
}
_ALL_LABELS = "|".join(label for labels in LABELS.values() for label in labels)
# A value ends at the next label, a section heading, a running header or the page end.
_STOP = (rf"(?=^[ \t]*(?i:{_ALL_LABELS}|Document ID:|SYNTHETIC TEST DOCUMENT)|"
         r"^[ \t]*[A-Z]{4,}(?: [A-Z]+)*[ \t]*$|\Z)")
_PATTERNS = {
    name: re.compile(rf"^[ \t]*(?i:{'|'.join(labels)})(?P<value>.*?){_STOP}",
                     re.MULTILINE | re.DOTALL)
    for name, labels in LABELS.items()}


def parse_list(block: str) -> list[str]:
    """Bulleted items; an unbulleted line continues the item above it."""
    items: list[str] = []
    for line in block.splitlines():
        line = line.strip()
        if line.startswith("- "):
            items.append(line[2:])
        elif line and items:
            items[-1] += f" {line}"
    return [collapse(item) for item in items]


class RegexExtractor(BaseExtractor):
    name = "regex_v1"

    def extract(self, document: ClinicalDocument) -> ExtractionResult:
        found: dict[str, list[Candidate]] = {}
        for page in document.pages:
            for field, pattern in _PATTERNS.items():
                for match in pattern.finditer(page.text):
                    candidate = self._candidate(field, match, page.page_number)
                    if candidate:
                        found.setdefault(field, []).append(candidate)
        return self.build_result(document, found)

    @staticmethod
    def _candidate(field: str, match: re.Match[str], page: int) -> Candidate | None:
        quote = match.group(0).strip()
        if field in LIST_FIELDS:
            items = parse_list(match.group("value"))
            return Candidate(items, quote, page) if items else None
        value, hedged = clean_value(field, match.group("value"))
        return Candidate(value, quote, page, hedged) if value else None
