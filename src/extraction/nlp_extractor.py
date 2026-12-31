"""Method B: spaCy tokenisation, Matcher cue phrases and section-aware rules.

Uses a blank English pipeline, so no model is downloaded. Cues are short keyword
patterns (not whole label lines), and typed values are located by their shape.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import spacy
from spacy.matcher import Matcher
from spacy.tokens import Doc

from src.extraction.base_extractor import BaseExtractor, Candidate, clean_value, collapse
from src.extraction.schemas import LIST_FIELDS, ClinicalDocument, ExtractionResult

HEADINGS = ("PATIENT", "RECORD HISTORY", "CONDITIONS", "MEDICATIONS", "VITALS",
            "SLEEP HISTORY", "PRIOR CARE", "REQUEST")


def _words(phrase: str) -> list[dict]:
    # Split on spaces: the English tokenizer would break a lowercase "id" into "i" + "d".
    return [{"LOWER": word} for word in phrase.split()]


# field -> (sections where the cue counts, cue phrases)
CUES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "patient_name": (("PATIENT",), ("patient name", "name")),
    "patient_id": (("PATIENT",), ("patient id", "mrn")),
    "date_of_birth": (("PATIENT",), ("date of birth", "dob")),
    "sex": (("PATIENT",), ("sex", "gender")),
    "encounter_date": (("RECORD HISTORY",), ("encounter date", "date of visit")),
    "encounter_type": (("RECORD HISTORY",), ("encounter type", "visit type")),
    "recent_procedure": (("RECORD HISTORY",), ("recent procedure", "last procedure")),
    "active_conditions": (("CONDITIONS",), ("active conditions", "problem list")),
    "active_medications": (("MEDICATIONS",), ("active medications", "current medications")),
    "bmi": (("VITALS",), ("bmi", "body mass index")),
    "blood_pressure": (("VITALS",), ("blood pressure", "bp")),
    "chief_complaint": (("SLEEP HISTORY",), ("chief complaint", "reason for visit")),
    "symptom_duration": (("SLEEP HISTORY",), ("symptom duration", "present for",
                                              "duration of symptoms")),
    "snoring": (("SLEEP HISTORY",), ("snoring history", "on snoring", "snoring :")),
    "witnessed_apneas": (("SLEEP HISTORY",), ("observed breathing", "bed partner report",
                                              "witnessed apneas")),
    "epworth_score": (("SLEEP HISTORY",), ("epworth", "ess")),
    "previous_treatment": (("PRIOR CARE",), ("previous treatment", "previously tried",
                                             "prior treatment")),
    "prior_sleep_study": (("PRIOR CARE",), ("prior sleep study", "earlier sleep testing",
                                            "previous sleep study")),
    "suspected_condition": (("REQUEST",), ("suspected condition", "for suspected")),
    "requested_test": (("REQUEST",), ("requested test", "order requested for", "test requested")),
}
# Words that may sit between a cue and its value.
_FILLER = re.compile(
    r"^(?:\s|:|\(latest recorded\)|on record|sleepiness scale|score|total|today|was|is|"
    r"the history is|the patient)+(?=\s|:|$)", re.IGNORECASE)
SHAPES = {
    "date_of_birth": re.compile(r"\d{4} ?- ?\d{2} ?- ?\d ?\d"),
    "encounter_date": re.compile(r"\d{4} ?- ?\d{2} ?- ?\d ?\d"),
    "bmi": re.compile(r"\d{2}(?:\.\d+)?\s*kg/m2"),
    "blood_pressure": re.compile(r"\d{2,3}\s*/\s*\d{2,3}\s*mm\s?Hg"),
    "epworth_score": re.compile(r"\d{1,2}\s*/\s*24"),
    "symptom_duration": re.compile(r"\d+\s+(?:day|week|month|year)s?"),
    "sex": re.compile(r"\b(?:female|male|other|unknown)\b", re.IGNORECASE),
}


@dataclass
class Statement:
    section: str
    start: int  # character offsets into the page text
    end: int


class NLPExtractor(BaseExtractor):
    name = "spacy_rules_v1"

    def __init__(self) -> None:
        self.nlp = spacy.blank("en")
        self.matcher = Matcher(self.nlp.vocab)
        for field, (_, phrases) in CUES.items():
            self.matcher.add(field, [_words(p) for p in phrases])

    def extract(self, document: ClinicalDocument) -> ExtractionResult:
        found: dict[str, list[Candidate]] = {}
        section = ""  # carries over a page break
        for page in document.pages:
            statements, section = self._statements(page.text, section)
            for statement in statements:
                quote = page.text[statement.start:statement.end].strip()
                hit = self._read(quote, statement.section)
                if hit:
                    field, value, hedged = hit
                    found.setdefault(field, []).append(
                        Candidate(value, quote, page.page_number, hedged))
        return self.build_result(document, found)

    def _cue(self, doc: Doc, section: str) -> tuple[str, int, int] | None:
        """Earliest, then longest, cue that is valid for this section."""
        hits = []
        for match_id, start, end in self.matcher(doc):
            field = self.nlp.vocab.strings[match_id]
            if section in CUES[field][0]:
                span = doc[start:end]
                hits.append((span.start_char, -len(span.text), field, span.end_char))
        if not hits:
            return None
        start_char, _, field, end_char = min(hits)
        return field, start_char, end_char

    def _statements(self, text: str, section: str) -> tuple[list[Statement], str]:
        """Group lines: a heading sets the section, a cue line starts a statement."""
        statements: list[Statement] = []
        current: Statement | None = None
        offset = 0
        for line in text.split("\n"):
            start, offset = offset, offset + len(line) + 1
            stripped = line.strip()
            if stripped in HEADINGS:
                section, current = stripped, None
            elif stripped.startswith(("SYNTHETIC TEST DOCUMENT", "Document ID:")):
                current = None
            elif stripped:
                cue = self._cue(self.nlp(stripped), section)
                if cue and not stripped.startswith("- "):
                    current = Statement(section, start, start + len(line))
                    statements.append(current)
                elif current:
                    current.end = start + len(line)
        return statements, section

    def _read(self, quote: str, section: str) -> tuple[str, str | list[str], bool] | None:
        doc = self.nlp(quote)
        cue = self._cue(doc, section)
        if not cue:
            return None
        field, cue_start, cue_end = cue
        if field in LIST_FIELDS:
            items: list[str] = []
            for line in quote[cue_end:].split("\n"):
                line = line.strip()
                if line.startswith("- "):
                    items.append(line[2:])
                elif items and line:
                    items[-1] += f" {line}"
            return (field, [collapse(i) for i in items], False) if items else None
        rest = collapse(quote[cue_end:])
        rest = _FILLER.sub("", rest.lstrip(" ,:")).lstrip(" ,:")
        value, hedged = clean_value(field, rest)
        shape = SHAPES.get(field)
        if shape:
            match = shape.search(value)
            if not match:
                return None
            value = clean_value(field, match.group(0))[0]
        return (field, value, hedged) if value else None
