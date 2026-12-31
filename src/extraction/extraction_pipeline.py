"""Extract, verify evidence, then check documentation completeness.

Usage: python -m src.extraction.extraction_pipeline file.pdf [--method regex|nlp|llm]
"""
from __future__ import annotations

import argparse

from src.extraction.base_extractor import BaseExtractor
from src.extraction.evidence_verifier import VerificationReport, verify
from src.extraction.llm_extractor import LLMExtractor
from src.extraction.nlp_extractor import NLPExtractor
from src.extraction.regex_extractor import RegexExtractor
from src.extraction.schemas import ClinicalDocument, ExtractionResult, StrictModel
from src.ingestion.text_extractor import extract_document
from src.validation.missing_field_validator import validate
from src.validation.validation_result import ValidationResult

EXTRACTORS: dict[str, type[BaseExtractor]] = {
    "regex": RegexExtractor, "nlp": NLPExtractor, "llm": LLMExtractor}
NOTICE = "Prototype output - not for clinical use. All findings require human review."


class PipelineOutput(StrictModel):
    notice: str = NOTICE
    result: ExtractionResult  # as extracted; unverified values are flagged, not rewritten
    verification: VerificationReport
    validation: ValidationResult

    @property
    def requires_human_review(self) -> bool:
        return self.verification.requires_human_review or bool(self.validation.findings)


def run_pipeline(document: ClinicalDocument, extractor: BaseExtractor) -> PipelineOutput:
    result = extractor.extract(document)
    report = verify(document, result)
    return PipelineOutput(result=result, verification=report,
                          validation=validate(result, report))


def load_clinical_document(path: str) -> ClinicalDocument:
    extracted = extract_document(path)
    return ClinicalDocument(metadata=extracted.metadata, pages=extracted.pages)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf")
    parser.add_argument("--method", choices=EXTRACTORS, default="regex")
    args = parser.parse_args()
    document = load_clinical_document(args.pdf)
    print(run_pipeline(document, EXTRACTORS[args.method]()).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
