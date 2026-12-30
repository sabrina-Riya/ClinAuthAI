# ClinAuth AI — Engineering Instructions

## Project objective
Build an AI-assisted clinical documentation and medical necessity validation prototype.
The system supports human review by:
- Extracting information from synthetic medical documents.
- Structuring extracted information.
- Identifying missing documentation.
- Identifying possible inconsistencies.
- Retrieving relevant public medical policy passages.
- Linking findings to source evidence.
- Producing a review report.

This is a software engineering prototype. It is not a diagnostic or treatment system.

## 1. Data integrity
- Use only the supplied synthetic patient records.
- Use only the supplied public policy documents.
- Never invent patient facts.
- Never invent clinical findings.
- Never invent policy requirements.
- Never fabricate source quotations.
- Never fabricate page numbers.
- Never fabricate test results.
- Preserve original source documents.
- Clearly identify generated synthetic documents.
- Keep gold evaluation labels separate from model outputs.

## 2. Clinical safety
- Do not diagnose patients.
- Do not recommend treatment.
- Do not independently approve or deny care.
- Do not interpret missing information as evidence that a clinical event did not occur.
- Distinguish missing, explicit, uncertain and contradictory information.
- Do not infer undocumented facts.
- All findings must be reviewable by a human.
- Display a clear prototype / not for clinical use notice.

## 3. Evidence provenance
Every extracted field must include:
- Field name.
- Extracted value.
- Status.
- Source document ID.
- Page number when available.
- Supporting source quotation.
- Extraction method.

If evidence cannot be found, return null.
Do not create a quotation to justify a value.

## 4. Medical policy retrieval
- Use only supplied policy documents.
- Preserve document ID and version.
- Preserve effective date when available.
- Preserve page references.
- Retrieve passages, not invented summaries.
- Do not convert a policy into a rule unless its exact wording and applicability are verified.
- Keep policy requirements configurable.
- Do not mix policies from different jurisdictions.

## 5. Engineering standards
- Use modular Python code.
- Use Pydantic schemas.
- Add type hints.
- Handle exceptions explicitly.
- Validate inputs and outputs.
- Avoid unnecessary dependencies.
- Keep configuration separate.
- Use clear function names.
- Avoid duplicate implementations.
- Do not silently swallow errors.

## 6. AI extraction
- Require structured outputs.
- Use explicit null values for missing fields.
- Do not infer undocumented facts.
- Keep the original text.
- Keep evidence snippets for extracted values.
- Separate extraction from validation.
- Do not use an LLM to decide clinical eligibility.
- Keep a deterministic baseline for comparison.

## 7. Testing
Write tests for:
- Digital PDF extraction.
- OCR extraction.
- Missing fields.
- Invalid outputs.
- Contradictory documents.
- Evidence references.
- Policy retrieval.
- Incorrect or unsupported claims.
- API errors.
- Report generation.

Never report a test as passing unless it was run.

## 8. Evaluation
- Keep gold labels separate from predictions.
- Calculate metrics from actual outputs.
- Report field-level precision, recall and F1.
- Report exact-match accuracy where appropriate.
- Report evidence-support accuracy.
- Report retrieval Recall@K and MRR.
- Report OCR character error rate where possible.
- Do not claim clinical accuracy.
- Do not claim real-world effectiveness.

## 9. Development workflow
Before coding:
1. Inspect the existing project.
2. Read this file.
3. Explain the implementation plan.
4. Identify files to create or modify.
5. Identify dependencies.
6. Identify risks and assumptions.
7. Wait for approval before large changes.

After coding:
1. List changed files.
2. Explain the implementation.
3. Run the relevant tests.
4. Show actual terminal output.
5. Identify failures.
6. Explain limitations.
7. Do not move to the next phase automatically.

## 10. Non-negotiable rule
Never fabricate medical facts, policy criteria, citations, source text, accuracy scores or experimental results.
Build one module at a time.
