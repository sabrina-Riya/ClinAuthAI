# Day 2, Batch 3 (Steps 23-28)

Prototype only - not for clinical use.

## Run
    pip install -r requirements.txt        # now includes spacy; no model download
    python scripts/render_test_pdfs.py     # PDFs are not shipped; scanned ones need Tesseract
    python -m pytest
    python scripts/evaluate_extraction.py  # CLINAUTH_LLM_* variables: see src/extraction/llm_adapter.py

## Read the scores with care
- Regex and NLP rules were written for the templates that also produced the gold labels,
  and fixed while looking at errors on these same 45 documents. There is no held-out set.
  NLP also depends on the template section headings.
- "llm(mock)" is a simple offline parser, not a language model. The OpenAI, Anthropic and
  Gemini adapters were tested only against simulated HTTP replies, never a live API.
- missing_field_accuracy of 1.0 means no method invented a value for an omitted field.

## Known limitations
- Evidence is verified against extracted/OCR text, not the page image. In CA-O002 OCR misreads
  the patient ID, and the wrong value passes verification.
- In CA-P001B OCR reads "Fentanyl!", which creates one false medication conflict.
- value_not_in_quote cannot tell whether a real quote is about the right field.
- The required-field list is the 20-field template, not a payer or policy requirement.
- "uncertain" detection uses a fixed list of hedge phrases.
- Consistency compares strings; it does not know that different wordings can mean the same.
- One existing test (test_synthea_values_trace_to_raw_bundle) needs data/raw/synthea,
  which was not in the supplied zip.
