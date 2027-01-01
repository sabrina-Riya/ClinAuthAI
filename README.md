# ClinAuth AI
**AI-Assisted Clinical Documentation and Medical Necessity Validation Platform (Prototype)**

> **Disclaimer:** Prototype built on synthetic patient records (Synthea) and CMS LCD L36593 v37. Not for clinical or coverage decisions. All findings require human review.

## Measured Results (45 Synthetic Documents + 25 Policy Queries)
- **OCR / Ingestion:** 0.000% CER on digital PDFs; 0.107% CER (1.183% WER) on scanned PDFs via Tesseract.
- **Extraction (Regex / spaCy):** 0.9977 Precision, 0.9977 Recall, 0.9977 F1, 1.0000 Missing-Field Accuracy, 1.0000 Evidence-Support Rate.
- **Policy Retrieval (LCD L36593 v37):** Hybrid RRF achieved 0.740 Recall@3, 0.820 Recall@5, and 0.665 MRR.
- **Automated Tests:** 223 passed via pytest.
