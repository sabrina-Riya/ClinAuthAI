# Batch 4 (Steps 29-33) notes

Prototype only - not for clinical use.

## Run
    python -m src.retrieval.policy_chunker     # rebuild data/processed/L36593_chunks.json
    python scripts/evaluate_retrieval.py
    python -m pytest

## Limitations - read before citing any number
- **No semantic retrieval was evaluated.** Hugging Face was blocked, so all-MiniLM-L6-v2 did not
  load. "vector" is TF-IDF (identical to "tfidf") and "hybrid" is BM25 + TF-IDF. Rerun the script
  where the model can be downloaded; `semantic_retrieval_evaluated` must then read true.
  The real-model path is tested only with a stand-in encoder. FAISS was installed but unused.
- The 25 queries and relevance labels were written by the AI assistant, not by a human.
  Treat them as a draft. One policy, 25 queries: small differences between methods mean little.
- The full 22 pages are indexed, including revision history, contractor tables and notices.
- Chunks do not cross pages. The sleepiness-scale sentence is split across pages 9 and 10.
- Requirement mappings are `pending_human_review`. Field mappings are an interpretation.
- Condition and home-test triggers are keyword matches.
- The PDF print header shows 9/4/26, but the metadata records retrieval_date 2026-12-30 as
  instructed. Confirm which is correct.
- Billing/coding (A56995) and accreditation (A55958) articles were not supplied.
- The LCD reproduces AMA/AHA copyrighted notices, which are also in the chunk file. Check the
  terms before redistributing.

## Test status
Run on the zip as supplied plus this batch: 4 failures, all in tests/test_synthetic_dataset.py,
which needs generated PDFs and raw Synthea bundles absent from the zip. In a scratch copy, after
`scripts/render_test_pdfs.py`, 1 failure remains (missing data/raw/synthea).
