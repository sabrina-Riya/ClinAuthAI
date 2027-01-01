# System Architecture
Modular pipeline: PDF/OCR ingestion -> Regex/spaCy/LLM extraction -> Verbatim evidence verification -> Missing-field & cross-document consistency checks -> CMS L36593 hybrid retrieval -> SQLite/FastAPI/Streamlit review.
