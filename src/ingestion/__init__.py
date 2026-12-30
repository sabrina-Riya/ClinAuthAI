"""PDF ingestion: validation, page-level text extraction and OCR fallback."""
from src.ingestion.document_metadata import DocumentMetadata, PageText
from src.ingestion.ocr_engine import OCRError, OCRUnavailableError
from src.ingestion.pdf_loader import (CorruptedPDFError, EmptyPDFError, EncryptedPDFError,
                                      NotAPDFError, PDFError, PDFNotFoundError)

# extract_document lives in src.ingestion.text_extractor; it is not re-exported here so
# that "python -m src.ingestion.text_extractor" runs without a double-import warning.
__all__ = ["CorruptedPDFError", "DocumentMetadata", "EmptyPDFError", "EncryptedPDFError",
           "NotAPDFError", "OCRError", "OCRUnavailableError", "PDFError", "PDFNotFoundError",
           "PageText"]
