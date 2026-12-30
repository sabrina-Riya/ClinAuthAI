"""Unit tests for PDF validation, page extraction, OCR fallback and error rates."""
from __future__ import annotations

import sys
from pathlib import Path

import pymupdf
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_ocr import edit_distance, page_counts  # noqa: E402
from src.ingestion import ocr_engine, text_extractor  # noqa: E402
from src.ingestion.document_cleaner import clean_text  # noqa: E402
from src.ingestion.pdf_loader import (CorruptedPDFError, EmptyPDFError,  # noqa: E402
                                      EncryptedPDFError, NotAPDFError, PDFNotFoundError)
from src.ingestion.text_extractor import IngestionConfig, extract_document  # noqa: E402

PDFS = ROOT / "data" / "synthetic_documents" / "pdfs"
needs_ocr = pytest.mark.skipif(ocr_engine.find_tesseract() is None,
                               reason="Tesseract is not installed")
LONG = "Synthetic page text for ingestion testing, number {}."


def make_pdf(path: Path, texts: list[str], **save_options) -> Path:
    with pymupdf.open() as document:
        for text in texts:
            page = document.new_page()
            if text:
                page.insert_text((72, 72), text, fontsize=14)
        document.save(path, **save_options)
    return path


def make_image_pdf(path: Path, text: str) -> Path:
    """One page holding only a picture of the text."""
    with pymupdf.open() as source:
        source.new_page().insert_text((72, 72), text, fontsize=16)
        pixmap = source[0].get_pixmap(dpi=200)
    with pymupdf.open() as output:
        page = output.new_page()
        page.insert_image(page.rect, pixmap=pixmap)
        output.save(path)
    return path


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(PDFNotFoundError):
        extract_document(tmp_path / "absent.pdf")


def test_directory_is_not_a_file(tmp_path: Path) -> None:
    with pytest.raises(PDFNotFoundError):
        extract_document(tmp_path)


@pytest.mark.parametrize("content,error", [
    (b"", EmptyPDFError),
    (b"plain text renamed to pdf", NotAPDFError),
    (b"%PDF-1.7\ngarbage that is not a document", CorruptedPDFError),
])
def test_bad_content(tmp_path: Path, content: bytes, error: type[Exception]) -> None:
    path = tmp_path / "bad.pdf"
    path.write_bytes(content)
    with pytest.raises(error):
        extract_document(path)


@pytest.mark.parametrize("fraction", [0.3, 0.6, 0.9])
def test_truncated_pdf_is_rejected(tmp_path: Path, fraction: float) -> None:
    path = make_pdf(tmp_path / "t.pdf", [LONG.format(1), LONG.format(2)])
    data = path.read_bytes()
    path.write_bytes(data[: int(len(data) * fraction)])
    with pytest.raises((CorruptedPDFError, EmptyPDFError)):
        extract_document(path)


def test_pdf_with_no_pages(tmp_path: Path) -> None:
    objects = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[]/Count 0>>"]
    body, offsets = b"%PDF-1.4\n", []
    for number, content in enumerate(objects, 1):
        offsets.append(len(body))
        body += b"%d 0 obj\n%s\nendobj\n" % (number, content)
    xref = b"xref\n0 3\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    path = tmp_path / "nopages.pdf"
    path.write_bytes(body + xref + b"trailer\n<</Size 3/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % len(body))
    with pytest.raises(EmptyPDFError):
        extract_document(path)


def test_password_protected(tmp_path: Path) -> None:
    path = make_pdf(tmp_path / "locked.pdf", [LONG.format(1)],
                    encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="u", owner_pw="o")
    with pytest.raises(EncryptedPDFError):
        extract_document(path)


def test_pages_stay_separate_and_numbered(tmp_path: Path) -> None:
    result = extract_document(make_pdf(tmp_path / "m.pdf", [LONG.format(i) for i in (1, 2, 3)]))
    assert result.metadata.page_count == 3
    assert [p.page_number for p in result.pages] == [1, 2, 3]
    assert [p.text for p in result.pages] == [LONG.format(i) for i in (1, 2, 3)]
    assert {p.extraction_method for p in result.pages} == {"pymupdf"}


def test_fallback_is_per_page_and_uses_threshold(tmp_path: Path, monkeypatch) -> None:
    calls: list[int] = []

    def fake_ocr(page, *args) -> str:
        calls.append(page.number + 1)
        return "text recovered by optical character recognition"

    monkeypatch.setattr(text_extractor, "ocr_page", fake_ocr)
    result = extract_document(make_pdf(tmp_path / "x.pdf", ["x" * 30, "x" * 29, ""]))
    assert calls == [2, 3]
    assert [p.extraction_method for p in result.pages] == ["pymupdf", "tesseract_ocr", "tesseract_ocr"]


def test_poorer_ocr_does_not_replace_short_digital_text(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(text_extractor, "ocr_page", lambda *args: "")
    page = extract_document(make_pdf(tmp_path / "s.pdf", ["Signed."])).pages[0]
    assert (page.text, page.extraction_method) == ("Signed.", "pymupdf")
    assert len(page.warnings) == 2


def test_missing_tesseract_raises_only_when_needed(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(ocr_engine, "find_tesseract", lambda: None)
    assert extract_document(make_pdf(tmp_path / "d.pdf", [LONG.format(1)])).pages
    with pytest.raises(ocr_engine.OCRUnavailableError):
        extract_document(make_pdf(tmp_path / "b.pdf", [""]))


def test_windows_path_used_when_not_on_path(tmp_path: Path, monkeypatch) -> None:
    fake = tmp_path / "tesseract.exe"
    fake.write_bytes(b"")
    monkeypatch.setattr(ocr_engine.shutil, "which", lambda name: None)
    monkeypatch.delenv("TESSERACT_CMD", raising=False)
    assert r"C:\Program Files\Tesseract-OCR\tesseract.exe" in ocr_engine.WINDOWS_TESSERACT_PATHS
    monkeypatch.setattr(ocr_engine, "WINDOWS_TESSERACT_PATHS", (str(fake),))
    assert ocr_engine.find_tesseract() == str(fake)


@needs_ocr
def test_real_ocr_on_image_only_page(tmp_path: Path) -> None:
    path = make_image_pdf(tmp_path / "img.pdf", "Synthetic scanned page for optical reading")
    page = extract_document(path).pages[0]
    assert page.extraction_method == "tesseract_ocr"
    assert "scanned page" in page.text


@pytest.mark.parametrize("name,method,pages", [
    ("CA-C001", "pymupdf", 1), ("CA-C002", "pymupdf", 2),
    pytest.param("CA-C005", "tesseract_ocr", 1, marks=needs_ocr)])
def test_dataset_pdfs(name: str, method: str, pages: int) -> None:
    path = PDFS / f"{name}.pdf"
    if not path.is_file():
        pytest.skip(f"{path.name} not present")
    result = extract_document(path, IngestionConfig())
    assert [p.page_number for p in result.pages] == list(range(1, pages + 1))
    assert all(p.extraction_method == method and f"Document ID: {name}" in p.text
               for p in result.pages)


def test_cleaner_keeps_values_and_units() -> None:
    assert clean_text("BMI:\u00a0  30.3 kg/m²\r\n\r\n\r\n\r\nnext \x07") == "BMI: 30.3 kg/m²\n\nnext"


def test_error_rate_arithmetic() -> None:
    assert edit_distance("kitten", "sitting") == 3
    assert page_counts("a b\nc", "a b c")["char_edits"] == 0
    assert page_counts("one two", "one tw0") == {"char_edits": 1, "ref_chars": 7,
                                                 "word_edits": 1, "ref_words": 2}
