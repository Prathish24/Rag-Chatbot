"""
ingestion.py
Handles PDF loading, text extraction, OCR for scanned pages,
cleaning, and chunking with metadata.
"""

import os
import re
import logging
from pathlib import Path
from typing import List, Dict, Any

# PDF text extraction
import pdfplumber
import fitz  # PyMuPDF - used for page images when OCR is needed

# OCR support
try:
    import pytesseract

    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    from PIL import Image
    import io
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    logging.warning("pytesseract or Pillow not installed. OCR will be skipped for scanned pages.")

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  Text cleaning helpers
# --------------------------------------------------------------------------- #

def clean_text(text: str) -> str:
    """Remove noise from extracted text."""
    if not text:
        return ""

    # Collapse whitespace runs but keep single newlines
    text = re.sub(r"[ \t]+", " ", text)

    # Remove lines that look like page numbers or running headers/footers
    # (very short lines composed mostly of digits or dashes)
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        stripped = line.strip()
        # Skip empty lines
        if not stripped:
            continue
        # Skip lines that are just page numbers (e.g. "- 4 -", "4", "Page 4")
        if re.fullmatch(r"[-\s\d|Page]+", stripped, re.IGNORECASE):
            continue
        cleaned.append(stripped)

    return "\n".join(cleaned).strip()


def detect_language(text: str) -> str:
    """Best-effort language detection without heavy dependencies."""
    try:
        from langdetect import detect
        return detect(text[:500])
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------- #
#  OCR helper
# --------------------------------------------------------------------------- #

def ocr_page(page_image_bytes: bytes) -> str:
    """Run Tesseract OCR on a page rendered as an image."""
    if not OCR_AVAILABLE:
        return ""
    try:
        image = Image.open(io.BytesIO(page_image_bytes))
        text = pytesseract.image_to_string(image)
        return text
    except Exception as e:
        logger.warning("OCR failed: %s", e)
        return ""


# --------------------------------------------------------------------------- #
#  Page-level extraction
# --------------------------------------------------------------------------- #

def extract_page_text(pdf_path: str, page_number: int) -> str:
    """
    Try native text extraction first; fall back to OCR if the page
    has very little text (likely a scanned image).
    page_number is 1-based for user-facing metadata.
    """
    text = ""

    # --- Native extraction with pdfplumber ---
    try:
        with pdfplumber.open(pdf_path) as pdf:
            page = pdf.pages[page_number - 1]
            text = page.extract_text() or ""
    except Exception as e:
        logger.debug("pdfplumber failed on page %d of %s: %s", page_number, pdf_path, e)

    # --- OCR fallback ---
    # If we got fewer than 30 characters, treat page as scanned
    if len(text.strip()) < 30 and OCR_AVAILABLE:
        try:
            doc = fitz.open(pdf_path)
            fitz_page = doc[page_number - 1]
            # Render at 200 DPI for decent OCR quality
            mat = fitz.Matrix(200 / 72, 200 / 72)
            pix = fitz_page.get_pixmap(matrix=mat)
            img_bytes = pix.tobytes("png")
            ocr_text = ocr_page(img_bytes)
            if len(ocr_text.strip()) > len(text.strip()):
                text = ocr_text
            doc.close()
        except Exception as e:
            logger.warning("OCR fallback failed on page %d: %s", page_number, e)

    return clean_text(text)


# --------------------------------------------------------------------------- #
#  Chunking
# --------------------------------------------------------------------------- #

def chunk_text(
    text: str,
    chunk_size: int = 700,
    overlap: int = 150,
) -> List[str]:
    """
    Split text into overlapping token-ish chunks.
    We approximate tokens as whitespace-separated words (close enough for
    embedding purposes without importing a full tokenizer).
    """
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        if len(chunk.strip()) > 40:   # discard tiny fragments
            chunks.append(chunk)
        if end == len(words):
            break
        start += chunk_size - overlap

    return chunks


# --------------------------------------------------------------------------- #
#  Full PDF ingestion
# --------------------------------------------------------------------------- #

def ingest_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Extract and chunk every page of a single PDF.

    Returns a list of chunk dicts:
      {
        "text": str,
        "pdf_id": str,          # filename without extension
        "filename": str,        # basename
        "filepath": str,        # full path
        "page": int,            # 1-based page number
        "chunk_index": int,     # chunk order within the page
        "language": str,
      }
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    filename = path.name
    pdf_id = path.stem

    records = []

    try:
        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
    except Exception as e:
        logger.error("Cannot open %s: %s", pdf_path, e)
        return records

    logger.info("Ingesting '%s' (%d pages)...", filename, total_pages)

    for page_num in range(1, total_pages + 1):
        page_text = extract_page_text(pdf_path, page_num)
        if not page_text:
            continue

        language = detect_language(page_text)
        chunks = chunk_text(page_text)

        for idx, chunk in enumerate(chunks):
            records.append({
                "text": chunk,
                "pdf_id": pdf_id,
                "filename": filename,
                "filepath": str(path.resolve()),
                "page": page_num,
                "chunk_index": idx,
                "language": language,
            })

    logger.info("  -> %d chunks extracted from '%s'", len(records), filename)
    return records


def ingest_folder(folder_path: str) -> List[Dict[str, Any]]:
    """
    Ingest all PDFs inside a directory (non-recursive for simplicity).
    Returns combined list of chunk records.
    """
    folder = Path(folder_path)
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder_path}")

    pdf_files = sorted(folder.glob("*.pdf"))
    if not pdf_files:
        print(f"  [Warning] No PDF files found in '{folder_path}'")
        return []

    print(f"Found {len(pdf_files)} PDF file(s) in '{folder_path}'")

    all_records: List[Dict[str, Any]] = []
    for pdf_file in pdf_files:
        try:
            records = ingest_pdf(str(pdf_file))
            all_records.extend(records)
        except Exception as e:
            logger.error("Failed to ingest '%s': %s", pdf_file.name, e)

    print(f"Total chunks extracted: {len(all_records)}")
    return all_records
