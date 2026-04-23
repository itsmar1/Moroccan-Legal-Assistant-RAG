from pathlib import Path
from loguru import logger
from pdf_parser import parse_pdf
from article_chunker import chunk_into_articles, save_articles
from config import RAW_DIR, PROCESSED_DIR

LEGAL_CODES = {
    "constitution_2011_ar.pdf":  ("الدستور",        "constitution"),
    "labor_code_ar.pdf":         ("مدونة الشغل",     "labor_code"),
    "family_code_ar.pdf":        ("مدونة الأسرة",    "family_code"),
    "penal_code_ar.pdf":         ("القانون الجنائي", "penal_code"),
    "commercial_code_ar.pdf":    ("القانون التجاري", "commercial_code"),
}


def run_ingestion(raw_dir: Path, processed_dir: Path) -> dict:
    """
    Full ingestion pipeline: PDF → cleaned articles → JSONL.
    Returns a summary dict with counts per code.
    """
    summary = {}

    raw_dir = RAW_DIR
    processed_dir = PROCESSED_DIR

    for filename, (code_name, code_slug) in LEGAL_CODES.items():
        pdf_path = raw_dir / filename

        if not pdf_path.exists():
            logger.warning(f"Not found, skipping: {pdf_path}")
            continue

        logger.info(f"Processing: {filename}")

        # Parse PDF
        raw_doc = parse_pdf(pdf_path, code_name)

        if raw_doc.scanned_page_count == len(raw_doc.pages):
            logger.error(f"{filename} is fully scanned — OCR required (see README)")
            summary[code_slug] = {"status": "needs_ocr", "articles": 0}
            continue

        # Chunk into articles
        articles = chunk_into_articles(
            text=raw_doc.full_text,
            code_name=code_name,
            code_slug=code_slug,
        )

        # Save
        save_articles(articles, processed_dir)
        summary[code_slug] = {
            "status": "ok",
            "articles": len(articles),
            "scanned_pages": raw_doc.scanned_page_count,
        }

    return summary


if __name__ == "__main__":
    from pathlib import Path
    raw = Path("data/raw")
    processed = Path("data/processed")
    result = run_ingestion(raw, processed)
    for code, info in result.items():
        print(f"{code}: {info}")