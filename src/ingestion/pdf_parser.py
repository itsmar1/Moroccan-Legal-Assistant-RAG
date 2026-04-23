from pathlib import Path
import fitz  # PyMuPDF
from loguru import logger
from dataclasses import dataclass, field


@dataclass
class RawPage:
    page_num: int
    text: str
    is_scanned: bool


@dataclass
class RawDocument:
    source_file: str
    code_name: str
    pages: list[RawPage] = field(default_factory=list)
    language: str = "ar"

    @property
    def full_text(self) -> str:
        return "\n".join(p.text for p in self.pages if not p.is_scanned)

    @property
    def scanned_page_count(self) -> int:
        return sum(1 for p in self.pages if p.is_scanned)


def is_scanned_page(page: fitz.Page, min_chars: int = 50) -> bool:
    """Heuristic: if a page has very little extractable text, it's likely scanned."""
    return len(page.get_text().strip()) < min_chars


def parse_pdf(pdf_path: Path, code_name: str) -> RawDocument:
    """
    Extract text from a PDF, flagging scanned pages.
    PyMuPDF handles Arabic text direction natively.
    """
    doc = fitz.open(pdf_path)
    raw_doc = RawDocument(
        source_file=str(pdf_path),
        code_name=code_name,
    )

    for page_num, page in enumerate(doc):
        scanned = is_scanned_page(page)
        if scanned:
            logger.warning(f"Page {page_num + 1} of {pdf_path.name} appears scanned — OCR needed")
            text = ""
        else:
            # 'dict' mode gives word-level bounding boxes — useful for RTL ordering
            text = page.get_text("text")

        raw_doc.pages.append(RawPage(
            page_num=page_num + 1,
            text=text,
            is_scanned=scanned,
        ))

    logger.info(
        f"Parsed {pdf_path.name}: {len(raw_doc.pages)} pages, "
        f"{raw_doc.scanned_page_count} scanned"
    )
    return raw_doc