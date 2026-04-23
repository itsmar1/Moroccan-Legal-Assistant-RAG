import re
import json
from pathlib import Path
from dataclasses import dataclass, field
from loguru import logger
from arabic_cleaner import normalize_arabic


@dataclass
class LegalArticle:
    """
    A single legal article — the atomic unit of the knowledge base.
    Everything downstream (embeddings, citations, evaluation) references this.
    """
    article_id: str          # e.g. "labor_code_ar_100"
    article_number: str      # e.g. "المادة 100"
    article_number_int: int  # e.g. 100  (for sorting/filtering)
    code_name: str           # e.g. "مدونة الشغل"
    code_slug: str           # e.g. "labor_code"
    raw_text: str            # original text
    clean_text: str          # normalized text for indexing
    chapter: str = ""        # parent chapter, if extractable
    section: str = ""        # parent section, if extractable
    page_num: int = 0


# Arabic article number patterns — covers the main variants in Moroccan legal texts
ARTICLE_PATTERNS = [
    re.compile(r'الفصل\s+(\d+)', re.UNICODE),          # الفصل — used in older codes
    re.compile(r'المادة\s+(\d+)', re.UNICODE),          # المادة — used in modern codes
    re.compile(r'المادة\s+([٠-٩]+)', re.UNICODE),      # Eastern Arabic numerals
    re.compile(r'Article\s+(\d+)', re.IGNORECASE),      # French fallback
]

ARABIC_NUMERALS = str.maketrans('٠١٢٣٤٥٦٧٨٩', '0123456789')


def arabic_numeral_to_int(s: str) -> int:
    """Convert Eastern Arabic numerals (٠١٢) to Western (012) and parse."""
    return int(s.translate(ARABIC_NUMERALS))


def find_article_boundaries(text: str) -> list[tuple[int, str, int]]:
    """
    Find all article start positions in a document.
    Returns list of (char_position, article_number_str, article_number_int).
    """
    boundaries = []

    for pattern in ARTICLE_PATTERNS:
        for match in pattern.finditer(text):
            num_str = match.group(1)
            try:
                num_int = arabic_numeral_to_int(num_str)
                boundaries.append((match.start(), match.group(0), num_int))
            except ValueError:
                logger.warning(f"Could not parse article number: {num_str}")
                continue

    # Sort by position, deduplicate overlapping matches
    boundaries.sort(key=lambda x: x[0])
    deduped = []
    last_pos = -1
    for pos, label, num in boundaries:
        if pos > last_pos + 5:  # 5-char minimum gap to avoid duplicates
            deduped.append((pos, label, num))
            last_pos = pos

    return deduped


def chunk_into_articles(
    text: str,
    code_name: str,
    code_slug: str,
) -> list[LegalArticle]:
    """
    Split a full legal code text into individual articles.
    This is the core chunking logic — we respect article boundaries,
    never splitting mid-article.
    """
    boundaries = find_article_boundaries(text)

    if not boundaries:
        logger.warning(f"No article boundaries found in {code_slug} — check PDF extraction")
        return []

    articles = []

    for i, (start_pos, article_label, article_num) in enumerate(boundaries):
        # Article text runs from this boundary to the next
        end_pos = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
        raw_text = text[start_pos:end_pos].strip()

        if len(raw_text) < 20:  # skip near-empty articles
            continue

        article = LegalArticle(
            article_id=f"{code_slug}_art_{article_num}",
            article_number=article_label,
            article_number_int=article_num,
            code_name=code_name,
            code_slug=code_slug,
            raw_text=raw_text,
            clean_text=normalize_arabic(raw_text),
        )
        articles.append(article)

    logger.info(f"Extracted {len(articles)} articles from {code_slug}")
    return articles


def save_articles(articles: list[LegalArticle], output_dir: Path) -> None:
    """Save articles as a JSONL file — one article per line."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if not articles:
        return

    code_slug = articles[0].code_slug
    output_path = output_dir / f"{code_slug}_articles.jsonl"

    with open(output_path, "w", encoding="utf-8") as f:
        for article in articles:
            f.write(json.dumps({
                "article_id": article.article_id,
                "article_number": article.article_number,
                "article_number_int": article.article_number_int,
                "code_name": article.code_name,
                "code_slug": article.code_slug,
                "raw_text": article.raw_text,
                "clean_text": article.clean_text,
                "chapter": article.chapter,
                "section": article.section,
            }, ensure_ascii=False) + "\n")

    logger.info(f"Saved {len(articles)} articles to {output_path}")