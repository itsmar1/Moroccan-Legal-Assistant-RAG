import re
import json
from pathlib import Path
from dataclasses import dataclass, field
from loguru import logger
from arabic_cleaner import normalize_arabic, clean_article_text


@dataclass
class LegalArticle:
    article_id: str
    article_number: str
    article_number_int: int
    code_name: str
    code_slug: str
    raw_text: str
    clean_text: str
    chapter: str = ""
    section: str = ""
    page_num: int = 0


ARABIC_NUMERALS = str.maketrans('٠١٢٣٤٥٦٧٨٩', '0123456789')


def arabic_numeral_to_int(s: str) -> int:
    return int(s.translate(ARABIC_NUMERALS))


def normalize_pdf_text(text: str) -> str:
    """Fix PDF extraction artifacts before pattern matching."""
    # Fix split alef-lam: 'ال مادة' → 'المادة'
    text = re.sub(r'ال\s+(مادة|فصل)', r'ال\1', text)
    # Normalize newline between keyword and number: 'المادة\n64' → 'المادة 64'
    text = re.sub(r'(المادة|الفصل)\s*\n\s*(\d+)', r'\1 \2', text)
    return text


# Context-aware patterns: match keyword+number only when preceded by
# a newline, whitespace, or a dash/bracket — i.e. structural positions,
# not mid-sentence references.
#
# (?:^|[\n\r]) — start of line
# \s*          — optional leading whitespace
# [-–]?\s*     — optional leading dash (some codes use '- المادة 5 -')
# (المادة|الفصل) — the keyword
# \s*          — zero or more spaces (handles concatenated numbers)
# (\d+|[٠-٩]+) — the article number

HEADER_PATTERN = re.compile(
    r'(?:^|[\n\r])'           # must start at beginning of a line
    r'\s*'                     # optional leading whitespace
    r'[-–]?\s*'               # optional dash prefix
    r'(المادة|الفصل)'         # keyword
    r'\s*'                     # zero or more spaces
    r'(\d+|[٠-٩]+)'           # article number (Western or Eastern Arabic)
    r'(?!\s*\d)',              # NOT followed by more digits (avoids law citations like 'المادة 15.95')
    re.MULTILINE | re.UNICODE
)

# Some codes use the pattern 'المادة\n123\n' where number is on its own line
HEADER_PATTERN_SPLIT = re.compile(
    r'(?:^|[\n\r])'
    r'\s*[-–]?\s*'
    r'(المادة|الفصل)'
    r'\s*\n\s*'
    r'(\d+|[٠-٩]+)'
    r'(?:\s*\n|\s*$)',
    re.MULTILINE | re.UNICODE
)

CODE_PRIMARY_KEYWORD = {
    "constitution":    "الفصل",
    "labor_code":      "المادة",
    "family_code":     "المادة",
    "penal_code":      "الفصل",
    "commercial_code": "المادة",
}


def find_article_boundaries(
    text: str,
    code_slug: str,
    expected_min: int = 50,
) -> list[tuple[int, str, int]]:
    """
    Find article boundaries using line-start context matching.
    Falls back to progressively looser patterns if count is too low.
    """
    primary = CODE_PRIMARY_KEYWORD.get(code_slug, "المادة")
    boundaries = []

    # Try both patterns and merge
    for pattern in [HEADER_PATTERN, HEADER_PATTERN_SPLIT]:
        for match in pattern.finditer(text):
            keyword = match.group(1)
            if keyword != primary:
                continue
            num_str = match.group(2)
            try:
                num_int = arabic_numeral_to_int(num_str)
                if num_int <= 0 or num_int > 2000:
                    continue
                # Use the position of the keyword itself (skip leading \n)
                pos = match.start()
                # Advance past the leading newline to the actual keyword start
                while pos < len(text) and text[pos] in '\n\r\t ':
                    pos += 1
                boundaries.append((pos, match.group(0).strip(), num_int))
            except ValueError:
                continue

    # Sort by position, deduplicate by proximity (same article found by both patterns)
    boundaries.sort(key=lambda x: x[0])
    deduped = []
    last_pos = -100
    for pos, label, num in boundaries:
        if pos - last_pos > 5:
            deduped.append((pos, label, num))
            last_pos = pos

    logger.info(f"{code_slug}: found {len(deduped)} boundaries with context-aware patterns")

    # If still too low, fall back to looser matching and log a warning
    if len(deduped) < expected_min:
        logger.warning(
            f"{code_slug}: only {len(deduped)} articles found, "
            f"expected at least {expected_min}. "
            f"Running diagnostic — check output below."
        )
        _diagnose_low_count(text, primary, code_slug)

    return deduped


def _diagnose_low_count(text: str, keyword: str, code_slug: str) -> None:
    """
    When count is too low, print the first 20 raw occurrences of the keyword
    with surrounding context so we can see exactly what the pattern is missing.
    """
    simple = re.compile(re.escape(keyword) + r'\s{0,3}(\d+)', re.UNICODE)
    matches = list(simple.finditer(text))
    logger.warning(f"{code_slug}: simple scan finds {len(matches)} raw '{keyword}' occurrences")

    print(f"\n=== DIAGNOSTIC: {code_slug} — first 20 raw '{keyword}' occurrences ===")
    for i, m in enumerate(matches[:20]):
        start = max(0, m.start() - 40)
        end = min(len(text), m.end() + 40)
        print(f"  [{i+1}] pos={m.start()} | context: {repr(text[start:end])}")
    print("=" * 60)


def chunk_into_articles(
    text: str,
    code_name: str,
    code_slug: str,
) -> list[LegalArticle]:
    text = normalize_pdf_text(text)
    boundaries = find_article_boundaries(text, code_slug)

    if not boundaries:
        logger.warning(f"No article boundaries found in {code_slug}")
        return []

    articles = []
    for i, (start_pos, article_label, article_num) in enumerate(boundaries):
        end_pos = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
        raw_text = text[start_pos:end_pos].strip()

        if len(raw_text) < 20:
            continue

        articles.append(LegalArticle(
            article_id=f"{code_slug}_art_{article_num}",
            article_number=article_label,
            article_number_int=article_num,
            code_name=code_name,
            code_slug=code_slug,
            raw_text=raw_text,
            clean_text=normalize_arabic(clean_article_text(raw_text)),
        ))

    logger.info(f"Extracted {len(articles)} articles from {code_slug}")
    return articles


def save_articles(articles: list[LegalArticle], output_dir: Path) -> None:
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