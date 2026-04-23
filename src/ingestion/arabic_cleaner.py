import re
import unicodedata
import arabic_reshaper
from bidi.algorithm import get_display
from loguru import logger


# Arabic Unicode ranges and normalization targets
HARAKAT = re.compile(r'[\u0610-\u061A\u064B-\u065F\u0670]')  # diacritics
TATWEEL = re.compile(r'\u0640+')                               # kashida
PUNCTUATION_NORMALIZE = str.maketrans({
    '،': ',',   # Arabic comma → standard
    '؛': ';',   # Arabic semicolon
    '؟': '?',   # Arabic question mark
})
EXTRA_WHITESPACE = re.compile(r'\s{2,}')
LONE_NEWLINES = re.compile(r'\n{3,}')


def normalize_arabic(text: str, remove_diacritics: bool = True) -> str:
    """
    Normalize Arabic legal text for consistent processing.

    Why each step matters:
    - Harakat removal: legal texts sometimes include diacritics for clarity,
      but they create embedding mismatches (نَصّ vs نص are the same word).
    - Tatweel removal: purely cosmetic, breaks tokenization.
    - Unicode normalization: handles different encodings of the same character.
    - Alef normalization: أ إ آ ا are often used interchangeably in scanned PDFs.
    """
    if not text or not text.strip():
        return ""

    # Remove diacritics (harakat) — keep for display, remove for indexing
    if remove_diacritics:
        text = HARAKAT.sub('', text)

    # Remove tatweel (decorative stretching)
    text = TATWEEL.sub('', text)

    # Normalize Unicode (handles different encodings of same character)
    text = unicodedata.normalize('NFKC', text)

    # Normalize Alef variants → plain Alef (ا)
    text = re.sub(r'[أإآ]', 'ا', text)

    # Normalize Teh Marbuta variants
    text = re.sub(r'ة', 'ه', text)   # optional — comment out if you want exact match

    # Normalize punctuation
    text = text.translate(PUNCTUATION_NORMALIZE)

    # Clean whitespace
    text = EXTRA_WHITESPACE.sub(' ', text)
    text = LONE_NEWLINES.sub('\n\n', text)

    return text.strip()


def prepare_for_display(text: str) -> str:
    """
    Reshape and apply BiDi algorithm for correct Arabic rendering in non-RTL contexts.
    Use this for the Streamlit UI, NOT for the index.
    """
    reshaped = arabic_reshaper.reshape(text)
    return get_display(reshaped)


def detect_language_mix(text: str) -> dict:
    """
    Detect the proportion of Arabic vs French/Latin characters.
    Useful for identifying bilingual pages that need special handling.
    """
    arabic_chars = len(re.findall(r'[\u0600-\u06FF]', text))
    latin_chars = len(re.findall(r'[a-zA-ZÀ-ÿ]', text))
    total = arabic_chars + latin_chars

    if total == 0:
        return {"arabic": 0.0, "latin": 0.0, "other": 1.0}

    return {
        "arabic": arabic_chars / total,
        "latin": latin_chars / total,
        "other": max(0, 1 - (arabic_chars + latin_chars) / len(text)) if text else 0,
    }



# Noise patterns specific to our PDF sources
NOISE_PATTERNS = [
    # Penal code header stamp
    re.compile(r'وحدة\s+الدراسات\s+والت[^\n]*', re.UNICODE),
    re.compile(r'مركز\s+الدراسات\s+وأبحاث[^\n]*', re.UNICODE),
    # Page numbers: standalone digits on their own line
    re.compile(r'(?:^|\n)\s*-?\s*\d{1,4}\s*-?\s*(?:\n|$)', re.MULTILINE),
    # Font-glyph garbage (non-Arabic, non-Latin, non-digit sequences)
    re.compile(r'[Ø\]\[<>{}\'\"\\]{2,}', re.UNICODE),
    # Broken ligature artifacts: ا, ا0 ا* patterns
    re.compile(r'ا[,،0*]', re.UNICODE),
]

def clean_article_text(text: str) -> str:
    """Remove noise specific to Moroccan legal PDF extractions."""
    for pattern in NOISE_PATTERNS:
        text = pattern.sub(' ', text)
    # Collapse excess whitespace created by removals
    text = EXTRA_WHITESPACE.sub(' ', text)
    text = LONE_NEWLINES.sub('\n\n', text)
    return text.strip()