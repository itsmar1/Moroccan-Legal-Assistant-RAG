import json
import pickle
from pathlib import Path
from rank_bm25 import BM25Okapi
from loguru import logger
import re


def tokenize_arabic(text: str) -> list[str]:
    """
    Simple whitespace + punctuation tokenizer for Arabic.
    We keep this intentionally simple — Arabic morphology is complex,
    and over-stemming legal terms causes more harm than good.
    For example, stemming 'المادة' to 'مادة' loses the definiteness
    marker that distinguishes article headers from inline mentions.
    """
    # Remove punctuation but keep Arabic letters, digits, spaces
    text = re.sub(r'[^\u0600-\u06FF\u0660-\u0669\s\d]', ' ', text)
    tokens = text.split()
    # Filter very short tokens (single chars are usually noise)
    return [t for t in tokens if len(t) > 1]


class BM25Retriever:
    """
    BM25 sparse retriever for Arabic legal text.
    Saved to disk after building so we don't rebuild on every run.
    """

    def __init__(self):
        self.bm25: BM25Okapi | None = None
        self.article_ids: list[str] = []
        self.corpus: list[str] = []

    def build(self, articles: list[dict]) -> None:
        """Build BM25 index from processed articles."""
        logger.info(f"Building BM25 index over {len(articles)} articles")
        self.corpus = [a["clean_text"] for a in articles]
        self.article_ids = [a["article_id"] for a in articles]
        tokenized = [tokenize_arabic(text) for text in self.corpus]
        self.bm25 = BM25Okapi(tokenized)
        logger.info("BM25 index built")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "bm25": self.bm25,
                "article_ids": self.article_ids,
                "corpus": self.corpus,
            }, f)
        logger.info(f"BM25 index saved to {path}")

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.bm25 = data["bm25"]
        self.article_ids = data["article_ids"]
        self.corpus = data["corpus"]
        logger.info(f"BM25 index loaded from {path} ({len(self.article_ids)} articles)")

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Returns list of (article_id, bm25_score) sorted by score descending."""
        if self.bm25 is None:
            raise RuntimeError("BM25 index not built or loaded")
        tokens = tokenize_arabic(query)
        scores = self.bm25.get_scores(tokens)
        top_indices = scores.argsort()[::-1][:top_k]
        return [
            (self.article_ids[i], float(scores[i]))
            for i in top_indices
            if scores[i] > 0
        ]