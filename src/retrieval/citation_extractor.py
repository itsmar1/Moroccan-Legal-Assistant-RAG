from dataclasses import dataclass
from config import LEGAL_CODES


@dataclass
class Citation:
    article_id:     str
    article_number: str
    code_name:      str
    code_slug:      str
    excerpt:        str    # first 200 chars of the article — shown in UI
    relevance_rank: int    # 1 = most relevant


def extract_citations(reranked_articles: list[dict]) -> list[Citation]:
    """
    Build structured citation objects from reranked articles.
    These are attached to every answer so the UI can render
    clickable source references.
    """
    citations = []
    for rank, article in enumerate(reranked_articles, start=1):
        citations.append(Citation(
            article_id     = article["article_id"],
            article_number = article.get("article_number", ""),
            code_name      = article.get("code_name",
                                LEGAL_CODES.get(article.get("code_slug", ""), "")),
            code_slug      = article.get("code_slug", ""),
            excerpt        = article.get("clean_text", "")[:200].strip(),
            relevance_rank = rank,
        ))
    return citations