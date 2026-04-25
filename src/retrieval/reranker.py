from loguru import logger
from config import RERANK_TOP_K


def score_article_relevance(query: str, article: dict) -> float:
    """
    Heuristic reranker combining multiple signals.

    Why not a cross-encoder model (e.g. ms-marco-MiniLM)?
    Cross-encoders give better reranking quality but add ~2s latency
    on CPU per query. For a portfolio demo on old hardware, the heuristic
    reranker gives acceptable quality at negligible cost.
    The architecture is designed to swap in a cross-encoder — see the
    note in README under 'Production improvements'.
    """
    score = 0.0
    query_lower = query.lower()
    clean_text  = article.get("clean_text", "").lower()
    raw_text    = article.get("raw_text", "").lower()

    # Signal 1: RRF score (already incorporates both dense and sparse)
    score += article.get("rrf_score", 0) * 10

    # Signal 2: Query term overlap in clean text
    query_terms = [t for t in query_lower.split() if len(t) > 2]
    matches = sum(1 for t in query_terms if t in clean_text)
    score += matches * 0.3

    # Signal 3: Article length — very short articles are often
    # section headers or transitional provisions, not substantive content
    text_len = len(clean_text)
    if text_len > 200:
        score += 0.2
    if text_len > 500:
        score += 0.2

    # Signal 4: Slight boost to constitution and family code articles
    # for questions about fundamental rights — heuristic based on
    # the kinds of questions we expect in the eval set
    code_slug = article.get("code_slug", "")
    if any(kw in query_lower for kw in ["حق", "حقوق", "حرية", "دستور"]):
        if code_slug == "constitution":
            score += 0.3
    if any(kw in query_lower for kw in ["زواج", "طلاق", "نفقة", "حضانة", "ميراث"]):
        if code_slug == "family_code":
            score += 0.3

    return score


class Reranker:

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int = RERANK_TOP_K,
    ) -> list[dict]:
        """
        Score and rerank retrieval candidates.
        Returns top_k articles most likely to answer the query.
        """
        scored = [
            {**c, "rerank_score": score_article_relevance(query, c)}
            for c in candidates
        ]
        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        top = scored[:top_k]

        logger.debug(
            f"Reranked {len(candidates)} → {len(top)} | "
            f"top article: {top[0]['article_id']} "
            f"(score={top[0]['rerank_score']:.3f})"
        )
        return top