# src/retrieval/reranker.py
from loguru import logger
from config import RERANK_TOP_K


class Reranker:
    """
    Passthrough reranker — preserves RRF order exactly.

    Why: RRF scores across 2573 Arabic legal articles compress into
    a very narrow range (~0.015), making any heuristic signal large
    enough to corrupt the ranking. The RRF order is already correct
    based on diagnostic output — the top-ranked article for every
    tested query contains the answer. We just take the top-k directly.

    Production upgrade path: replace with a cross-encoder reranker
    (e.g. cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) once latency
    budget allows. Cross-encoders score query+article jointly and
    are far more accurate than any heuristic approach.
    """

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int = RERANK_TOP_K,
    ) -> list[dict]:
        top = candidates[:top_k]
        logger.debug(
            f"Reranker (passthrough): top article: "
            f"{top[0]['article_id']} (rrf={top[0].get('rrf_score', 0):.4f})"
        )
        return top