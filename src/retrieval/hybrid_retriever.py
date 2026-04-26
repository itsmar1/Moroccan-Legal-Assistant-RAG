from pathlib import Path
from loguru import logger
from src.embeddings.embedder import ArabicLegalEmbedder
from src.embeddings.vector_store import LegalVectorStore
from src.embeddings.sparse_retriever import BM25Retriever
from config import RETRIEVAL_TOP_K


def reciprocal_rank_fusion(
    dense_results: list[dict],
    sparse_results: list[tuple[str, float]],
    k: int = 60,
) -> list[dict]:
    """
    Merge dense and sparse ranked lists using Reciprocal Rank Fusion.

    RRF score = sum(1 / (k + rank)) across all lists.
    k=60 is the standard default from the original RRF paper.

    Why RRF over score normalization:
    - BM25 and cosine scores are not on the same scale
    - RRF only uses rank position, making it scale-invariant
    - Empirically robust across domains without tuning
    """
    scores: dict[str, float] = {}

    # Dense ranking
    for rank, result in enumerate(dense_results):
        article_id = result["article_id"]
        scores[article_id] = scores.get(article_id, 0) + 1 / (k + rank + 1)

    # Sparse ranking
    for rank, (article_id, _) in enumerate(sparse_results):
        scores[article_id] = scores.get(article_id, 0) + 1 / (k + rank + 1)

    # Build merged result list, preserving full article payload from dense results
    dense_by_id = {r["article_id"]: r for r in dense_results}

    merged = []
    for article_id, rrf_score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        if article_id in dense_by_id:
            result = {**dense_by_id[article_id], "rrf_score": rrf_score}
        else:
            # Article only found by BM25 — fetch from vector store
            result = {"article_id": article_id, "rrf_score": rrf_score}
        merged.append(result)

    return merged


# Domain-specific query expansions for common legal concepts.
# These map natural-language question terms to the specific Arabic
# legal vocabulary used in Moroccan codes.
LEGAL_QUERY_EXPANSIONS = {
    "السرقة البسيطة":  "سارق اختلس يعاقب بالحبس سنه خمس سنوات سرقه",
    "السرقة":          "سارق اختلس يعاقب بالحبس سرقه السارق",
    "الزواج":          "الزواج الزوجيه عقد الزواج اهليه",
    "الطلاق":          "الطلاق التطليق الخلع فراق",
    "الحد الأدنى للأجر": "الحد الادنى للاجر SMIG اجر",
    "عقوبة":           "يعاقب العقوبه الحبس السجن الغرامه",
    "الإرث":           "الارث التركه الوارث الميراث",
    "النفقة":          "النفقه النفقه الزوجيه نفقه الاطفال",
}


def expand_query(query: str) -> str:
    """
    Expand query with domain-specific legal vocabulary.
    Appended terms improve BM25 recall for legal concepts that are
    phrased differently in questions vs. in legal article text.
    """
    expanded = query
    for term, expansion in LEGAL_QUERY_EXPANSIONS.items():
        if term in query:
            expanded = f"{query} {expansion}"
            logger.debug(f"Query expanded: '{term}' → added '{expansion}'")
            break
    return expanded


class HybridRetriever:

    def __init__(self):
        self.embedder = ArabicLegalEmbedder()
        self.store    = LegalVectorStore()
        self.bm25     = BM25Retriever()
        self.bm25.load(Path("data/metadata/bm25_index.pkl"))
        logger.info("HybridRetriever ready")

    def retrieve(
        self,
        query: str,
        top_k: int = RETRIEVAL_TOP_K,
        code_slug: str | None = None,
    ) -> list[dict]:
        # Expand query for better BM25 recall on legal vocabulary
        expanded_query = expand_query(query)

        # Dense retrieval uses original query (embedding handles semantics)
        query_vector = self.embedder.embed_query(query)
        dense_results = self.store.search(
            query_vector,
            top_k=top_k,
            code_slug=code_slug,
        )

        # BM25 uses expanded query (benefits from explicit legal terms)
        sparse_results = self.bm25.search(expanded_query, top_k=top_k)

        # Merge with RRF
        merged = reciprocal_rank_fusion(dense_results, sparse_results)

        # Fetch full payloads for BM25-only results
        final = []
        for result in merged[:top_k]:
            if "raw_text" not in result:
                payload = self.store.get_by_article_id(result["article_id"])
                if payload:
                    result = {**payload, "rrf_score": result["rrf_score"]}
            final.append(result)

        logger.debug(f"Retrieved {len(final)} candidates for: {query[:60]}")
        return final