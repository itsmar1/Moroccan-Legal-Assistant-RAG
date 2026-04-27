from dataclasses import dataclass
from loguru import logger
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import Reranker
from src.retrieval.citation_extractor import extract_citations, Citation
from src.generation.llm_client import GeminiClient, GroqClient
from src.generation.prompt_templates import build_legal_qa_prompt
from config import RETRIEVAL_TOP_K, RERANK_TOP_K


@dataclass
class RAGResponse:
    query:        str
    answer:       str
    citations:    list[Citation]
    retrieved:    list[dict]    # all candidates before reranking
    reranked:     list[dict]    # final articles passed to LLM
    model:        str



CODE_KEYWORDS = {
    "penal_code":      ["عقوبة", "يعاقب", "جريمة", "جنحة", "جناية", "السجن", "الحبس",
                        "القانون الجنائي", "سرقة", "قتل", "اغتصاب", "احتيال"],
    "family_code":     ["زواج", "طلاق", "نفقة", "حضانة", "مهر", "خلع", "مدونة الأسرة",
                        "الزوج", "الزوجة", "الميراث", "الأسرة"],
    "labor_code":      ["أجر", "عمل", "شغل", "عامل", "أجير", "فصل", "عطلة", "مدونة الشغل"],
    "commercial_code": ["تجارة", "شركة", "تاجر", "عقد تجاري", "إفلاس", "القانون التجاري"],
    "constitution":    ["دستور", "حقوق", "حريات", "برلمان", "حكومة", "ملك"],
}


def detect_code(query: str) -> str | None:
    """
    Detect which legal code a query most likely targets.
    Returns code_slug or None if ambiguous.
    """
    query_lower = query.lower()
    scores = {}
    for code_slug, keywords in CODE_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in query_lower)
        if score > 0:
            scores[code_slug] = score

    if not scores:
        return None
    best = max(scores, key=lambda k: scores[k])
    # Only filter if signal is unambiguous
    return best if scores[best] >= 2 else None


class MoroccanLegalRAG:
    """
    Full RAG pipeline for Moroccan legal question answering.

    Architecture:
        Query
          ↓
        HybridRetriever  (dense + BM25 → RRF merge)
          ↓
        Reranker         (top-10 → top-3)
          ↓
        CitationExtractor
          ↓
        GeminiClient     (grounded generation)
          ↓
        RAGResponse      (answer + citations)
    """

    def __init__(self, llm_backend: str = "gemini"):
        logger.info("Initializing MoroccanLegalRAG pipeline")
        self.retriever  = HybridRetriever()
        self.reranker   = Reranker()
        if llm_backend == "groq":
            self.llm = GroqClient()
        else:
            self.llm = GeminiClient()

        logger.info(f"Pipeline ready — LLM: {self.llm.model_name}")

    def query(
        self,
        question: str,
        code_slug: str | None = None,
        top_k: int = RETRIEVAL_TOP_K,
    ) -> RAGResponse:
        """
        End-to-end RAG query.

        Args:
            question:  Legal question in Arabic, French, or English
            code_slug: Optional — restrict search to one legal code
            top_k:     Retrieval candidates before reranking
        """
        logger.info(f"Query: {question[:80]}")

        # Auto-detect legal code if not explicitly provided
        if code_slug is None:
            code_slug = detect_code(question)
            if code_slug:
                logger.debug(f"Auto-detected code: {code_slug}")

        # Stage 1: Retrieve
        candidates = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            code_slug=code_slug,
        )

        # Stage 2: Rerank
        reranked = self.reranker.rerank(
            query=question,
            candidates=candidates,
            top_k=RERANK_TOP_K,
        )

        # Stage 3: Extract citations
        citations = extract_citations(reranked)

        # Stage 4: Generate answer
        prompt = build_legal_qa_prompt(
            query=question,
            articles=reranked,
            citations=citations,
        )
        answer = self.llm.generate(prompt)

        logger.info(f"Answer generated ({len(answer)} chars), "
                    f"{len(citations)} citations")

        return RAGResponse(
            query=question,
            answer=answer,
            citations=citations,
            retrieved=candidates,
            reranked=reranked,
            model=self.llm.model_name,
        )