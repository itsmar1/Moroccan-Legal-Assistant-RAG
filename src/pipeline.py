from dataclasses import dataclass
from loguru import logger
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import Reranker
from src.retrieval.citation_extractor import extract_citations, Citation
from src.generation.llm_client import GeminiClient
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

    def __init__(self):
        logger.info("Initializing MoroccanLegalRAG pipeline")
        self.retriever  = HybridRetriever()
        self.reranker   = Reranker()
        self.llm        = GeminiClient()
        logger.info("Pipeline ready")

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