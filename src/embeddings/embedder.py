# src/embeddings/embedder.py
from sentence_transformers import SentenceTransformer
from loguru import logger
import numpy as np
from config import (
    EMBEDDING_MODEL,
    EMBEDDING_DIM,
    EMBEDDING_BATCH,
    EMBEDDING_DEVICE,
    EMBEDDING_PREFIX_QUERY,
    EMBEDDING_PREFIX_PASSAGE,
)


class ArabicLegalEmbedder:
    """
    Wrapper around multilingual-e5-large for Arabic legal text.

    Why e5-large specifically:
    - Trained on multilingual MSMARCO which includes Arabic
    - 'passage:' / 'query:' prefix scheme improves retrieval vs symmetric embeddings
    - 1024 dimensions captures legal semantic nuance better than 384-dim models
    - Outperforms Arabic-BERT on retrieval benchmarks despite not being Arabic-specific

    The prefix scheme is CRITICAL for e5 models — omitting it degrades
    retrieval quality significantly. Always use 'passage:' when indexing
    and 'query:' when embedding search queries.
    """

    def __init__(self):
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        self.model = SentenceTransformer(
            EMBEDDING_MODEL,
            device=EMBEDDING_DEVICE,
        )
        self.model.max_seq_length = 512  # legal articles can be long
        logger.info(f"Model loaded — dim={EMBEDDING_DIM}, device={EMBEDDING_DEVICE}")

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """
        Embed article texts for indexing.
        Adds 'passage:' prefix as required by e5 architecture.
        """
        prefixed = [EMBEDDING_PREFIX_PASSAGE + t for t in texts]
        embeddings = self.model.encode(
            prefixed,
            batch_size=EMBEDDING_BATCH,
            show_progress_bar=True,
            normalize_embeddings=True,  # cosine similarity via dot product
            convert_to_numpy=True,
        )
        return embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a user query for retrieval.
        Adds 'query:' prefix as required by e5 architecture.
        """
        prefixed = EMBEDDING_PREFIX_QUERY + query
        embedding = self.model.encode(
            prefixed,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return embedding

    @property
    def dimension(self) -> int:
        return EMBEDDING_DIM