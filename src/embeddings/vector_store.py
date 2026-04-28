from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    PayloadSchemaType
)
from loguru import logger
from tqdm import tqdm
import uuid
import time
import json
from config import (
    QDRANT_URL,
    QDRANT_API_KEY,
    QDRANT_COLLECTION,
    EMBEDDING_DIM,
    EMBEDDING_BATCH,
)


class LegalVectorStore:

    def __init__(self):
        self.client = QdrantClient(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
            timeout=60,  # increase from default 5s to 60s
        )
        logger.info(f"Connected to Qdrant at {QDRANT_URL}")

    def create_collection(self, recreate: bool = False) -> None:
        """
        Create the Qdrant collection. Using cosine distance with
        normalized vectors — equivalent to dot product, slightly faster.
        """
        exists = any(
            c.name == QDRANT_COLLECTION
            for c in self.client.get_collections().collections
        )

        if exists and not recreate:
            logger.info(f"Collection '{QDRANT_COLLECTION}' already exists — skipping creation")
            return

        if exists and recreate:
            self.client.delete_collection(QDRANT_COLLECTION)
            logger.info(f"Deleted existing collection '{QDRANT_COLLECTION}'")

        self.client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(
                size=EMBEDDING_DIM,
                distance=Distance.COSINE,
            ),
        )

        # Create payload indexes — required by Qdrant cloud for filtered search
        self.client.create_payload_index(
            collection_name=QDRANT_COLLECTION,
            field_name="article_id",
            field_schema=PayloadSchemaType.KEYWORD,
        )
        self.client.create_payload_index(
            collection_name=QDRANT_COLLECTION,
            field_name="code_slug",
            field_schema=PayloadSchemaType.KEYWORD,
        )

        logger.info(f"Created collection '{QDRANT_COLLECTION}' (dim={EMBEDDING_DIM})")

    def index_articles(
        self,
        articles: list[dict],
        embeddings,  # np.ndarray shape (N, EMBEDDING_DIM)
    ) -> None:
        """
        Upload articles + their embeddings to Qdrant in batches.
        Each point stores the full article metadata as payload —
        this means we never need a separate database lookup at query time.
        """
        logger.info(f"Indexing {len(articles)} articles into Qdrant")

        points = []
        for i, (article, embedding) in enumerate(zip(articles, embeddings)):
            point = PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding.tolist(),
                payload={
                    "article_id":         article["article_id"],
                    "article_number":     article["article_number"],
                    "article_number_int": article["article_number_int"],
                    "code_name":          article["code_name"],
                    "code_slug":          article["code_slug"],
                    "raw_text":           article["raw_text"],
                    "clean_text":         article["clean_text"],
                    "chapter":            article.get("chapter", ""),
                },
            )
            points.append(point)

            # Upload in batches
            if len(points) == 32:   # was EMBEDDING_BATCH (64) — smaller batches for cloud
                self._upsert_with_retry(points)
                points = []
                time.sleep(0.1)  # small pause between batches

        # Upload remaining
        if points:
            self._upsert_with_retry(points)

        logger.info("Indexing complete")


    def _upsert_with_retry(self, points: list, max_retries: int = 3) -> None:
        """Upsert with exponential backoff for cloud connections."""
        for attempt in range(max_retries):
            try:
                self.client.upsert(
                    collection_name=QDRANT_COLLECTION,
                    points=points,
                )
                return
            except Exception as e:
                if attempt == max_retries - 1:
                    raise
                wait = 2 ** attempt
                logger.warning(f"Upsert failed (attempt {attempt + 1}/{max_retries}), retrying in {wait}s: {e}")
                time.sleep(wait)


    def search(
        self,
        query_vector,
        top_k: int = 10,
        code_slug: str | None = None,
    ) -> list[dict]:
        """
        Dense vector search with optional filter by legal code.
        Returns list of article payloads with scores.
        """
        search_filter = None
        if code_slug:
            search_filter = Filter(
                must=[FieldCondition(
                    key="code_slug",
                    match=MatchValue(value=code_slug),
                )]
            )

        results = self.client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=query_vector.tolist(),
            limit=top_k,
            query_filter=search_filter,
            with_payload=True,
        )

        return [
            {**r.payload, "score": r.score}
            for r in results.points
        ]

    def get_by_article_id(self, article_id: str) -> dict | None:
        """Fetch a specific article by its ID — used for citation verification."""
        results = self.client.scroll(
            collection_name=QDRANT_COLLECTION,
            scroll_filter=Filter(
                must=[FieldCondition(
                    key="article_id",
                    match=MatchValue(value=article_id),
                )]
            ),
            limit=1,
            with_payload=True,
        )
        hits = results[0]
        return hits[0].payload if hits else None

    def collection_info(self) -> dict:
        info = self.client.get_collection(QDRANT_COLLECTION)
        return {
            "points_count": info.points_count,
            "status": info.status,
        }