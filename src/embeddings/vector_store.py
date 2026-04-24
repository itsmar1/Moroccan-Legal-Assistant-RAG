from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)
from loguru import logger
from tqdm import tqdm
import uuid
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
            if len(points) == EMBEDDING_BATCH:
                self.client.upsert(
                    collection_name=QDRANT_COLLECTION,
                    points=points,
                )
                points = []

        # Upload remaining
        if points:
            self.client.upsert(
                collection_name=QDRANT_COLLECTION,
                points=points,
            )

        logger.info("Indexing complete")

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