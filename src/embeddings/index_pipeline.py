import json
from pathlib import Path
from loguru import logger
from config import PROCESSED_DIR, LEGAL_CODES
from src.embeddings.embedder import ArabicLegalEmbedder
from src.embeddings.vector_store import LegalVectorStore
from src.embeddings.sparse_retriever import BM25Retriever


def load_all_articles(processed_dir: Path) -> list[dict]:
    """Load all JSONL files from the processed directory."""
    articles = []
    for code_slug in LEGAL_CODES:
        path = processed_dir / f"{code_slug}_articles.jsonl"
        if not path.exists():
            logger.warning(f"Missing: {path}")
            continue
        code_articles = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        articles.extend(code_articles)
        logger.info(f"Loaded {len(code_articles)} articles from {code_slug}")
    logger.info(f"Total articles loaded: {len(articles)}")
    return articles


def run_indexing(
    processed_dir: Path = PROCESSED_DIR,
    bm25_path: Path = Path("data/metadata/bm25_index.pkl"),
    recreate_collection: bool = False,
) -> dict:
    """
    Full indexing pipeline:
    1. Load all processed articles
    2. Embed with multilingual-e5-large
    3. Index into Qdrant
    4. Build and save BM25 index
    """
    # Load
    articles = load_all_articles(processed_dir)
    if not articles:
        raise RuntimeError("No articles found — run ingestion pipeline first")

    # Embed
    embedder = ArabicLegalEmbedder()
    texts = [a["clean_text"] for a in articles]
    logger.info(f"Embedding {len(texts)} articles — this will take a few minutes on CPU")
    embeddings = embedder.embed_passages(texts)
    logger.info(f"Embeddings shape: {embeddings.shape}")

    # Index into Qdrant
    store = LegalVectorStore()
    store.create_collection(recreate=recreate_collection)
    store.index_articles(articles, embeddings)

    # Build BM25
    bm25 = BM25Retriever()
    bm25.build(articles)
    bm25.save(bm25_path)

    # Verify
    info = store.collection_info()
    logger.info(f"Qdrant collection: {info}")

    return {
        "articles_indexed": len(articles),
        "embedding_dim": embeddings.shape[1],
        "qdrant_points": info["points_count"],
        "bm25_saved": str(bm25_path),
    }


def run_indexing_from_cache(
    cache_path: Path = Path("data/metadata/legal_embeddings.pkl"),
    bm25_path:  Path = Path("data/metadata/bm25_index.pkl"),
    recreate_collection: bool = True,
) -> dict:
    """
    Load pre-computed embeddings from Kaggle and index into local Qdrant.
    Skips the embedding step entirely — just uploads vectors to Qdrant.
    """
    import pickle

    # Load cache
    with open(cache_path, "rb") as f:
        cache = pickle.load(f)

    articles   = cache["articles"]
    embeddings = cache["embeddings"]
    logger.info(f"Loaded {len(articles)} articles and embeddings {embeddings.shape} from cache")

    # Index into Qdrant
    store = LegalVectorStore()
    store.create_collection(recreate=recreate_collection)
    store.index_articles(articles, embeddings)

    info = store.collection_info()
    logger.info(f"Qdrant: {info}")

    return {
        "articles_indexed": len(articles),
        "embedding_dim":    embeddings.shape[1],
        "qdrant_points":    info["points_count"],
        "bm25_ready":       bm25_path.exists(),
    }


if __name__ == "__main__":
    import sys
    if "--from-cache" in sys.argv:
        result = run_indexing_from_cache()
    else:
        result = run_indexing(recreate_collection=True)
    for k, v in result.items():
        print(f"{k}: {v}")

