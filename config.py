import os
from pathlib import Path
from dotenv import load_dotenv


load_dotenv()


ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EVAL_DIR    = DATA_DIR / "eval"
METADATA_DIR  = DATA_DIR / "metadata"
BM25_PATH     = METADATA_DIR / "bm25_index.pkl"


# Embedding model
# multilingual-e5-large: 560M params, 1024-dim vectors, strong Arabic performance
# Alternatives tried: arabic-bert (weaker on legal), paraphrase-multilingual (lower dim)
EMBEDDING_MODEL   = "intfloat/multilingual-e5-large"
EMBEDDING_DIM     = 1024
EMBEDDING_BATCH   = 32          # reduce to 16 if you get OOM errors
EMBEDDING_DEVICE  = "cpu"       # change to "cuda" if you have a GPU
EMBEDDING_PREFIX_QUERY = "query: "      # required by e5 models
EMBEDDING_PREFIX_PASSAGE = "passage: " # required by e5 models

# Qdrant
QDRANT_URL        = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY    = os.getenv("QDRANT_API_KEY", None)
QDRANT_COLLECTION = "moroccan_legal"

# LLM
GEMINI_API_KEY    = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY      = os.getenv("GROQ_API_KEY")
OLLAMA_BASE_URL   = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL      = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")   # best Arabic support in Ollama ecosystem

# Retrieval
RETRIEVAL_TOP_K        = 15   # was 10 — gives RRF more candidates to work with
RERANK_TOP_K           = 3    # articles passed to LLM after reranking

# Legal codes registry
LEGAL_CODES = {
    "constitution":    "الدستور",
    "labor_code":      "مدونة الشغل",
    "family_code":     "مدونة الأسرة",
    "penal_code":      "القانون الجنائي",
    "commercial_code": "القانون التجاري",
}

