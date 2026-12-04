import os
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Database directory
DATABASE_PATH = os.getenv("DATABASE_PATH", str(BASE_DIR / "database"))

# Dataset path
PRODUCTS_PATH = Path(os.getenv("PRODUCTS_PATH", str(BASE_DIR / "data" / "products.json")))

# ChromaDB collection
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "coffee_products")

# HNSW index configuration (defaults match existing coffee_products collection)
HNSW_SPACE = os.getenv("HNSW_SPACE", "cosine")
HNSW_MAX_NEIGHBORS = int(os.getenv("HNSW_MAX_NEIGHBORS", "32"))
HNSW_EF_CONSTRUCTION = int(os.getenv("HNSW_EF_CONSTRUCTION", "200"))
HNSW_EF_SEARCH = int(os.getenv("HNSW_EF_SEARCH", "100"))

# Embedding model
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/all-MiniLM-L6-v2",
)
EMBEDDING_MODEL_VERSION = os.getenv("EMBEDDING_MODEL_VERSION", "v1")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE") or None
EMBEDDING_MAX_SEQ_LENGTH = (
    int(os.getenv("EMBEDDING_MAX_SEQ_LENGTH"))
    if os.getenv("EMBEDDING_MAX_SEQ_LENGTH")
    else None
)
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
EMBEDDING_LOCAL_FILES_ONLY = os.getenv("HF_HUB_OFFLINE", "0") == "1"

# Cross-encoder reranking model (kept separate from retrieval embedding model)
RERANKER_MODEL_NAME = os.getenv(
    "RERANKER_MODEL_NAME",
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
)
RERANKER_ENABLED = os.getenv("RERANKER_ENABLED", "true").lower() == "true"
RERANKER_DEVICE = os.getenv("RERANKER_DEVICE") or None
RERANKER_BATCH_SIZE = int(os.getenv("RERANKER_BATCH_SIZE", "32"))
RERANKER_LOCAL_FILES_ONLY = os.getenv("HF_HUB_OFFLINE", "0") == "1"

# Number of search results
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "5"))
MAX_TOP_K = int(os.getenv("MAX_TOP_K", "50"))
DEFAULT_RERANK_CANDIDATES = int(os.getenv("DEFAULT_RERANK_CANDIDATES", "10"))

# Default cosine distance threshold (calibrated in Stage 1 evaluation)
DEFAULT_MAX_DISTANCE = float(os.getenv("DEFAULT_MAX_DISTANCE", "0.80"))

# Logging level
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
