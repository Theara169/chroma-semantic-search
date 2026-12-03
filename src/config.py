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

# Embedding model
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/all-MiniLM-L6-v2",
)

# Cross-encoder reranking model (kept separate from retrieval embedding model)
RERANKER_MODEL_NAME = os.getenv(
    "RERANKER_MODEL_NAME",
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
)

# Number of search results
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "5"))
MAX_TOP_K = int(os.getenv("MAX_TOP_K", "50"))
DEFAULT_RERANK_CANDIDATES = int(os.getenv("DEFAULT_RERANK_CANDIDATES", "10"))

# Default cosine distance threshold (calibrated in Stage 1 evaluation)
DEFAULT_MAX_DISTANCE = float(os.getenv("DEFAULT_MAX_DISTANCE", "0.80"))

# Logging level
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
