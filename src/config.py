from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Database directory
DATABASE_PATH = str(BASE_DIR / "database")

# Dataset path
PRODUCTS_PATH = BASE_DIR / "data" / "products.json"

# ChromaDB collection
COLLECTION_NAME = "coffee_products"

# Embedding model
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Number of search results
DEFAULT_TOP_K = 5