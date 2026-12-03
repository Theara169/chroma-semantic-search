import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PRODUCTS_PATH
from src.embedding_service import EmbeddingService
from src.ingestion_service import IngestionService, load_products_from_json
from src.vector_store import VectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest products into ChromaDB incrementally.")
    parser.add_argument(
        "--path",
        type=Path,
        default=PRODUCTS_PATH,
        help="Path to products JSON file.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Batch size for embedding generation and ChromaDB writes.",
    )
    parser.add_argument(
        "--delete-missing",
        action="store_true",
        help="Delete products in ChromaDB that are missing from the JSON file.",
    )
    args = parser.parse_args()

    embedding_service = EmbeddingService()
    vector_store = VectorStore()
    ingestion_service = IngestionService(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    products = load_products_from_json(args.path)
    summary = ingestion_service.ingest_products(
        products=products,
        batch_size=args.batch_size,
        delete_missing=args.delete_missing,
    )

    print("\nIngestion Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"  collection_count: {vector_store.count()}")


if __name__ == "__main__":
    main()
