
from src.embedding_service import EmbeddingService
from src.ingestion_service import IngestionService, load_products_from_json
from src.vector_store import VectorStore
from src.search_service import SearchService


def display_results(results):
    """Display semantic search results."""

    if not results:
        print("\nSorry, no products were returned.")
        return

    print(f"\nFound {len(results)} product(s).")

    for product in results:

        metadata = product["metadata"]

        print("\n" + "=" * 45)
        print(f"RESULT #{product['rank']}")

        print("Product:", metadata["name"])
        print("Price:", metadata["price"])
        print("Category:", metadata["category"])
        print("Available:", metadata["available"])

        print(
            "Cosine Distance:",
            round(product["distance"], 4)
        )

        print(
            "Cosine Similarity:",
            round(product["similarity"], 4)
        )


def main():

    # 1. Initialize embedding model
    embedding_service = EmbeddingService()

    # 2. Connect to ChromaDB
    vector_store = VectorStore()

    # 3. Sync products incrementally (skips unchanged embeddings)
    products = load_products_from_json()
    ingestion_service = IngestionService(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )
    summary = ingestion_service.ingest_products(products)
    print("\nIngestion summary:", summary)
    print("Total products in database:", vector_store.count())

    # 4. Initialize search service
    search_service = SearchService(
        embedding_service=embedding_service,
        vector_store=vector_store
    )

    # 5. Test different search queries
    test_queries = [
        "I want a cold coffee with milk",
        "I want to buy a laptop",
        "I want something refreshing"
    ]

    # 6. Execute each search
    for query in test_queries:

        print("\n\n")
        print("#" * 55)
        print("SEARCH QUERY:", query)
        print("#" * 55)

        results = search_service.search_products(
            query=query,
            top_k=5,
            max_distance=0.80
        )

        display_results(results)


if __name__ == "__main__":
    main()
