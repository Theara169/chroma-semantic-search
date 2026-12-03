
import json

from src.config import PRODUCTS_PATH
from src.embedding_service import EmbeddingService
from src.vector_store import VectorStore
from src.search_service import SearchService


def load_products():
    """Load products from the JSON file."""

    with open(PRODUCTS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def display_results(results):
    """Display semantic search results."""

    if not results:
        print("\nSorry, no products were returned.")
        return

    print(f"\nFound {len(results)} product(s).")

    for index, product in enumerate(results, start=1):

        metadata = product["metadata"]

        print("\n" + "=" * 45)
        print(f"RESULT #{index}")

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

    # 3. Load products
    products = load_products()

    # 4. Generate product embeddings
    documents = [
        f"Product: {product['name']}. "
        f"Description: {product['description']}"
        for product in products
    ]

    embeddings = embedding_service.generate_embeddings(documents)

    # 5. Insert or update products in ChromaDB
    vector_store.insert_products(
        products=products,
        embeddings=embeddings
    )

    print("\nTotal products in database:", vector_store.count())

    # 6. Initialize search service
    search_service = SearchService(
        embedding_service=embedding_service,
        vector_store=vector_store
    )

    # 7. Test different search queries
    test_queries = [
        "I want a cold coffee with milk",
        "I want to buy a laptop",
        "I want something refreshing"
    ]

    # 8. Execute each search
    for query in test_queries:

        print("\n\n")
        print("#" * 55)
        print("SEARCH QUERY:", query)
        print("#" * 55)

        results = search_service.search_products(
            query=query,
            top_k=5,

            # Disable threshold temporarily
            max_distance=None
        )

        display_results(results)


if __name__ == "__main__":
    main()
