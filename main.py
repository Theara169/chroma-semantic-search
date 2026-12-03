import json

from src.config import PRODUCTS_PATH
from src.embedding_service import EmbeddingService
from src.vector_store import VectorStore
from src.search_service import SearchService


def load_products():

    with open(PRODUCTS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def main():

    # 1. Initialize embedding service
    embedding_service = EmbeddingService()

    # 2. Initialize vector database
    vector_store = VectorStore()

    # 3. Load product dataset
    products = load_products()

    # 4. Prepare product documents
    documents = [
        f"Product: {product['name']}. "
        f"Description: {product['description']}"
        for product in products
    ]

    # 5. Generate product embeddings
    embeddings = embedding_service.generate_embeddings(
        documents
    )

    # 6. Store products in ChromaDB
    vector_store.insert_products(
        products=products,
        embeddings=embeddings
    )

    print("Total products:", vector_store.count())

    # 7. Initialize search service
    search_service = SearchService(
        embedding_service,
        vector_store
    )

    # 8. Search products
    query = "I want a cold coffee with milk"

    results = search_service.search_products(
        query=query,
        top_k=5,
        available_only=True,
        max_price=4.00
    )

    # 9. Display results
    print("\nSearch query:", query)
    print("\nSearch results:")

    for product in results:

        metadata = product["metadata"]

        print("\nProduct:", metadata["name"])
        print("Price:", metadata["price"])
        print("Category:", metadata["category"])
        print("Available:", metadata["available"])
        print("Distance:", product["distance"])


if __name__ == "__main__":
    main()