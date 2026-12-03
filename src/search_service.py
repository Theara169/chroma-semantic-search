
from src.embedding_service import EmbeddingService
from src.vector_store import VectorStore
from src.config import DEFAULT_TOP_K


class SearchService:

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore
    ):
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def search_products(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        category: str | None = None,
        available_only: bool = False,
        max_price: float | None = None,
        max_distance: float | None = None
    ):

        # 1. Validate the search query
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        print("\nGenerating query embedding...")

        # 2. Convert user query into an embedding
        query_embedding = self.embedding_service.generate_embedding(
            query.strip()
        )

        # 3. Build metadata filter conditions
        conditions = []

        if category:
            conditions.append({"category": category})

        if available_only:
            conditions.append({"available": True})

        if max_price is not None:
            conditions.append({
                "price": {"$lte": max_price}
            })

        # 4. Combine metadata filters
        where = None

        if len(conditions) == 1:
            where = conditions[0]

        elif len(conditions) > 1:
            where = {"$and": conditions}

        # 5. Search similar vectors in ChromaDB
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            where=where
        )

        products = []

        returned_ids = results["ids"][0]

        print("\n========== SEARCH DEBUG ==========")
        print("Query:", query)
        print("Requested top K:", top_k)
        print("Returned products:", len(returned_ids))

        # 6. Inspect every returned result
        for i in range(len(returned_ids)):

            product_id = results["ids"][0][i]
            document = results["documents"][0][i]
            metadata = results["metadatas"][0][i]
            distance = results["distances"][0][i]

            # Convert cosine distance into cosine similarity
            similarity = 1 - distance

            print("\n----------------------------------")
            print("Product ID:", product_id)
            print("Product Name:", metadata["name"])
            print("Description:", document)
            print(f"Cosine Distance: {distance:.4f}")
            print(f"Cosine Similarity: {similarity:.4f}")

            # 7. Apply threshold only if one is provided
            if max_distance is not None and distance > max_distance:
                print("Decision: REJECTED")
                continue

            print("Decision: ACCEPTED")

            # 8. Add accepted products
            products.append({
                "id": product_id,
                "document": document,
                "metadata": metadata,
                "distance": distance,
                "similarity": similarity
            })

        print("\n========== SEARCH SUMMARY ==========")
        print("Accepted products:", len(products))
        print("====================================")

        return products
