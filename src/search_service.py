from src.embedding_service import EmbeddingService
from src.vector_store import VectorStore
from src.config import DEFAULT_TOP_K


class SearchService:

    def __init__(self, embedding_service, vector_store):

        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def search_products(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        category: str | None = None,
        available_only: bool = False,
        max_price: float | None = None
    ):

        # Convert user query into a vector
        query_embedding = (
            self.embedding_service.generate_embedding(query)
        )

        # Prepare metadata filters
        conditions = []

        if category:
            conditions.append({
                "category": category
            })

        if available_only:
            conditions.append({
                "available": True
            })

        if max_price is not None:
            conditions.append({
                "price": {"$lte": max_price}
            })

        # Build ChromaDB where filter
        where = None

        if len(conditions) == 1:
            where = conditions[0]

        elif len(conditions) > 1:
            where = {
                "$and": conditions
            }

        # Search ChromaDB
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            where=where
        )

        # Format search results
        products = []

        for i in range(len(results["ids"][0])):

            products.append({
                "id": results["ids"][0][i],
                "document": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            })

        return products