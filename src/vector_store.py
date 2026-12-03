import chromadb

from src.config import DATABASE_PATH, COLLECTION_NAME


class VectorStore:

    def __init__(self):

        # Create persistent ChromaDB client
        self.client = chromadb.PersistentClient(
            path=DATABASE_PATH
        )

        # Create or retrieve collection
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            configuration={
                "hnsw": {
                    "space": "cosine",
                    "ef_construction": 200,
                    "max_neighbors": 32
                }
            }
        )

        print("Connected to ChromaDB.")
        print("Collection:", self.collection.name)

    def insert_products(
        self,
        products: list[dict],
        embeddings: list[list[float]]
    ):

        ids = [
            product["id"]
            for product in products
        ]

        documents = [
            f"Product: {product['name']}. "
            f"Description: {product['description']}"
            for product in products
        ]

        metadatas = [
            {
                "name": product["name"],
                "price": product["price"],
                "category": product["category"],
                "available": product["available"]
            }
            for product in products
        ]

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(f"Stored {len(products)} products.")

    def upsert_records(
        self,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict]
    ) -> None:
        """Upsert precomputed product records into ChromaDB."""
        if not ids:
            return

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

    def update_metadata(
        self,
        ids: list[str],
        metadatas: list[dict]
    ) -> None:
        """Update only metadata for existing records without modifying embeddings."""
        if not ids:
            return

        self.collection.update(
            ids=ids,
            metadatas=metadatas
        )

    def get_all_products(self) -> dict:
        """Fetch all stored product IDs, documents, and metadata."""
        return self.collection.get(
            include=["documents", "metadatas"]
        )

    def delete_products(self, product_ids: list[str]) -> None:
        """Delete multiple products by ID."""
        if not product_ids:
            return

        self.collection.delete(
            ids=product_ids
        )

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where: dict | None = None
    ):

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where
        )

        return results

    def get_product(self, product_id: str):

        return self.collection.get(
            ids=[product_id]
        )

    def delete_product(self, product_id: str):

        self.collection.delete(
            ids=[product_id]
        )

        print("Product deleted:", product_id)

    def count(self):

        return self.collection.count()