import re

import chromadb

from src.config import (
    COLLECTION_NAME,
    DATABASE_PATH,
    HNSW_EF_CONSTRUCTION,
    HNSW_EF_SEARCH,
    HNSW_MAX_NEIGHBORS,
    HNSW_SPACE,
)

VALID_HNSW_SPACES = {"cosine", "l2", "ip"}
TENANT_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def validate_tenant_id(tenant_id: str) -> str:
    """Validate tenant_id to prevent empty values or collection-name injection."""
    if not isinstance(tenant_id, str) or not TENANT_ID_PATTERN.match(tenant_id):
        raise ValueError(
            "Invalid tenant_id. Must be 1-64 characters matching [a-zA-Z0-9_-]."
        )
    return tenant_id


def resolve_collection_name(base_name: str, tenant_id: str | None = None) -> str:
    """Resolve an isolated ChromaDB collection name for a tenant."""
    if tenant_id is None:
        return base_name
    safe_tenant = validate_tenant_id(tenant_id)
    return f"{base_name}__{safe_tenant}"


class VectorStore:

    def __init__(
        self,
        path: str | None = None,
        collection_name: str = COLLECTION_NAME,
        tenant_id: str | None = None,
        space: str = HNSW_SPACE,
        max_neighbors: int = HNSW_MAX_NEIGHBORS,
        ef_construction: int = HNSW_EF_CONSTRUCTION,
        ef_search: int = HNSW_EF_SEARCH,
        client: chromadb.ClientAPI | None = None,
    ):
        if space not in VALID_HNSW_SPACES:
            raise ValueError(f"Unsupported HNSW space '{space}'. Must be one of {VALID_HNSW_SPACES}.")
        if max_neighbors < 2:
            raise ValueError("max_neighbors must be >= 2.")
        if ef_construction < 1 or ef_search < 1:
            raise ValueError("ef_construction and ef_search must be >= 1.")

        self.tenant_id = validate_tenant_id(tenant_id) if tenant_id is not None else None
        resolved_name = resolve_collection_name(collection_name, self.tenant_id)
        db_path = path if path is not None else DATABASE_PATH

        # Reuse shared client if provided, otherwise create persistent ChromaDB client
        self.client = client if client is not None else chromadb.PersistentClient(
            path=db_path
        )

        # Create or retrieve isolated collection
        self.collection = self.client.get_or_create_collection(
            name=resolved_name,
            configuration={
                "hnsw": {
                    "space": space,
                    "ef_construction": ef_construction,
                    "ef_search": ef_search,
                    "max_neighbors": max_neighbors,
                }
            }
        )

        print("Connected to ChromaDB.")
        print("Collection:", self.collection.name)

    def get_index_config(self) -> dict:
        """Return the active HNSW index configuration for this collection."""
        config_json = getattr(self.collection, "configuration_json", None) or {}
        return dict(config_json.get("hnsw", {}))

    def update_ef_search(self, ef_search: int) -> dict:
        """Update HNSW ef_search at runtime without rebuilding the index."""
        if ef_search < 1:
            raise ValueError("ef_search must be >= 1.")
        self.collection.modify(
            configuration={"hnsw": {"ef_search": ef_search}}
        )
        return self.get_index_config()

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


class TenantVectorStoreManager:
    """Manages isolated per-tenant VectorStore instances over a shared ChromaDB client."""

    def __init__(
        self,
        path: str | None = None,
        base_collection_name: str = COLLECTION_NAME,
        space: str = HNSW_SPACE,
        max_neighbors: int = HNSW_MAX_NEIGHBORS,
        ef_construction: int = HNSW_EF_CONSTRUCTION,
        ef_search: int = HNSW_EF_SEARCH,
    ):
        db_path = path if path is not None else DATABASE_PATH
        self.client = chromadb.PersistentClient(path=db_path)
        self.base_collection_name = base_collection_name
        self.space = space
        self.max_neighbors = max_neighbors
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self._stores: dict[str, VectorStore] = {}

    def get_store(self, tenant_id: str) -> VectorStore:
        """Return an isolated VectorStore for the given validated tenant_id."""
        safe_tenant = validate_tenant_id(tenant_id)
        if safe_tenant not in self._stores:
            self._stores[safe_tenant] = VectorStore(
                collection_name=self.base_collection_name,
                tenant_id=safe_tenant,
                space=self.space,
                max_neighbors=self.max_neighbors,
                ef_construction=self.ef_construction,
                ef_search=self.ef_search,
                client=self.client,
            )
        return self._stores[safe_tenant]