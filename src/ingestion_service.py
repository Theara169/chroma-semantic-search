import hashlib
import json
import logging
import threading
from pathlib import Path
from typing import Any

from src.config import EMBEDDING_MODEL_NAME, EMBEDDING_MODEL_VERSION, PRODUCTS_PATH
from src.embedding_service import EmbeddingService
from src.vector_store import VectorStore

logger = logging.getLogger(__name__)

REQUIRED_PRODUCT_FIELDS = ("id", "name", "description", "price", "category", "available")


def build_searchable_text(product: dict[str, Any]) -> str:
    """Build the canonical text representation embedded for semantic search."""
    return f"Product: {product['name']}. Description: {product['description']}"


def compute_content_hash(text: str) -> str:
    """Compute a deterministic SHA-256 hash for searchable product text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_product_metadata(
    product: dict[str, Any],
    content_hash: str,
    embedding_model: str = EMBEDDING_MODEL_NAME,
    embedding_version: str = EMBEDDING_MODEL_VERSION,
    tenant_id: str | None = None,
) -> dict[str, Any]:
    """Build ChromaDB-compatible metadata while preserving existing fields."""
    metadata: dict[str, Any] = {
        "name": str(product["name"]),
        "price": float(product["price"]),
        "category": str(product["category"]),
        "available": bool(product["available"]),
        "content_hash": content_hash,
        "embedding_model": embedding_model,
        "embedding_version": embedding_version,
    }
    if tenant_id is not None:
        metadata["tenant_id"] = tenant_id
    return metadata


def validate_products(products: list[dict[str, Any]]) -> None:
    """Validate product records and ensure product IDs are unique."""
    seen_ids: set[str] = set()

    for index, product in enumerate(products):
        if not isinstance(product, dict):
            raise ValueError(f"Product at index {index} must be a dictionary.")

        missing = [field for field in REQUIRED_PRODUCT_FIELDS if field not in product]
        if missing:
            raise ValueError(
                f"Product at index {index} is missing required fields: {missing}"
            )

        product_id = product["id"]
        if not isinstance(product_id, str) or not product_id.strip():
            raise ValueError(f"Product at index {index} must have a non-empty string id.")

        if product_id in seen_ids:
            raise ValueError(f"Duplicate product ID detected: '{product_id}'.")
        seen_ids.add(product_id)


def load_products_from_json(path: Path | str = PRODUCTS_PATH) -> list[dict[str, Any]]:
    """Load product records from a JSON file."""
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Products JSON must contain a list of product objects.")
    return data


class IngestionService:
    """Manages incremental, repeatable product ingestion into ChromaDB."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
    ):
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self._ingest_lock = threading.Lock()

    def ingest_products(
        self,
        products: list[dict[str, Any]],
        batch_size: int = 100,
        delete_missing: bool = False,
    ) -> dict[str, int]:
        """Ingest products incrementally using content hashes to avoid redundant embedding."""
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        validate_products(products)

        with self._ingest_lock:
            return self._ingest_products_locked(
                products=products,
                batch_size=batch_size,
                delete_missing=delete_missing,
            )

    def _ingest_products_locked(
        self,
        products: list[dict[str, Any]],
        batch_size: int,
        delete_missing: bool,
    ) -> dict[str, int]:

        existing = self.vector_store.get_all_products()
        existing_ids: list[str] = existing.get("ids", [])
        existing_docs: list[str] = existing.get("documents", [])
        existing_metas: list[dict[str, Any]] = existing.get("metadatas", [])

        existing_by_id: dict[str, tuple[str | None, dict[str, Any]]] = {
            pid: (
                existing_docs[i] if i < len(existing_docs) else None,
                (existing_metas[i] or {}) if i < len(existing_metas) else {},
            )
            for i, pid in enumerate(existing_ids)
        }

        to_embed: list[tuple[str, str, dict[str, Any], bool]] = []
        to_update_metadata: list[tuple[str, dict[str, Any]]] = []
        unchanged_count = 0

        model_name = getattr(self.embedding_service, "model_name", EMBEDDING_MODEL_NAME)
        model_version = getattr(
            self.embedding_service, "model_version", EMBEDDING_MODEL_VERSION
        )
        tenant_id = getattr(self.vector_store, "tenant_id", None)

        for product in products:
            product_id = product["id"]
            document = build_searchable_text(product)
            content_hash = compute_content_hash(document)
            new_metadata = build_product_metadata(
                product=product,
                content_hash=content_hash,
                embedding_model=model_name,
                embedding_version=model_version,
                tenant_id=tenant_id,
            )

            if product_id not in existing_by_id:
                to_embed.append((product_id, document, new_metadata, True))
                continue

            stored_doc, stored_meta = existing_by_id[product_id]
            stored_hash = stored_meta.get("content_hash")
            if stored_hash is None and stored_doc is not None:
                # Backward-compatible check for records created before content_hash existed
                stored_hash = compute_content_hash(stored_doc)

            stored_model = stored_meta.get("embedding_model")
            stored_version = stored_meta.get("embedding_version")
            model_changed = stored_model is not None and (
                stored_model != model_name or stored_version != model_version
            )

            if stored_hash != content_hash or model_changed:
                to_embed.append((product_id, document, new_metadata, False))
            elif stored_meta != new_metadata:
                to_update_metadata.append((product_id, new_metadata))
            else:
                unchanged_count += 1

        inserted_count = 0
        reembedded_count = 0

        try:
            for start in range(0, len(to_embed), batch_size):
                batch = to_embed[start : start + batch_size]
                batch_ids = [item[0] for item in batch]
                batch_docs = [item[1] for item in batch]
                batch_metas = [item[2] for item in batch]

                embeddings = self.embedding_service.generate_embeddings(batch_docs)
                self.vector_store.upsert_records(
                    ids=batch_ids,
                    documents=batch_docs,
                    embeddings=embeddings,
                    metadatas=batch_metas,
                )

                for _, _, _, is_new in batch:
                    if is_new:
                        inserted_count += 1
                    else:
                        reembedded_count += 1

            for start in range(0, len(to_update_metadata), batch_size):
                batch = to_update_metadata[start : start + batch_size]
                self.vector_store.update_metadata(
                    ids=[item[0] for item in batch],
                    metadatas=[item[1] for item in batch],
                )

            deleted_count = 0
            if delete_missing:
                incoming_ids = {product["id"] for product in products}
                missing_ids = [pid for pid in existing_ids if pid not in incoming_ids]
                for start in range(0, len(missing_ids), batch_size):
                    batch_ids = missing_ids[start : start + batch_size]
                    self.vector_store.delete_products(batch_ids)
                deleted_count = len(missing_ids)

        except Exception as exc:
            logger.exception("Ingestion failed: %s", exc)
            raise RuntimeError(f"Product ingestion failed: {exc}") from exc

        summary = {
            "total": len(products),
            "inserted": inserted_count,
            "reembedded": reembedded_count,
            "metadata_updated": len(to_update_metadata),
            "unchanged": unchanged_count,
            "deleted": deleted_count,
        }
        logger.info("Ingestion summary: %s", summary)
        return summary

    def delete_product(self, product_id: str) -> None:
        """Delete a single product by ID."""
        if not product_id or not product_id.strip():
            raise ValueError("product_id cannot be empty.")
        self.vector_store.delete_product(product_id)

    def delete_products(self, product_ids: list[str]) -> None:
        """Delete multiple products by ID."""
        if not product_ids:
            return
        self.vector_store.delete_products(product_ids)
