from pathlib import Path

import pytest

from src.ingestion_service import (
    IngestionService,
    build_searchable_text,
    compute_content_hash,
)
from src.vector_store import VectorStore


class SpyEmbeddingService:
    """Fast deterministic embedding service that tracks how many texts were embedded."""

    def __init__(self, dim: int = 8):
        self.dim = dim
        self.calls: list[list[str]] = []

    def generate_embeddings(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            # Deterministic normalized vector per text
            seed = sum(ord(ch) for ch in text) % self.dim
            vec = [0.0] * self.dim
            vec[seed] = 1.0
            vectors.append(vec)
        return vectors


def make_sample_products() -> list[dict]:
    return [
        {
            "id": "coffee_001",
            "name": "Cappuccino",
            "description": "Espresso coffee mixed with steamed milk and milk foam.",
            "price": 3.5,
            "category": "hot_coffee",
            "available": True,
        },
        {
            "id": "coffee_002",
            "name": "Iced Latte",
            "description": "Cold espresso mixed with fresh milk and ice.",
            "price": 3.75,
            "category": "cold_coffee",
            "available": True,
        },
        {
            "id": "coffee_003",
            "name": "Americano",
            "description": "Espresso diluted with hot water for a smooth coffee.",
            "price": 2.5,
            "category": "hot_coffee",
            "available": True,
        },
    ]


@pytest.fixture
def isolated_store(tmp_path: Path, monkeypatch) -> VectorStore:
    monkeypatch.setattr("src.vector_store.DATABASE_PATH", str(tmp_path))
    return VectorStore()


def test_incremental_ingestion_skips_unchanged(isolated_store: VectorStore):
    spy = SpyEmbeddingService()
    service = IngestionService(embedding_service=spy, vector_store=isolated_store)
    products = make_sample_products()

    first = service.ingest_products(products)
    assert first == {
        "total": 3,
        "inserted": 3,
        "reembedded": 0,
        "metadata_updated": 0,
        "unchanged": 0,
        "deleted": 0,
    }
    assert len(spy.calls) == 1
    assert len(spy.calls[0]) == 3
    assert isolated_store.count() == 3

    # Second run with identical products should make zero embedding calls
    spy.calls.clear()
    second = service.ingest_products(products)
    assert second == {
        "total": 3,
        "inserted": 0,
        "reembedded": 0,
        "metadata_updated": 0,
        "unchanged": 3,
        "deleted": 0,
    }
    assert spy.calls == []


def test_metadata_only_change_does_not_reembed(isolated_store: VectorStore):
    spy = SpyEmbeddingService()
    service = IngestionService(embedding_service=spy, vector_store=isolated_store)
    products = make_sample_products()
    service.ingest_products(products)

    spy.calls.clear()
    # Change only price and availability on coffee_001
    products[0]["price"] = 4.25
    products[0]["available"] = False

    summary = service.ingest_products(products)
    assert summary == {
        "total": 3,
        "inserted": 0,
        "reembedded": 0,
        "metadata_updated": 1,
        "unchanged": 2,
        "deleted": 0,
    }
    assert spy.calls == []

    stored = isolated_store.get_product("coffee_001")
    assert stored["metadatas"][0]["price"] == 4.25
    assert stored["metadatas"][0]["available"] is False


def test_text_change_reembeds_only_changed_product(isolated_store: VectorStore):
    spy = SpyEmbeddingService()
    service = IngestionService(embedding_service=spy, vector_store=isolated_store)
    products = make_sample_products()
    service.ingest_products(products)

    spy.calls.clear()
    products[1]["description"] = "Double cold espresso with oat milk and ice."

    summary = service.ingest_products(products)
    assert summary == {
        "total": 3,
        "inserted": 0,
        "reembedded": 1,
        "metadata_updated": 0,
        "unchanged": 2,
        "deleted": 0,
    }
    assert len(spy.calls) == 1
    assert len(spy.calls[0]) == 1

    stored = isolated_store.get_product("coffee_002")
    expected_hash = compute_content_hash(build_searchable_text(products[1]))
    assert stored["metadatas"][0]["content_hash"] == expected_hash


def test_duplicate_ids_and_missing_fields_raise(isolated_store: VectorStore):
    spy = SpyEmbeddingService()
    service = IngestionService(embedding_service=spy, vector_store=isolated_store)

    dup_products = make_sample_products()
    dup_products[1]["id"] = "coffee_001"
    with pytest.raises(ValueError, match="Duplicate product ID"):
        service.ingest_products(dup_products)

    bad_products = [{"id": "coffee_999", "name": "Incomplete"}]
    with pytest.raises(ValueError, match="missing required fields"):
        service.ingest_products(bad_products)


def test_delete_missing_and_explicit_delete(isolated_store: VectorStore):
    spy = SpyEmbeddingService()
    service = IngestionService(embedding_service=spy, vector_store=isolated_store)
    products = make_sample_products()
    service.ingest_products(products)

    # Remove coffee_003 from source list and sync with delete_missing=True
    remaining = products[:2]
    summary = service.ingest_products(remaining, delete_missing=True)
    assert summary["deleted"] == 1
    assert isolated_store.count() == 2
    assert isolated_store.get_product("coffee_003")["ids"] == []

    # Explicit single deletion
    service.delete_product("coffee_002")
    assert isolated_store.count() == 1


def test_batch_processing(isolated_store: VectorStore):
    spy = SpyEmbeddingService()
    service = IngestionService(embedding_service=spy, vector_store=isolated_store)
    products = make_sample_products()

    summary = service.ingest_products(products, batch_size=2)
    assert summary["inserted"] == 3
    assert len(spy.calls) == 2
    assert [len(batch) for batch in spy.calls] == [2, 1]
    assert isolated_store.count() == 3


def test_model_version_change_triggers_reembedding(isolated_store: VectorStore):
    spy = SpyEmbeddingService()
    spy.model_name = "sentence-transformers/all-MiniLM-L6-v2"
    spy.model_version = "v1"
    service = IngestionService(embedding_service=spy, vector_store=isolated_store)
    products = make_sample_products()

    first = service.ingest_products(products)
    assert first["inserted"] == 3

    # Upgrade model_version -> unchanged text must be re-embedded
    spy.calls.clear()
    spy.model_version = "v2"
    second = service.ingest_products(products)
    assert second["reembedded"] == 3
    assert second["unchanged"] == 0
    assert len(spy.calls) == 1
    assert len(spy.calls[0]) == 3
