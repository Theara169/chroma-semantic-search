from pathlib import Path

import pytest

from src.embedding_service import EmbeddingService
from src.ingestion_service import IngestionService
from src.keyword_search import matches_metadata_filters
from src.ranking_service import build_where_filter
from src.search_service import SearchService
from src.vector_store import (
    TenantVectorStoreManager,
    resolve_collection_name,
    validate_tenant_id,
)


def test_tenant_id_validation_and_collection_names():
    assert validate_tenant_id("acme_coffee-01") == "acme_coffee-01"
    assert resolve_collection_name("coffee_products", None) == "coffee_products"
    assert resolve_collection_name("coffee_products", "acme") == "coffee_products__acme"

    for bad in ["", "   ", "../admin", "tenant a", "a" * 65, "acme$prod"]:
        with pytest.raises(ValueError, match="Invalid tenant_id"):
            validate_tenant_id(bad)


def test_defense_in_depth_metadata_filters():
    where = build_where_filter(tenant_id="acme", category="tea", available_only=True)
    assert where == {
        "$and": [
            {"tenant_id": "acme"},
            {"category": "tea"},
            {"available": True},
        ]
    }

    assert matches_metadata_filters(
        {"tenant_id": "acme", "category": "tea", "available": True, "price": 2.0},
        tenant_id="acme",
        category="tea",
    )
    assert not matches_metadata_filters(
        {"tenant_id": "globex", "category": "tea", "available": True, "price": 2.0},
        tenant_id="acme",
        category="tea",
    )


@pytest.fixture(scope="module")
def embedding_service() -> EmbeddingService:
    return EmbeddingService()


def test_strict_multi_tenant_isolation_end_to_end(
    tmp_path: Path,
    embedding_service: EmbeddingService,
):
    manager = TenantVectorStoreManager(path=str(tmp_path), base_collection_name="catalog")
    store_a = manager.get_store("tenant_alpha")
    store_b = manager.get_store("tenant_beta")

    assert store_a.collection.name == "catalog__tenant_alpha"
    assert store_b.collection.name == "catalog__tenant_beta"

    ingest_a = IngestionService(embedding_service=embedding_service, vector_store=store_a)
    ingest_b = IngestionService(embedding_service=embedding_service, vector_store=store_b)

    # Both tenants can even share the same product ID "prod_001" safely
    ingest_a.ingest_products(
        [
            {
                "id": "prod_001",
                "name": "Alpha Espresso",
                "description": "Strong dark roast espresso exclusive to Alpha.",
                "price": 3.5,
                "category": "hot_coffee",
                "available": True,
            }
        ]
    )
    ingest_b.ingest_products(
        [
            {
                "id": "prod_001",
                "name": "Beta Matcha",
                "description": "Sweet ceremonial green matcha exclusive to Beta.",
                "price": 4.5,
                "category": "tea",
                "available": True,
            },
            {
                "id": "secret_beta_002",
                "name": "Beta Secret Blend",
                "description": "Confidential Beta-only cold brew recipe.",
                "price": 5.0,
                "category": "cold_coffee",
                "available": True,
            },
        ]
    )

    assert store_a.count() == 1
    assert store_b.count() == 2

    search_a = SearchService(embedding_service=embedding_service, vector_store=store_a)
    search_b = SearchService(embedding_service=embedding_service, vector_store=store_b)

    # Tenant A searching for Tenant B's exact product name or SKU must never leak Tenant B data
    assert search_a.keyword_search_products("Beta Matcha", top_k=5) == []
    assert search_a.keyword_search_products("secret_beta_002", top_k=5) == []
    hybrid_cross = search_a.hybrid_search_products("Beta Secret Blend", top_k=5)
    assert all(
        item["metadata"]["tenant_id"] == "tenant_alpha"
        and item["id"] != "secret_beta_002"
        and "Beta" not in item["metadata"]["name"]
        for item in hybrid_cross
    )

    # Tenant A's own product is found and stamped with tenant_id
    alpha_hits = search_a.hybrid_search_products("Alpha Espresso", top_k=5)
    assert len(alpha_hits) == 1
    assert alpha_hits[0]["metadata"]["tenant_id"] == "tenant_alpha"
    assert alpha_hits[0]["metadata"]["name"] == "Alpha Espresso"

    # Tenant B's own product is isolated and unaffected
    beta_hits = search_b.hybrid_search_products("Beta Matcha", top_k=5)
    assert beta_hits[0]["metadata"]["tenant_id"] == "tenant_beta"

    # Deleting "prod_001" in Tenant A must NOT delete "prod_001" in Tenant B
    ingest_a.delete_product("prod_001")
    assert store_a.count() == 0
    assert store_b.count() == 2
    assert store_b.get_product("prod_001")["ids"] == ["prod_001"]
