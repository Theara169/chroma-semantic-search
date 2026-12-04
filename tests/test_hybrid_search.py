from pathlib import Path

import pytest

from src.embedding_service import EmbeddingService
from src.ingestion_service import IngestionService, load_products_from_json
from src.keyword_search import bm25_search, preprocess_query
from src.ranking_service import reciprocal_rank_fusion, weighted_score_fusion
from src.search_service import SearchService
from src.vector_store import VectorStore


def test_bm25_exact_and_sku_matching():
    records = {
        "ids": ["coffee_001", "coffee_002", "coffee_004"],
        "documents": [
            "Product: Cappuccino. Description: Espresso coffee mixed with steamed milk.",
            "Product: Iced Latte. Description: Cold espresso mixed with fresh milk and ice.",
            "Product: Green Tea. Description: A refreshing drink prepared from green tea leaves.",
        ],
        "metadatas": [
            {"name": "Cappuccino", "price": 3.5, "category": "hot_coffee", "available": True},
            {"name": "Iced Latte", "price": 3.75, "category": "cold_coffee", "available": True},
            {"name": "Green Tea", "price": 2.0, "category": "tea", "available": True},
        ],
    }

    # Exact product name match
    latte_hits = bm25_search("Iced Latte", records, top_k=3)
    assert latte_hits[0]["id"] == "coffee_002"
    assert latte_hits[0]["rank"] == 1

    # Product ID / SKU match
    sku_hits = bm25_search("coffee_004", records, top_k=3)
    assert len(sku_hits) == 1
    assert sku_hits[0]["id"] == "coffee_004"

    # Unrelated query returns empty list
    assert bm25_search("I want to buy a laptop", records, top_k=3) == []


def test_reciprocal_rank_fusion_boosts_overlapping_results():
    semantic = [
        {"id": "coffee_008", "document": "doc8", "metadata": {}, "distance": 0.38, "similarity": 0.62, "rank": 1},
        {"id": "coffee_002", "document": "doc2", "metadata": {}, "distance": 0.40, "similarity": 0.60, "rank": 2},
    ]
    keyword = [
        {"id": "coffee_002", "document": "doc2", "metadata": {}, "bm25_score": 4.2, "rank": 1},
        {"id": "coffee_007", "document": "doc7", "metadata": {}, "bm25_score": 1.1, "rank": 2},
    ]

    fused = reciprocal_rank_fusion(semantic, keyword, rrf_k=60)
    # coffee_002 appears in both lists so it must outrank single-list items
    assert fused[0]["id"] == "coffee_002"
    assert fused[0]["rank"] == 1
    assert fused[0]["rrf_score"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[0]["distance"] == 0.40
    assert fused[0]["bm25_score"] == 4.2


@pytest.fixture(scope="module")
def embedding_service():
    return EmbeddingService()


@pytest.fixture
def hybrid_search_service(
    tmp_path: Path,
    monkeypatch,
    embedding_service: EmbeddingService,
) -> SearchService:
    monkeypatch.setattr("src.vector_store.DATABASE_PATH", str(tmp_path))
    vector_store = VectorStore()
    ingestion = IngestionService(embedding_service=embedding_service, vector_store=vector_store)
    ingestion.ingest_products(load_products_from_json())
    return SearchService(embedding_service=embedding_service, vector_store=vector_store)


def test_hybrid_search_integration(hybrid_search_service: SearchService):
    # Exact name should rank #1
    exact = hybrid_search_service.hybrid_search_products("Iced Latte", top_k=3)
    assert exact[0]["id"] == "coffee_002"

    # SKU/ID search works via keyword branch
    sku = hybrid_search_service.hybrid_search_products("coffee_006", top_k=3)
    assert sku[0]["id"] == "coffee_006"

    # Semantic-only query (no exact keyword overlap like "creamy") still succeeds
    semantic = hybrid_search_service.hybrid_search_products("Something cold and creamy", top_k=5)
    assert len(semantic) > 0

    # Metadata filter applies to both semantic and keyword branches
    tea_only = hybrid_search_service.hybrid_search_products(
        "refreshing", category="tea", top_k=5
    )
    assert len(tea_only) == 1
    assert tea_only[0]["id"] == "coffee_004"

    # Unrelated query rejected
    unrelated = hybrid_search_service.hybrid_search_products("I want to buy a laptop", top_k=5)
    assert unrelated == []


def test_preprocess_query_and_weighted_score_fusion():
    assert preprocess_query("  Iced   Latte!! ") == "Iced Latte"
    assert preprocess_query("coffee_006?") == "coffee_006"

    semantic = [
        {"id": "coffee_008", "document": "doc8", "metadata": {}, "distance": 0.38, "similarity": 0.62},
        {"id": "coffee_002", "document": "doc2", "metadata": {}, "distance": 0.45, "similarity": 0.55},
    ]
    keyword = [
        {"id": "coffee_002", "document": "doc2", "metadata": {}, "bm25_score": 4.2},
    ]

    fused_sem_heavy = weighted_score_fusion(
        semantic,
        keyword,
        semantic_weight=0.6,
        keyword_weight=0.4,
    )
    assert fused_sem_heavy[0]["id"] == "coffee_008"
    assert fused_sem_heavy[0]["hybrid_score"] == pytest.approx(0.6)

    fused_kw_heavy = weighted_score_fusion(
        semantic,
        keyword,
        semantic_weight=0.4,
        keyword_weight=0.6,
    )
    assert fused_kw_heavy[0]["id"] == "coffee_002"
    assert fused_kw_heavy[0]["normalized_keyword_score"] == pytest.approx(1.0)
    assert fused_kw_heavy[0]["hybrid_score"] == pytest.approx(0.6)


def test_hybrid_search_weighted_mode(hybrid_search_service: SearchService):
    results = hybrid_search_service.hybrid_search_products(
        "  Iced   Latte! ",
        top_k=3,
        fusion_method="weighted",
        semantic_weight=0.6,
        keyword_weight=0.4,
    )
    assert len(results) > 0
    assert results[0]["id"] == "coffee_002"
    assert "hybrid_score" in results[0]
