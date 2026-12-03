from pathlib import Path

import pytest

from src.embedding_service import EmbeddingService
from src.ingestion_service import IngestionService, load_products_from_json
from src.ranking_service import build_where_filter, filter_and_rank_results
from src.schemas import SearchRequest
from src.search_service import SearchService
from src.vector_store import VectorStore


def test_search_request_validation():
    req = SearchRequest(query="  cold coffee  ")
    assert req.query == "cold coffee"

    with pytest.raises(ValueError):
        SearchRequest(query="   ")

    with pytest.raises(ValueError):
        SearchRequest(query="coffee", min_price=5.0, max_price=3.0)

    with pytest.raises(ValueError):
        SearchRequest(query="coffee", top_k=0)

    with pytest.raises(ValueError):
        SearchRequest(query="coffee", max_distance=2.5)


def test_build_where_filter():
    assert build_where_filter() is None
    assert build_where_filter(category="tea") == {"category": "tea"}
    assert build_where_filter(available_only=True, max_price=4.0) == {
        "$and": [
            {"available": True},
            {"price": {"$lte": 4.0}},
        ]
    }
    assert build_where_filter(
        category="hot_coffee",
        available_only=True,
        min_price=2.0,
        max_price=4.5,
    ) == {
        "$and": [
            {"category": "hot_coffee"},
            {"available": True},
            {"price": {"$gte": 2.0}},
            {"price": {"$lte": 4.5}},
        ]
    }


def test_filter_and_rank_results_with_pagination():
    raw = {
        "ids": [["p3", "p1", "p2", "p4"]],
        "documents": [["doc3", "doc1", "doc2", "doc4"]],
        "metadatas": [[{"name": "P3"}, {"name": "P1"}, {"name": "P2"}, {"name": "P4"}]],
        "distances": [[0.50, 0.20, 0.35, 0.95]],
    }

    items, total_candidates, total_accepted = filter_and_rank_results(
        raw_results=raw,
        max_distance=0.80,
        offset=1,
        limit=2,
    )

    assert total_candidates == 4
    assert total_accepted == 3
    assert len(items) == 2
    assert [item.id for item in items] == ["p2", "p3"]
    assert [item.rank for item in items] == [2, 3]
    assert items[0].similarity == pytest.approx(0.65)


@pytest.fixture(scope="module")
def embedding_service():
    return EmbeddingService()


@pytest.fixture
def populated_search_service(
    tmp_path: Path,
    monkeypatch,
    embedding_service: EmbeddingService,
) -> SearchService:
    monkeypatch.setattr("src.vector_store.DATABASE_PATH", str(tmp_path))
    vector_store = VectorStore()
    ingestion = IngestionService(embedding_service=embedding_service, vector_store=vector_store)
    ingestion.ingest_products(load_products_from_json())
    return SearchService(embedding_service=embedding_service, vector_store=vector_store)


def test_empty_collection_returns_empty_response(
    tmp_path: Path,
    monkeypatch,
    embedding_service: EmbeddingService,
):
    monkeypatch.setattr("src.vector_store.DATABASE_PATH", str(tmp_path))
    empty_store = VectorStore()
    service = SearchService(embedding_service=embedding_service, vector_store=empty_store)

    response = service.search(SearchRequest(query="Cappuccino"))
    assert response.total_candidates == 0
    assert response.total_accepted == 0
    assert response.returned_count == 0
    assert response.results == []


def test_metadata_filtering_and_pagination_integration(populated_search_service: SearchService):
    # Category filter
    cold_only = populated_search_service.search(
        SearchRequest(query="coffee", category="cold_coffee", top_k=5)
    )
    assert cold_only.returned_count > 0
    assert all(item.metadata["category"] == "cold_coffee" for item in cold_only.results)

    # Availability filter should exclude Mocha (coffee_005, available=False)
    avail_hot = populated_search_service.search(
        SearchRequest(query="chocolate espresso", available_only=True, top_k=8)
    )
    assert all(item.id != "coffee_005" for item in avail_hot.results)

    # Combined filters: hot_coffee + available + price range
    filtered = populated_search_service.search(
        SearchRequest(
            query="coffee",
            category="hot_coffee",
            available_only=True,
            min_price=2.0,
            max_price=3.6,
            top_k=5,
        )
    )
    assert filtered.returned_count > 0
    for item in filtered.results:
        assert item.metadata["category"] == "hot_coffee"
        assert item.metadata["available"] is True
        assert 2.0 <= item.metadata["price"] <= 3.6

    # Pagination preserves 1-based ranking
    page2 = populated_search_service.search(
        SearchRequest(query="coffee", top_k=5, offset=1, limit=2)
    )
    assert page2.returned_count == 2
    assert [item.rank for item in page2.results] == [2, 3]


def test_unrelated_query_rejected_by_default_threshold(populated_search_service: SearchService):
    response = populated_search_service.search(SearchRequest(query="I want to buy a laptop"))
    assert response.total_candidates > 0
    assert response.total_accepted == 0
    assert response.returned_count == 0
