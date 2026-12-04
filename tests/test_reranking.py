from pathlib import Path

import pytest

from src.embedding_service import EmbeddingService
from src.ingestion_service import IngestionService, load_products_from_json
from src.ranking_service import RerankerService
from src.search_service import SearchService
from src.vector_store import VectorStore


class FakeCrossEncoder:
    """Deterministic cross-encoder stub for fast unit tests."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores = []
        for query, doc in pairs:
            if "Iced Latte" in doc and "cold coffee with milk" in query:
                scores.append(9.5)
            elif "Cold Brew" in doc:
                scores.append(4.0)
            else:
                scores.append(1.0)
        return scores


def test_reranker_reorders_candidates_and_assigns_rank():
    reranker = RerankerService(model=FakeCrossEncoder())
    candidates = [
        {"id": "coffee_008", "document": "Product: Chocolate Milk.", "metadata": {}, "rank": 1},
        {"id": "coffee_007", "document": "Product: Cold Brew.", "metadata": {}, "rank": 2},
        {"id": "coffee_002", "document": "Product: Iced Latte.", "metadata": {}, "rank": 3},
    ]

    reranked = reranker.rerank(
        query="I want a cold coffee with milk",
        candidates=candidates,
        limit=2,
    )

    assert len(reranked) == 2
    assert [item["id"] for item in reranked] == ["coffee_002", "coffee_007"]
    assert [item["rank"] for item in reranked] == [1, 2]
    assert reranked[0]["rerank_score"] == pytest.approx(9.5)
    assert reranker.rerank("anything", []) == []

    # min_score filters out low-relevance candidates
    filtered = reranker.rerank(
        query="I want a cold coffee with milk",
        candidates=candidates,
        min_score=5.0,
    )
    assert [item["id"] for item in filtered] == ["coffee_002"]
    assert reranker.get_model_info()["batch_size"] == 32


def test_reranked_search_requires_configured_reranker(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("src.vector_store.DATABASE_PATH", str(tmp_path))
    service = SearchService(
        embedding_service=EmbeddingService(),
        vector_store=VectorStore(),
    )
    with pytest.raises(ValueError, match="RerankerService is not configured"):
        service.reranked_search_products("coffee")


@pytest.fixture(scope="module")
def embedding_service():
    return EmbeddingService()


@pytest.fixture(scope="module")
def reranker_service():
    return RerankerService()


def test_real_cross_encoder_reranking_integration(
    tmp_path: Path,
    monkeypatch,
    embedding_service: EmbeddingService,
    reranker_service: RerankerService,
):
    monkeypatch.setattr("src.vector_store.DATABASE_PATH", str(tmp_path))
    vector_store = VectorStore()
    ingestion = IngestionService(embedding_service=embedding_service, vector_store=vector_store)
    ingestion.ingest_products(load_products_from_json())

    search_service = SearchService(
        embedding_service=embedding_service,
        vector_store=vector_store,
        reranker_service=reranker_service,
    )

    results = search_service.reranked_search_products(
        query="I want a cold coffee with milk",
        top_k=3,
        candidate_k=8,
    )
    assert len(results) == 3
    assert results[0]["id"] == "coffee_002"
    assert results[0]["rank"] == 1
    assert "rerank_score" in results[0]

    # Unrelated queries still return empty when retrieval rejects them
    assert search_service.reranked_search_products("I want to buy a laptop", top_k=3) == []
