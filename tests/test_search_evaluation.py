import json
import math
from pathlib import Path

import chromadb
import numpy as np
import pytest

from src.config import PRODUCTS_PATH
from src.embedding_service import EmbeddingService
from src.evaluation import (
    compare_thresholds,
    evaluate_queries,
    hit_rate_at_k,
    load_evaluation_queries,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.search_service import SearchService
from src.vector_store import VectorStore


class FakeSearchService:
    """Deterministic fake search service for testing evaluation metrics."""

    def __init__(self, responses: dict[str, list[dict]]):
        self._responses = responses

    def search_products(
        self,
        query: str,
        top_k: int = 5,
        max_distance: float | None = None,
    ) -> list[dict]:
        items = self._responses.get(query, [])
        if max_distance is not None:
            items = [item for item in items if item["distance"] <= max_distance]
        return items[:top_k]


def test_precision_at_k():
    assert precision_at_k(["a", "b", "c"], ["a", "c"], k=3) == pytest.approx(2 / 3)
    assert precision_at_k(["a", "b", "c"], ["a", "c"], k=2) == pytest.approx(0.5)
    assert precision_at_k([], ["a"], k=5) == 0.0

    with pytest.raises(ValueError):
        precision_at_k(["a"], ["a"], k=0)


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], ["a", "c", "d"], k=3) == pytest.approx(2 / 3)
    assert recall_at_k(["a", "b", "c"], ["a", "c", "d"], k=1) == pytest.approx(1 / 3)
    assert recall_at_k(["a"], [], k=5) == 0.0

    with pytest.raises(ValueError):
        recall_at_k(["a"], ["a"], k=-1)


def test_evaluation_dataset_structure():
    queries = load_evaluation_queries()
    assert len(queries) >= 30
    categories = {q["category"] for q in queries}
    assert "exact" in categories
    assert "semantic" in categories
    assert "typo" in categories
    assert "multi_constraint" in categories
    assert "unrelated" in categories
    assert any(len(q["expected_ids"]) == 0 for q in queries)
    assert any(len(q["expected_ids"]) > 0 for q in queries)


def test_ndcg_hit_rate_and_mrr():
    assert hit_rate_at_k(["a", "b"], ["b"], k=2) == 1.0
    assert hit_rate_at_k(["a", "b"], ["c"], k=2) == 0.0
    assert reciprocal_rank(["a", "b", "c"], ["b", "c"], k=3) == pytest.approx(0.5)

    # Ideal ordering -> NDCG@2 == 1.0
    assert ndcg_at_k(["a", "b"], ["a", "b"], k=2) == pytest.approx(1.0)
    # Relevant item at rank 2 instead of rank 1 -> 1/log2(3) / 1.0
    assert ndcg_at_k(["x", "a"], ["a"], k=2) == pytest.approx(1.0 / 1.5849625, rel=1e-4)


def test_evaluate_queries_and_threshold_comparison():
    fake = FakeSearchService(
        {
            "cold coffee": [
                {"id": "coffee_002", "distance": 0.35},
                {"id": "coffee_007", "distance": 0.45},
            ],
            "laptop": [
                {"id": "coffee_004", "distance": 0.92},
            ],
        }
    )
    queries = [
        {"id": "q1", "query": "cold coffee", "category": "semantic", "expected_ids": ["coffee_002"]},
        {"id": "q2", "query": "laptop", "category": "unrelated", "expected_ids": []},
    ]

    reports = compare_thresholds(fake, queries, thresholds=[0.30, 0.70, None], top_k=5)

    # At 0.30: everything is rejected -> FN rate = 1.0, FP rate = 0.0, empty rate = 1.0
    strict = reports[0]
    assert strict["empty_result_rate"] == pytest.approx(1.0)
    assert strict["false_negative_rate"] == pytest.approx(1.0)
    assert strict["false_positive_rate"] == pytest.approx(0.0)

    # At 0.70: relevant query passes (recall 1.0), unrelated query rejected (FP rate 0.0)
    balanced = reports[1]
    assert balanced["avg_recall_at_k"] == pytest.approx(1.0)
    assert balanced["avg_precision_at_k"] == pytest.approx(0.5)
    assert balanced["false_positive_rate"] == pytest.approx(0.0)
    assert balanced["false_negative_rate"] == pytest.approx(0.0)

    # At None: unrelated query returns a result -> FP rate = 1.0
    unfiltered = reports[2]
    assert unfiltered["false_positive_rate"] == pytest.approx(1.0)


@pytest.fixture(scope="module")
def embedding_service():
    return EmbeddingService()


def test_embedding_dimensions_and_normalization(embedding_service):
    vec = embedding_service.generate_embedding("I want a cold coffee with milk")
    assert len(vec) == 384
    norm = float(np.linalg.norm(vec))
    assert math.isclose(norm, 1.0, rel_tol=1e-5, abs_tol=1e-5)


def test_end_to_end_isolated_chromadb_cosine_and_evaluation(tmp_path: Path, monkeypatch, embedding_service):
    # Isolate ChromaDB in tmp_path so production/dev database/ is never modified
    monkeypatch.setattr("src.vector_store.DATABASE_PATH", str(tmp_path))

    vector_store = VectorStore()
    with open(PRODUCTS_PATH, "r", encoding="utf-8") as file:
        products = json.load(file)

    documents = [
        f"Product: {p['name']}. Description: {p['description']}"
        for p in products
    ]
    embeddings = embedding_service.generate_embeddings(documents)
    vector_store.insert_products(products=products, embeddings=embeddings)

    # Verify cosine space on isolated collection
    assert vector_store.collection.configuration_json["hnsw"]["space"] == "cosine"
    assert vector_store.count() == len(products)

    search_service = SearchService(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    sample_queries = [
        {"id": "q1", "query": "Cappuccino", "category": "exact", "expected_ids": ["coffee_001"]},
        {"id": "q2", "query": "I want to buy a laptop", "category": "unrelated", "expected_ids": []},
    ]
    report = evaluate_queries(search_service, sample_queries, top_k=3, max_distance=0.80)
    assert report["avg_recall_at_k"] == pytest.approx(1.0)
    assert report["false_positive_rate"] == pytest.approx(0.0)
    assert report["false_negative_rate"] == pytest.approx(0.0)
