from pathlib import Path

import numpy as np
import pytest

from src.advanced_retrieval import (
    classify_query_intent,
    expand_query,
    intent_aware_retrieve,
    multi_query_retrieve,
    rocchio_relevance_feedback,
)
from src.embedding_service import EmbeddingService
from src.ingestion_service import IngestionService, load_products_from_json
from src.retrieval_pipeline import PipelineConfig, RetrievalPipeline
from src.search_service import SearchService
from src.vector_store import VectorStore


def test_query_intent_classification_and_expansion():
    assert classify_query_intent("coffee_002")["intent"] == "sku_lookup"

    price_q = classify_query_intent("cold coffee under 4 dollars")
    assert price_q["intent"] == "price_constrained"
    assert price_q["max_price"] == 4.0

    neg_q = classify_query_intent("I want a drink without caffeine")
    assert neg_q["intent"] == "negation_exclusion"
    assert "caffeine" in neg_q["negated_terms"]

    variants = expand_query("affordable refreshing coffee")
    assert len(variants) >= 2
    assert any("cheap" in v for v in variants)


def test_rocchio_relevance_feedback_shifts_toward_positive():
    q = [1.0, 0.0, 0.0]
    pos = [[0.0, 1.0, 0.0]]
    neg = [[0.0, 0.0, 1.0]]

    refined = rocchio_relevance_feedback(q, positive_vectors=pos, negative_vectors=neg)
    assert np.isclose(np.linalg.norm(refined), 1.0, atol=1e-5)
    assert refined[1] > 0.0
    assert refined[2] < 0.0


@pytest.fixture(scope="module")
def embedding_service() -> EmbeddingService:
    return EmbeddingService()


def test_intent_aware_and_multi_query_integration(
    tmp_path: Path,
    embedding_service: EmbeddingService,
):
    store = VectorStore(path=str(tmp_path), collection_name="adv_ret_test")
    IngestionService(embedding_service=embedding_service, vector_store=store).ingest_products(
        load_products_from_json()
    )
    search_service = SearchService(embedding_service=embedding_service, vector_store=store)
    pipeline = RetrievalPipeline(embedding_service=embedding_service, vector_store=store)

    # Negation query should exclude coffee items and surface Chocolate Milk / Green Tea
    caffeine_free = intent_aware_retrieve(search_service, "I want a drink without caffeine", top_k=5)
    assert all("coffee" not in item["metadata"]["category"] for item in caffeine_free)

    # Multi-query retrieval returns ranked results
    mq = multi_query_retrieve(
        pipeline,
        "affordable coffee",
        top_k=3,
        config_override=PipelineConfig(enable_dense=True, enable_keyword=True),
    )
    assert len(mq) == 3
