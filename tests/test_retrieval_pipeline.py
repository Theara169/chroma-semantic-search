from pathlib import Path

import pytest

from src.embedding_service import EmbeddingService
from src.ingestion_service import IngestionService, load_products_from_json
from src.ranking_service import RerankerService
from src.retrieval_pipeline import PipelineConfig, RetrievalPipeline
from src.vector_store import VectorStore


class StubCrossEncoder:
    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [10.0 if "Iced Latte" in doc else 1.0 for _, doc in pairs]


def test_pipeline_config_requires_at_least_one_retriever():
    with pytest.raises(ValueError, match="enable_dense or enable_keyword"):
        PipelineConfig(enable_dense=False, enable_keyword=False)


@pytest.fixture(scope="module")
def embedding_service() -> EmbeddingService:
    return EmbeddingService()


@pytest.fixture
def pipeline(tmp_path: Path, embedding_service: EmbeddingService) -> RetrievalPipeline:
    store = VectorStore(path=str(tmp_path), collection_name="pipeline_test")
    ingestion = IngestionService(embedding_service=embedding_service, vector_store=store)
    ingestion.ingest_products(load_products_from_json())
    reranker = RerankerService(model=StubCrossEncoder())
    return RetrievalPipeline(
        embedding_service=embedding_service,
        vector_store=store,
        reranker_service=reranker,
    )


def test_pipeline_modes_and_stage_toggles(pipeline: RetrievalPipeline):
    # 1. Dense-only mode skips keyword & fusion
    dense_out = pipeline.run(
        query="  cold coffee with milk!! ",
        top_k=3,
        config_override=PipelineConfig(
            enable_dense=True,
            enable_keyword=False,
            enable_reranking=False,
        ),
    )
    assert dense_out["cleaned_query"] == "cold coffee with milk"
    assert dense_out["stages_executed"] == [
        "validate",
        "preprocess",
        "embed",
        "dense",
        "filter_paginate",
    ]
    assert dense_out["returned_count"] == 3

    # 2. Keyword-only mode skips embed, dense, & fusion
    kw_out = pipeline.run(
        query="Iced Latte",
        top_k=3,
        config_override=PipelineConfig(
            enable_dense=False,
            enable_keyword=True,
            enable_reranking=False,
        ),
    )
    assert kw_out["stages_executed"] == [
        "validate",
        "preprocess",
        "keyword",
        "filter_paginate",
    ]
    assert kw_out["results"][0]["id"] == "coffee_002"

    # 3. Full Hybrid (RRF) + Reranking + min_rerank_score filtering
    full_out = pipeline.run(
        query="cold coffee with milk",
        top_k=5,
        config_override=PipelineConfig(
            enable_dense=True,
            enable_keyword=True,
            fusion_method="rrf",
            enable_reranking=True,
            candidate_k=8,
            min_rerank_score=5.0,
        ),
    )
    assert full_out["stages_executed"] == [
        "validate",
        "preprocess",
        "embed",
        "dense",
        "keyword",
        "fusion:rrf",
        "rerank",
        "filter_paginate",
    ]
    assert [item["id"] for item in full_out["results"]] == ["coffee_002"]
    assert full_out["results"][0]["rank"] == 1
    assert "rerank" in full_out["stage_timings_ms"]
