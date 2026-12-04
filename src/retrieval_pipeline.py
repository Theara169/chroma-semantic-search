import time
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from src.config import (
    DEFAULT_MAX_DISTANCE,
    DEFAULT_RERANK_CANDIDATES,
    DEFAULT_TOP_K,
    RERANKER_ENABLED,
)
from src.embedding_service import EmbeddingService
from src.keyword_search import bm25_search, preprocess_query
from src.ranking_service import (
    RerankerService,
    build_where_filter,
    filter_and_rank_results,
    reciprocal_rank_fusion,
    weighted_score_fusion,
)
from src.schemas import SearchRequest
from src.vector_store import VectorStore


class PipelineConfig(BaseModel):
    """Configuration controlling which retrieval, fusion, and reranking stages run."""

    enable_dense: bool = True
    enable_keyword: bool = True
    fusion_method: Literal["rrf", "weighted"] = "rrf"
    rrf_k: int = Field(default=60, ge=1)
    semantic_weight: float = Field(default=1.0, ge=0.0)
    keyword_weight: float = Field(default=1.0, ge=0.0)
    enable_reranking: bool = False
    candidate_k: int = Field(default=DEFAULT_RERANK_CANDIDATES, ge=1)
    max_distance: float | None = Field(default=DEFAULT_MAX_DISTANCE, ge=0.0, le=2.0)
    min_rerank_score: float | None = None

    @model_validator(mode="after")
    def validate_at_least_one_retriever(self) -> "PipelineConfig":
        if not self.enable_dense and not self.enable_keyword:
            raise ValueError("At least one of enable_dense or enable_keyword must be True.")
        return self


class RetrievalPipeline:
    """Modular, stage-by-stage retrieval pipeline with toggleable components."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        reranker_service: RerankerService | None = None,
        config: PipelineConfig | None = None,
    ):
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.reranker_service = reranker_service
        self.config = config or PipelineConfig(
            enable_reranking=(reranker_service is not None and RERANKER_ENABLED)
        )

    def validate_query(
        self,
        query: str,
        top_k: int,
        category: str | None,
        available_only: bool,
        min_price: float | None,
        max_price: float | None,
        max_distance: float | None,
        offset: int,
        limit: int | None,
    ) -> SearchRequest:
        """Stage 1: Validate query and business filter parameters."""
        try:
            return SearchRequest(
                query=query,
                top_k=top_k,
                category=category,
                available_only=available_only,
                min_price=min_price,
                max_price=max_price,
                max_distance=max_distance,
                offset=offset,
                limit=limit,
            )
        except ValidationError as exc:
            raise ValueError(str(exc)) from exc

    def preprocess(self, query: str) -> str:
        """Stage 2: Normalize query text while preserving identifiers."""
        return preprocess_query(query)

    def embed_query(self, cleaned_query: str) -> list[float]:
        """Stage 3: Generate dense query vector."""
        return self.embedding_service.generate_embedding(cleaned_query)

    def retrieve_dense(
        self,
        query_embedding: list[float],
        request: SearchRequest,
        fetch_k: int,
        max_distance: float | None,
    ) -> list[dict[str, Any]]:
        """Stage 4: Execute dense vector retrieval from ChromaDB."""
        total_in_store = self.vector_store.count()
        if total_in_store == 0:
            return []

        where = build_where_filter(
            category=request.category,
            available_only=request.available_only,
            min_price=request.min_price,
            max_price=request.max_price,
            tenant_id=getattr(self.vector_store, "tenant_id", None),
        )
        raw_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=min(fetch_k, total_in_store),
            where=where,
        )
        items, _, _ = filter_and_rank_results(
            raw_results=raw_results,
            max_distance=max_distance,
        )
        return [item.model_dump() for item in items]

    def retrieve_keyword(
        self,
        cleaned_query: str,
        request: SearchRequest,
        fetch_k: int,
    ) -> list[dict[str, Any]]:
        """Stage 5: Execute local BM25 keyword retrieval."""
        records = self.vector_store.get_all_products()
        return bm25_search(
            query=cleaned_query,
            records=records,
            top_k=fetch_k,
            category=request.category,
            available_only=request.available_only,
            min_price=request.min_price,
            max_price=request.max_price,
            tenant_id=getattr(self.vector_store, "tenant_id", None),
        )

    def fuse_results(
        self,
        dense_results: list[dict[str, Any]],
        keyword_results: list[dict[str, Any]],
        cfg: PipelineConfig,
        fetch_k: int,
    ) -> list[dict[str, Any]]:
        """Stage 6: Combine dense and keyword result sets when both are enabled."""
        if cfg.enable_dense and not cfg.enable_keyword:
            return dense_results[:fetch_k]
        if cfg.enable_keyword and not cfg.enable_dense:
            return keyword_results[:fetch_k]

        if cfg.fusion_method == "weighted":
            return weighted_score_fusion(
                semantic_results=dense_results,
                keyword_results=keyword_results,
                semantic_weight=cfg.semantic_weight,
                keyword_weight=cfg.keyword_weight,
                limit=fetch_k,
            )
        return reciprocal_rank_fusion(
            semantic_results=dense_results,
            keyword_results=keyword_results,
            rrf_k=cfg.rrf_k,
            semantic_weight=cfg.semantic_weight,
            keyword_weight=cfg.keyword_weight,
            limit=fetch_k,
        )

    def rerank_results(
        self,
        cleaned_query: str,
        candidates: list[dict[str, Any]],
        cfg: PipelineConfig,
    ) -> list[dict[str, Any]]:
        """Stage 7: Reorder candidates using the configured cross-encoder reranker."""
        if self.reranker_service is None:
            raise ValueError("Reranking is enabled, but reranker_service is not configured.")
        return self.reranker_service.rerank(
            query=cleaned_query,
            candidates=candidates,
            min_score=cfg.min_rerank_score,
        )

    def filter_and_paginate(
        self,
        results: list[dict[str, Any]],
        request: SearchRequest,
        cfg: PipelineConfig,
    ) -> list[dict[str, Any]]:
        """Stage 8: Apply final relevance filtering and pagination."""
        filtered: list[dict[str, Any]] = []
        for item in results:
            if (
                cfg.max_distance is not None
                and item.get("distance") is not None
                and item["distance"] > cfg.max_distance
            ):
                continue
            if (
                cfg.min_rerank_score is not None
                and item.get("rerank_score") is not None
                and item["rerank_score"] < cfg.min_rerank_score
            ):
                continue
            filtered.append(item)

        for index, item in enumerate(filtered, start=1):
            item["rank"] = index

        final_limit = request.limit if request.limit is not None else request.top_k
        if request.offset > 0:
            filtered = filtered[request.offset :]
        return filtered[:final_limit]

    def run(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        category: str | None = None,
        available_only: bool = False,
        min_price: float | None = None,
        max_price: float | None = None,
        offset: int = 0,
        limit: int | None = None,
        config_override: PipelineConfig | None = None,
    ) -> dict[str, Any]:
        """Execute all enabled stages in sequence and return results with stage telemetry."""
        cfg = config_override or self.config
        stages_executed: list[str] = []
        timings_ms: dict[str, float] = {}

        t0 = time.perf_counter()
        request = self.validate_query(
            query=query,
            top_k=top_k,
            category=category,
            available_only=available_only,
            min_price=min_price,
            max_price=max_price,
            max_distance=cfg.max_distance,
            offset=offset,
            limit=limit,
        )
        timings_ms["validate"] = round((time.perf_counter() - t0) * 1000.0, 3)
        stages_executed.append("validate")

        t0 = time.perf_counter()
        cleaned_query = self.preprocess(request.query)
        timings_ms["preprocess"] = round((time.perf_counter() - t0) * 1000.0, 3)
        stages_executed.append("preprocess")

        fetch_k = max(
            request.top_k * 2 if (cfg.enable_dense and cfg.enable_keyword) else request.top_k,
            cfg.candidate_k if cfg.enable_reranking else 0,
            request.offset + (request.limit or request.top_k),
        )

        dense_results: list[dict[str, Any]] = []
        if cfg.enable_dense:
            t0 = time.perf_counter()
            query_embedding = self.embed_query(cleaned_query)
            timings_ms["embed"] = round((time.perf_counter() - t0) * 1000.0, 3)
            stages_executed.append("embed")

            t0 = time.perf_counter()
            dense_results = self.retrieve_dense(
                query_embedding=query_embedding,
                request=request,
                fetch_k=fetch_k,
                max_distance=cfg.max_distance,
            )
            timings_ms["dense"] = round((time.perf_counter() - t0) * 1000.0, 3)
            stages_executed.append("dense")

        keyword_results: list[dict[str, Any]] = []
        if cfg.enable_keyword:
            t0 = time.perf_counter()
            keyword_results = self.retrieve_keyword(
                cleaned_query=cleaned_query,
                request=request,
                fetch_k=fetch_k,
            )
            timings_ms["keyword"] = round((time.perf_counter() - t0) * 1000.0, 3)
            stages_executed.append("keyword")

        t0 = time.perf_counter()
        candidates = self.fuse_results(dense_results, keyword_results, cfg, fetch_k)
        if cfg.enable_dense and cfg.enable_keyword:
            timings_ms[f"fusion:{cfg.fusion_method}"] = round(
                (time.perf_counter() - t0) * 1000.0, 3
            )
            stages_executed.append(f"fusion:{cfg.fusion_method}")

        if cfg.enable_reranking:
            t0 = time.perf_counter()
            candidates = self.rerank_results(cleaned_query, candidates, cfg)
            timings_ms["rerank"] = round((time.perf_counter() - t0) * 1000.0, 3)
            stages_executed.append("rerank")

        t0 = time.perf_counter()
        final_results = self.filter_and_paginate(candidates, request, cfg)
        timings_ms["filter_paginate"] = round((time.perf_counter() - t0) * 1000.0, 3)
        stages_executed.append("filter_paginate")

        return {
            "query": request.query,
            "cleaned_query": cleaned_query,
            "stages_executed": stages_executed,
            "stage_timings_ms": timings_ms,
            "total_candidates": len(candidates),
            "returned_count": len(final_results),
            "results": final_results,
        }
