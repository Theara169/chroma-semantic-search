import logging
from typing import Literal

from pydantic import ValidationError

from src.config import DEFAULT_MAX_DISTANCE, DEFAULT_RERANK_CANDIDATES, DEFAULT_TOP_K
from src.embedding_service import EmbeddingService
from src.keyword_search import bm25_search, preprocess_query
from src.ranking_service import (
    RerankerService,
    build_where_filter,
    filter_and_rank_results,
    reciprocal_rank_fusion,
    weighted_score_fusion,
)
from src.schemas import SearchRequest, SearchResponse
from src.vector_store import VectorStore

logger = logging.getLogger(__name__)


class SearchService:
    """Coordinates query validation, embedding generation, retrieval, and ranking."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        reranker_service: RerankerService | None = None,
    ):
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.reranker_service = reranker_service

    def search(self, request: SearchRequest) -> SearchResponse:
        """Execute a validated semantic search and return a structured response."""
        total_in_store = self.vector_store.count()
        if total_in_store == 0:
            return SearchResponse(
                query=request.query,
                total_candidates=0,
                total_accepted=0,
                returned_count=0,
                offset=request.offset,
                limit=request.limit,
                max_distance=request.max_distance,
                results=[],
            )

        query_embedding = self.embedding_service.generate_embedding(request.query)

        where = build_where_filter(
            category=request.category,
            available_only=request.available_only,
            min_price=request.min_price,
            max_price=request.max_price,
            tenant_id=getattr(self.vector_store, "tenant_id", None),
        )

        # Ensure we fetch enough candidates to satisfy pagination, capped at store size
        needed_k = max(request.top_k, request.offset + (request.limit or 0))
        fetch_k = min(needed_k, total_in_store)

        raw_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=fetch_k,
            where=where,
        )

        ranked_items, total_candidates, total_accepted = filter_and_rank_results(
            raw_results=raw_results,
            max_distance=request.max_distance,
            offset=request.offset,
            limit=request.limit,
        )

        logger.debug(
            "Query='%s' candidates=%d accepted=%d returned=%d",
            request.query,
            total_candidates,
            total_accepted,
            len(ranked_items),
        )

        return SearchResponse(
            query=request.query,
            total_candidates=total_candidates,
            total_accepted=total_accepted,
            returned_count=len(ranked_items),
            offset=request.offset,
            limit=request.limit,
            max_distance=request.max_distance,
            results=ranked_items,
        )

    def search_products(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        category: str | None = None,
        available_only: bool = False,
        min_price: float | None = None,
        max_price: float | None = None,
        max_distance: float | None = DEFAULT_MAX_DISTANCE,
        offset: int = 0,
        limit: int | None = None,
    ) -> list[dict]:
        """Validate parameters, run search, and return structured result dictionaries."""
        try:
            request = SearchRequest(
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

        response = self.search(request)
        return [item.model_dump() for item in response.results]

    def keyword_search_products(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        category: str | None = None,
        available_only: bool = False,
        min_price: float | None = None,
        max_price: float | None = None,
    ) -> list[dict]:
        """Run local BM25 keyword search with metadata filtering."""
        try:
            request = SearchRequest(
                query=query,
                top_k=top_k,
                category=category,
                available_only=available_only,
                min_price=min_price,
                max_price=max_price,
            )
        except ValidationError as exc:
            raise ValueError(str(exc)) from exc

        records = self.vector_store.get_all_products()
        return bm25_search(
            query=preprocess_query(request.query),
            records=records,
            top_k=request.top_k,
            category=request.category,
            available_only=request.available_only,
            min_price=request.min_price,
            max_price=request.max_price,
            tenant_id=getattr(self.vector_store, "tenant_id", None),
        )

    def hybrid_search_products(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        category: str | None = None,
        available_only: bool = False,
        min_price: float | None = None,
        max_price: float | None = None,
        max_distance: float | None = DEFAULT_MAX_DISTANCE,
        fusion_method: Literal["rrf", "weighted"] = "rrf",
        rrf_k: int = 60,
        semantic_weight: float = 1.0,
        keyword_weight: float = 1.0,
        offset: int = 0,
        limit: int | None = None,
    ) -> list[dict]:
        """Combine semantic search and BM25 keyword search using RRF or weighted score fusion."""
        try:
            request = SearchRequest(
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

        cleaned_query = preprocess_query(request.query)
        candidate_k = max(request.top_k * 2, request.offset + (request.limit or request.top_k))

        semantic_results = [
            item.model_dump()
            for item in self.search(
                request.model_copy(
                    update={
                        "query": cleaned_query,
                        "top_k": candidate_k,
                        "offset": 0,
                        "limit": None,
                    }
                )
            ).results
        ]

        records = self.vector_store.get_all_products()
        keyword_results = bm25_search(
            query=cleaned_query,
            records=records,
            top_k=candidate_k,
            category=request.category,
            available_only=request.available_only,
            min_price=request.min_price,
            max_price=request.max_price,
            tenant_id=getattr(self.vector_store, "tenant_id", None),
        )

        final_limit = request.limit if request.limit is not None else request.top_k
        if fusion_method == "weighted":
            return weighted_score_fusion(
                semantic_results=semantic_results,
                keyword_results=keyword_results,
                semantic_weight=semantic_weight,
                keyword_weight=keyword_weight,
                offset=request.offset,
                limit=final_limit,
            )
        if fusion_method == "rrf":
            return reciprocal_rank_fusion(
                semantic_results=semantic_results,
                keyword_results=keyword_results,
                rrf_k=rrf_k,
                semantic_weight=semantic_weight,
                keyword_weight=keyword_weight,
                offset=request.offset,
                limit=final_limit,
            )
        raise ValueError(f"Unsupported fusion_method '{fusion_method}'. Expected 'rrf' or 'weighted'.")

    def reranked_search_products(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        candidate_k: int = DEFAULT_RERANK_CANDIDATES,
        use_hybrid: bool = True,
        category: str | None = None,
        available_only: bool = False,
        min_price: float | None = None,
        max_price: float | None = None,
        max_distance: float | None = DEFAULT_MAX_DISTANCE,
        min_rerank_score: float | None = None,
        offset: int = 0,
        limit: int | None = None,
    ) -> list[dict]:
        """Retrieve an initial candidate set, then reorder it with a cross-encoder reranker."""
        if self.reranker_service is None:
            raise ValueError("RerankerService is not configured on SearchService.")
        if candidate_k < 1:
            raise ValueError("candidate_k must be >= 1.")

        fetch_k = max(candidate_k, offset + (limit or top_k))
        if use_hybrid:
            candidates = self.hybrid_search_products(
                query=query,
                top_k=fetch_k,
                category=category,
                available_only=available_only,
                min_price=min_price,
                max_price=max_price,
                max_distance=max_distance,
            )
        else:
            candidates = self.search_products(
                query=query,
                top_k=fetch_k,
                category=category,
                available_only=available_only,
                min_price=min_price,
                max_price=max_price,
                max_distance=max_distance,
            )

        final_limit = limit if limit is not None else top_k
        return self.reranker_service.rerank(
            query=preprocess_query(query),
            candidates=candidates,
            min_score=min_rerank_score,
            offset=offset,
            limit=final_limit,
        )
