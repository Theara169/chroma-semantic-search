from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import ValidationError

from api.dependencies import get_search_service
from src.config import DEFAULT_MAX_DISTANCE, DEFAULT_TOP_K, MAX_TOP_K
from src.schemas import SearchRequest, SearchResponse, SearchResultItem
from src.search_service import SearchService

router = APIRouter(tags=["search"])


@router.get("/search", response_model=SearchResponse)
def search_products(
    q: str = Query(..., description="Natural-language search query"),
    top_k: int = Query(default=DEFAULT_TOP_K, ge=1, le=MAX_TOP_K),
    category: str | None = Query(default=None),
    available_only: bool = Query(default=False),
    min_price: float | None = Query(default=None, ge=0.0),
    max_price: float | None = Query(default=None, ge=0.0),
    max_distance: float | None = Query(default=DEFAULT_MAX_DISTANCE, ge=0.0, le=2.0),
    offset: int = Query(default=0, ge=0),
    limit: int | None = Query(default=None, ge=1, le=MAX_TOP_K),
    mode: Literal["semantic", "hybrid", "keyword", "reranked"] = Query(default="semantic"),
    search_service: SearchService = Depends(get_search_service),
) -> SearchResponse:
    """Search products using semantic, hybrid (RRF), or keyword (BM25) retrieval."""
    try:
        request = SearchRequest(
            query=q,
            top_k=top_k,
            category=category,
            available_only=available_only,
            min_price=min_price,
            max_price=max_price,
            max_distance=max_distance,
            offset=offset,
            limit=limit,
        )
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if mode == "semantic":
        return search_service.search(request)

    if mode == "reranked":
        items = search_service.reranked_search_products(
            query=request.query,
            top_k=request.top_k,
            category=request.category,
            available_only=request.available_only,
            min_price=request.min_price,
            max_price=request.max_price,
            max_distance=request.max_distance,
            offset=request.offset,
            limit=request.limit,
        )
    elif mode == "hybrid":
        items = search_service.hybrid_search_products(
            query=request.query,
            top_k=request.top_k,
            category=request.category,
            available_only=request.available_only,
            min_price=request.min_price,
            max_price=request.max_price,
            max_distance=request.max_distance,
            offset=request.offset,
            limit=request.limit,
        )
    else:
        items = search_service.keyword_search_products(
            query=request.query,
            top_k=request.top_k,
            category=request.category,
            available_only=request.available_only,
            min_price=request.min_price,
            max_price=request.max_price,
        )

    result_items = [
        SearchResultItem(
            rank=item["rank"],
            id=item["id"],
            document=item["document"],
            metadata=item["metadata"],
            distance=item["distance"] if item.get("distance") is not None else 1.0,
            similarity=item["similarity"] if item.get("similarity") is not None else 0.0,
        )
        for item in items
    ]
    return SearchResponse(
        query=request.query,
        total_candidates=len(result_items),
        total_accepted=len(result_items),
        returned_count=len(result_items),
        offset=request.offset,
        limit=request.limit,
        max_distance=request.max_distance,
        results=result_items,
    )
