from fastapi import APIRouter, Depends, Request

from api.dependencies import get_vector_store
from src.schemas import HealthResponse
from src.vector_store import VectorStore

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    request: Request,
    vector_store: VectorStore = Depends(get_vector_store),
) -> HealthResponse:
    """Return service health, collection count, model info, HNSW config, and cache stats."""
    embedding_service = getattr(request.app.state, "embedding_service", None)
    return HealthResponse(
        status="ok",
        collection_name=vector_store.collection.name,
        product_count=vector_store.count(),
        embedding_model=(
            embedding_service.get_model_info()
            if embedding_service is not None and hasattr(embedding_service, "get_model_info")
            else None
        ),
        index_config=(
            vector_store.get_index_config()
            if hasattr(vector_store, "get_index_config")
            else None
        ),
        cache_stats=(
            embedding_service.get_cache_stats()
            if embedding_service is not None and hasattr(embedding_service, "get_cache_stats")
            else None
        ),
    )


@router.get("/metrics")
def get_metrics(request: Request) -> dict:
    """Return retrieval, latency, ingestion, and memory observability metrics."""
    collector = getattr(request.app.state, "metrics_collector", None)
    if collector is None:
        return {"status": "metrics_not_initialized"}
    return collector.snapshot()
