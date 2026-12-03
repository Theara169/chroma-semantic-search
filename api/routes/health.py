from fastapi import APIRouter, Depends

from api.dependencies import get_vector_store
from src.schemas import HealthResponse
from src.vector_store import VectorStore

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(vector_store: VectorStore = Depends(get_vector_store)) -> HealthResponse:
    """Return service health and current vector collection count."""
    return HealthResponse(
        status="ok",
        collection_name=vector_store.collection.name,
        product_count=vector_store.count(),
    )
