from fastapi import APIRouter, Depends, HTTPException, status

from api.dependencies import get_ingestion_service, get_vector_store
from src.ingestion_service import IngestionService
from src.schemas import DeleteResponse, ProductCreate, ProductResponse, ProductUpdate
from src.vector_store import VectorStore

router = APIRouter(prefix="/products", tags=["products"])


def _extract_description(document: str) -> str:
    marker = "Description: "
    if marker in document:
        return document.split(marker, 1)[1]
    return document


def _to_product_response(product_id: str, raw: dict) -> ProductResponse:
    document = raw["documents"][0]
    metadata = raw["metadatas"][0]
    return ProductResponse(
        id=product_id,
        name=metadata["name"],
        description=_extract_description(document),
        price=float(metadata["price"]),
        category=metadata["category"],
        available=bool(metadata["available"]),
        document=document,
    )


@router.get("/{product_id}", response_model=ProductResponse)
def get_product(
    product_id: str,
    vector_store: VectorStore = Depends(get_vector_store),
) -> ProductResponse:
    """Retrieve a single product by ID."""
    raw = vector_store.get_product(product_id)
    if not raw.get("ids"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Product '{product_id}' not found.",
        )
    return _to_product_response(product_id, raw)


@router.post("", response_model=ProductResponse, status_code=status.HTTP_201_CREATED)
def create_product(
    payload: ProductCreate,
    vector_store: VectorStore = Depends(get_vector_store),
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> ProductResponse:
    """Create a new product and generate its embedding."""
    existing = vector_store.get_product(payload.id)
    if existing.get("ids"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Product '{payload.id}' already exists.",
        )

    ingestion_service.ingest_products([payload.model_dump()])
    created = vector_store.get_product(payload.id)
    return _to_product_response(payload.id, created)


@router.put("/{product_id}", response_model=ProductResponse)
def update_product(
    product_id: str,
    payload: ProductUpdate,
    vector_store: VectorStore = Depends(get_vector_store),
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> ProductResponse:
    """Update an existing product; re-embeds only if searchable text changes."""
    existing = vector_store.get_product(product_id)
    if not existing.get("ids"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Product '{product_id}' not found.",
        )

    current = _to_product_response(product_id, existing)
    merged = {
        "id": product_id,
        "name": payload.name if payload.name is not None else current.name,
        "description": (
            payload.description if payload.description is not None else current.description
        ),
        "price": payload.price if payload.price is not None else current.price,
        "category": payload.category if payload.category is not None else current.category,
        "available": (
            payload.available if payload.available is not None else current.available
        ),
    }

    ingestion_service.ingest_products([merged])
    updated = vector_store.get_product(product_id)
    return _to_product_response(product_id, updated)


@router.delete("/{product_id}", response_model=DeleteResponse)
def delete_product(
    product_id: str,
    vector_store: VectorStore = Depends(get_vector_store),
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> DeleteResponse:
    """Delete a product by ID."""
    existing = vector_store.get_product(product_id)
    if not existing.get("ids"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Product '{product_id}' not found.",
        )

    ingestion_service.delete_product(product_id)
    return DeleteResponse(deleted=True, id=product_id)
