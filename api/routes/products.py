import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status

from api.dependencies import get_ingestion_service, get_vector_store
from src.ingestion_service import IngestionService
from src.schemas import (
    DeleteResponse,
    IngestionJobResponse,
    ProductCreate,
    ProductResponse,
    ProductUpdate,
)
from src.vector_store import VectorStore

router = APIRouter(prefix="/products", tags=["products"])


def _run_background_ingestion(
    job_id: str,
    products: list[dict],
    ingestion_service: IngestionService,
    jobs_store: dict[str, dict],
) -> None:
    jobs_store[job_id]["status"] = "running"
    try:
        summary = ingestion_service.ingest_products(products)
        jobs_store[job_id]["status"] = "completed"
        jobs_store[job_id]["summary"] = summary
    except Exception as exc:
        jobs_store[job_id]["status"] = "failed"
        jobs_store[job_id]["error"] = str(exc)


@router.post(
    "/ingest",
    response_model=IngestionJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def ingest_products_background(
    payload: list[ProductCreate],
    background_tasks: BackgroundTasks,
    request: Request,
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> IngestionJobResponse:
    """Queue a batch product ingestion job to run in the background."""
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Product list cannot be empty.",
        )

    jobs_store = getattr(request.app.state, "ingestion_jobs", None)
    if jobs_store is None:
        request.app.state.ingestion_jobs = {}
        jobs_store = request.app.state.ingestion_jobs

    job_id = uuid.uuid4().hex[:12]
    jobs_store[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "submitted_count": len(payload),
        "summary": None,
        "error": None,
    }
    background_tasks.add_task(
        _run_background_ingestion,
        job_id,
        [item.model_dump() for item in payload],
        ingestion_service,
        jobs_store,
    )
    return IngestionJobResponse(**jobs_store[job_id])


@router.get("/ingest/{job_id}", response_model=IngestionJobResponse)
def get_ingestion_job_status(job_id: str, request: Request) -> IngestionJobResponse:
    """Check the status and summary of a background ingestion job."""
    jobs_store = getattr(request.app.state, "ingestion_jobs", {})
    if job_id not in jobs_store:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ingestion job '{job_id}' not found.",
        )
    return IngestionJobResponse(**jobs_store[job_id])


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
