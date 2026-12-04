from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from src.config import DEFAULT_MAX_DISTANCE, DEFAULT_TOP_K, MAX_TOP_K


class SearchRequest(BaseModel):
    """Validated search request parameters."""

    query: str
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=MAX_TOP_K)
    category: str | None = None
    available_only: bool = False
    min_price: float | None = Field(default=None, ge=0.0)
    max_price: float | None = Field(default=None, ge=0.0)
    max_distance: float | None = Field(default=DEFAULT_MAX_DISTANCE, ge=0.0, le=2.0)
    offset: int = Field(default=0, ge=0)
    limit: int | None = Field(default=None, ge=1, le=MAX_TOP_K)

    @field_validator("query")
    @classmethod
    def validate_query_not_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Search query cannot be empty.")
        return stripped

    @field_validator("category")
    @classmethod
    def normalize_category(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @model_validator(mode="after")
    def validate_price_range(self) -> "SearchRequest":
        if (
            self.min_price is not None
            and self.max_price is not None
            and self.min_price > self.max_price
        ):
            raise ValueError("min_price cannot be greater than max_price.")
        return self


class SearchResultItem(BaseModel):
    """Structured representation of a single ranked search result."""

    rank: int = Field(ge=1)
    id: str
    document: str
    metadata: dict[str, Any]
    distance: float
    similarity: float


class SearchResponse(BaseModel):
    """Structured search response with pagination and filtering metadata."""

    query: str
    total_candidates: int = Field(ge=0)
    total_accepted: int = Field(ge=0)
    returned_count: int = Field(ge=0)
    offset: int = Field(ge=0)
    limit: int | None = None
    max_distance: float | None = None
    results: list[SearchResultItem]


class ProductCreate(BaseModel):
    """Validated payload for creating a product."""

    id: str
    name: str
    description: str
    price: float = Field(ge=0.0)
    category: str
    available: bool = True

    @field_validator("id", "name", "description", "category")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be empty.")
        return stripped


class ProductUpdate(BaseModel):
    """Validated payload for updating an existing product."""

    name: str | None = None
    description: str | None = None
    price: float | None = Field(default=None, ge=0.0)
    category: str | None = None
    available: bool | None = None

    @field_validator("name", "description", "category")
    @classmethod
    def validate_optional_non_empty(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be empty.")
        return stripped


class ProductResponse(BaseModel):
    """Public API representation of a stored product."""

    id: str
    name: str
    description: str
    price: float
    category: str
    available: bool
    document: str


class HealthResponse(BaseModel):
    """Health check response with model, index, and cache observability."""

    status: str
    collection_name: str
    product_count: int = Field(ge=0)
    embedding_model: dict[str, Any] | None = None
    index_config: dict[str, Any] | None = None
    cache_stats: dict[str, Any] | None = None


class IngestionJobResponse(BaseModel):
    """Status response for background batch ingestion jobs."""

    job_id: str
    status: str
    submitted_count: int = Field(ge=0)
    summary: dict[str, int] | None = None
    error: str | None = None


class DeleteResponse(BaseModel):
    """Response returned after deleting a product."""

    deleted: bool
    id: str
