from fastapi import Request

from src.embedding_service import EmbeddingService
from src.ingestion_service import IngestionService
from src.search_service import SearchService
from src.vector_store import VectorStore


def get_embedding_service(request: Request) -> EmbeddingService:
    """Provide the application-scoped EmbeddingService instance."""
    return request.app.state.embedding_service


def get_vector_store(request: Request) -> VectorStore:
    """Provide the application-scoped VectorStore instance."""
    return request.app.state.vector_store


def get_search_service(request: Request) -> SearchService:
    """Provide the application-scoped SearchService instance."""
    return request.app.state.search_service


def get_ingestion_service(request: Request) -> IngestionService:
    """Provide the application-scoped IngestionService instance."""
    return request.app.state.ingestion_service
