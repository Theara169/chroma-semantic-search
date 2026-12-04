import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from api.routes.health import router as health_router
from api.routes.products import router as products_router
from api.routes.search import router as search_router
from src.config import RERANKER_ENABLED
from src.embedding_service import EmbeddingService
from src.ingestion_service import IngestionService
from src.logging_config import configure_logging
from src.observability import MetricsCollector
from src.ranking_service import RerankerService
from src.search_service import SearchService
from src.vector_store import VectorStore

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize logging, embedding model, vector store, and services once per app lifecycle."""
    configure_logging()
    logger.info("Starting Semantic Product Search API...")

    embedding_service = EmbeddingService()
    vector_store = VectorStore()
    reranker_service = RerankerService() if RERANKER_ENABLED else None
    app.state.embedding_service = embedding_service
    app.state.vector_store = vector_store
    app.state.reranker_service = reranker_service
    app.state.ingestion_jobs = {}
    app.state.metrics_collector = MetricsCollector()
    app.state.ingestion_service = IngestionService(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )
    app.state.search_service = SearchService(
        embedding_service=embedding_service,
        vector_store=vector_store,
        reranker_service=reranker_service,
    )
    logger.info("API startup complete. Collection='%s'", vector_store.collection.name)
    yield
    logger.info("Shutting down Semantic Product Search API.")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Semantic Product Search API",
        description="Production-oriented semantic, hybrid, and metadata-filtered product search powered by ChromaDB and Sentence Transformers.",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
        logger.warning("Validation error on %s %s: %s", request.method, request.url.path, exc)
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    app.include_router(health_router)
    app.include_router(search_router)
    app.include_router(products_router)

    @app.get("/", tags=["root"])
    def root() -> dict:
        """Root endpoint with API overview and documentation links."""
        return {
            "service": "Semantic Product Search API",
            "status": "running",
            "docs": "/docs",
            "health": "/health",
            "search": "/search?q=cold+coffee+with+milk",
        }

    return app


app = create_app()
