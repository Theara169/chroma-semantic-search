from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from api.routes.health import health_check
from api.routes.products import (
    _run_background_ingestion,
    create_product,
    delete_product,
    get_product,
    update_product,
)
from api.routes.search import search_products
from scripts.backup_database import create_backup, restore_backup
from src.embedding_service import EmbeddingService
from src.ingestion_service import IngestionService, load_products_from_json
from src.ranking_service import RerankerService
from src.schemas import ProductCreate, ProductUpdate
from src.search_service import SearchService
from src.vector_store import VectorStore


@pytest.fixture(scope="module")
def embedding_service() -> EmbeddingService:
    return EmbeddingService()


@pytest.fixture
def isolated_services(
    tmp_path: Path,
    monkeypatch,
    embedding_service: EmbeddingService,
):
    monkeypatch.setattr("src.vector_store.DATABASE_PATH", str(tmp_path))
    vector_store = VectorStore()
    ingestion_service = IngestionService(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )
    ingestion_service.ingest_products(load_products_from_json())

    class StubCrossEncoder:
        def predict(self, pairs):
            return [9.0 if "Iced Latte" in doc else 1.0 for _, doc in pairs]

    search_service = SearchService(
        embedding_service=embedding_service,
        vector_store=vector_store,
        reranker_service=RerankerService(model=StubCrossEncoder()),
    )
    return vector_store, ingestion_service, search_service


def test_health_route_direct(isolated_services, embedding_service):
    vector_store, _, _ = isolated_services
    fake_request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(embedding_service=embedding_service))
    )
    res = health_check(request=fake_request, vector_store=vector_store)
    assert res.status == "ok"
    assert res.collection_name == "coffee_products"
    assert res.product_count == 8
    assert res.embedding_model is not None
    assert res.embedding_model["dimension"] == 384
    assert res.cache_stats is not None
    assert res.index_config is not None
    assert res.index_config["space"] == "cosine"


def test_search_route_direct_modes_and_errors(isolated_services):
    _, _, search_service = isolated_services

    sem = search_products(
        q="cold coffee with milk",
        top_k=3,
        category=None,
        available_only=False,
        min_price=None,
        max_price=None,
        max_distance=0.80,
        offset=0,
        limit=None,
        mode="semantic",
        search_service=search_service,
    )
    assert sem.returned_count == 3
    assert sem.results[0].rank == 1

    hyb = search_products(
        q="Iced Latte",
        top_k=5,
        category="cold_coffee",
        available_only=True,
        min_price=None,
        max_price=4.0,
        max_distance=0.80,
        offset=0,
        limit=None,
        mode="hybrid",
        search_service=search_service,
    )
    assert hyb.results[0].id == "coffee_002"

    empty = search_products(
        q="I want to buy a laptop",
        top_k=5,
        category=None,
        available_only=False,
        min_price=None,
        max_price=None,
        max_distance=0.80,
        offset=0,
        limit=None,
        mode="semantic",
        search_service=search_service,
    )
    assert empty.returned_count == 0

    with pytest.raises(HTTPException) as exc_info:
        search_products(
            q="   ",
            top_k=5,
            category=None,
            available_only=False,
            min_price=None,
            max_price=None,
            max_distance=0.80,
            offset=0,
            limit=None,
            mode="semantic",
            search_service=search_service,
        )
    assert exc_info.value.status_code == 422


def test_products_routes_direct_crud(isolated_services):
    vector_store, ingestion_service, _ = isolated_services

    existing = get_product("coffee_001", vector_store=vector_store)
    assert existing.name == "Cappuccino"

    with pytest.raises(HTTPException) as not_found:
        get_product("coffee_999", vector_store=vector_store)
    assert not_found.value.status_code == 404

    payload = ProductCreate(
        id="coffee_009",
        name="Matcha Latte",
        description="Japanese green tea whisked with steamed milk.",
        price=4.25,
        category="tea",
        available=True,
    )
    created = create_product(
        payload=payload,
        vector_store=vector_store,
        ingestion_service=ingestion_service,
    )
    assert created.id == "coffee_009"

    with pytest.raises(HTTPException) as conflict:
        create_product(
            payload=payload,
            vector_store=vector_store,
            ingestion_service=ingestion_service,
        )
    assert conflict.value.status_code == 409

    updated = update_product(
        product_id="coffee_009",
        payload=ProductUpdate(price=4.5, available=False),
        vector_store=vector_store,
        ingestion_service=ingestion_service,
    )
    assert updated.price == 4.5
    assert updated.available is False

    deleted = delete_product(
        product_id="coffee_009",
        vector_store=vector_store,
        ingestion_service=ingestion_service,
    )
    assert deleted.deleted is True
    assert deleted.id == "coffee_009"

    with pytest.raises(HTTPException) as del_missing:
        delete_product(
            product_id="coffee_009",
            vector_store=vector_store,
            ingestion_service=ingestion_service,
        )
    assert del_missing.value.status_code == 404


def test_reranked_search_background_ingest_and_backup(isolated_services, tmp_path: Path):
    vector_store, ingestion_service, search_service = isolated_services

    reranked = search_products(
        q="cold coffee with milk",
        top_k=3,
        category=None,
        available_only=False,
        min_price=None,
        max_price=None,
        max_distance=0.80,
        offset=0,
        limit=None,
        mode="reranked",
        search_service=search_service,
    )
    assert reranked.results[0].id == "coffee_002"

    jobs = {"job1": {"job_id": "job1", "status": "queued", "submitted_count": 1, "summary": None, "error": None}}
    _run_background_ingestion(
        "job1",
        [
            {
                "id": "coffee_010",
                "name": "Flat White",
                "description": "Velvety microfoam over double espresso.",
                "price": 3.8,
                "category": "hot_coffee",
                "available": True,
            }
        ],
        ingestion_service,
        jobs,
    )
    assert jobs["job1"]["status"] == "completed"
    assert jobs["job1"]["summary"]["inserted"] == 1

    # Test backup and restore round-trip on a sample directory
    src_dir = tmp_path / "db_src"
    src_dir.mkdir()
    (src_dir / "marker.txt").write_text("chroma-data", encoding="utf-8")
    archive = create_backup(src_dir, tmp_path / "backups")
    assert archive.exists()

    restore_dir = tmp_path / "db_restored"
    restore_backup(archive, restore_dir)
    assert (restore_dir / "marker.txt").read_text(encoding="utf-8") == "chroma-data"
