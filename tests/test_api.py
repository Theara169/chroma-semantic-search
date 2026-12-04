from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.ingestion_service import load_products_from_json


@pytest.fixture(scope="module")
def api_client(tmp_path_factory):
    tmp_dir: Path = tmp_path_factory.mktemp("chroma_api_test")
    mp = pytest.MonkeyPatch()
    mp.setattr("src.vector_store.DATABASE_PATH", str(tmp_dir))

    app = create_app()
    try:
        with TestClient(app) as client:
            app.state.ingestion_service.ingest_products(load_products_from_json())
            yield client
    finally:
        mp.undo()


def test_health_endpoint(api_client: TestClient):
    root_res = api_client.get("/")
    assert root_res.status_code == 200
    assert root_res.json()["docs"] == "/docs"

    res = api_client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["collection_name"] == "coffee_products"
    assert body["product_count"] == 8


def test_search_endpoint_modes_and_validation(api_client: TestClient):
    res = api_client.get("/search", params={"q": "cold coffee with milk", "top_k": 3})
    assert res.status_code == 200
    body = res.json()
    assert body["returned_count"] == 3
    assert body["results"][0]["rank"] == 1

    hybrid = api_client.get(
        "/search",
        params={
            "q": "Iced Latte",
            "mode": "hybrid",
            "category": "cold_coffee",
            "available_only": "true",
            "max_price": 4.0,
        },
    )
    assert hybrid.status_code == 200
    assert hybrid.json()["results"][0]["id"] == "coffee_002"

    unrelated = api_client.get("/search", params={"q": "I want to buy a laptop"})
    assert unrelated.status_code == 200
    assert unrelated.json()["returned_count"] == 0

    invalid = api_client.get("/search", params={"q": "   "})
    assert invalid.status_code == 422


def test_product_crud_lifecycle(api_client: TestClient):
    get_res = api_client.get("/products/coffee_001")
    assert get_res.status_code == 200
    assert get_res.json()["name"] == "Cappuccino"

    assert api_client.get("/products/coffee_999").status_code == 404

    new_product = {
        "id": "coffee_009",
        "name": "Matcha Latte",
        "description": "Japanese green tea whisked with steamed milk.",
        "price": 4.25,
        "category": "tea",
        "available": True,
    }
    create_res = api_client.post("/products", json=new_product)
    assert create_res.status_code == 201
    assert create_res.json()["id"] == "coffee_009"

    dup_res = api_client.post("/products", json=new_product)
    assert dup_res.status_code == 409

    put_res = api_client.put("/products/coffee_009", json={"price": 4.5, "available": False})
    assert put_res.status_code == 200
    assert put_res.json()["price"] == 4.5
    assert put_res.json()["available"] is False
    assert put_res.json()["name"] == "Matcha Latte"

    assert api_client.put("/products/coffee_999", json={"price": 1.0}).status_code == 404

    del_res = api_client.delete("/products/coffee_009")
    assert del_res.status_code == 200
    assert del_res.json() == {"deleted": True, "id": "coffee_009"}

    assert api_client.delete("/products/coffee_009").status_code == 404
