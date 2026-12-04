from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from src.ingestion_service import IngestionService
from src.resilience import check_model_compatibility, retry_with_backoff
from src.vector_store import VectorStore


class FastStubEmbedding:
    model_name = "stub-embed"
    model_version = "v1"

    def generate_embeddings(self, texts: list[str], batch_size: int = 32):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


def test_retry_with_backoff_succeeds_and_exhausts():
    attempts = 0

    def flaky():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("transient glitch")
        return "ok"

    assert retry_with_backoff(flaky, max_retries=3, base_delay_s=0.001) == "ok"
    assert attempts == 3

    def always_fail():
        raise OSError("disk unavailable")

    with pytest.raises(OSError, match="disk unavailable"):
        retry_with_backoff(always_fail, max_retries=1, base_delay_s=0.001)


def test_concurrent_ingestion_and_model_compatibility(tmp_path: Path):
    store = VectorStore(path=str(tmp_path), collection_name="rel_test")
    emb = FastStubEmbedding()
    service = IngestionService(embedding_service=emb, vector_store=store)

    def _worker(worker_id: int) -> dict[str, int]:
        batch = [
            {
                "id": f"prod_{worker_id}_{i}",
                "name": f"Product {worker_id}-{i}",
                "description": f"Desc {worker_id}-{i}",
                "price": 3.0 + i,
                "category": "hot_coffee",
                "available": True,
            }
            for i in range(4)
        ]
        return service.ingest_products(batch)

    with ThreadPoolExecutor(max_workers=4) as executor:
        summaries = list(executor.map(_worker, range(4)))

    assert sum(s["inserted"] for s in summaries) == 16
    assert store.count() == 16

    ok_compat = check_model_compatibility(store, "stub-embed", "v1")
    assert ok_compat["compatible"] is True
    assert ok_compat["total_records"] == 16

    bad_compat = check_model_compatibility(store, "stub-embed", "v2")
    assert bad_compat["compatible"] is False
    assert len(bad_compat["mismatched_ids"]) == 16
