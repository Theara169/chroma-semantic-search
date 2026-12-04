from pathlib import Path

import numpy as np
import pytest

from src.performance_benchmark import (
    benchmark_embedding_batches,
    benchmark_hnsw_configs,
    compute_ann_recall_at_k,
    exact_cosine_topk,
    generate_normalized_vectors,
    get_environment_info,
)


def test_environment_info_and_vector_normalization():
    env = get_environment_info()
    assert env["cpu_count"] >= 1
    assert "chromadb_version" in env

    vecs = generate_normalized_vectors(count=20, dim=384, seed=7)
    assert vecs.shape == (20, 384)
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_exact_cosine_topk_and_recall():
    corpus = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.8, 0.6],
        ],
        dtype=np.float32,
    )
    queries = np.array([[1.0, 0.0]], dtype=np.float32)

    indices, avg_ms = exact_cosine_topk(corpus, queries, k=2)
    assert indices == [[0, 2]]
    assert avg_ms >= 0.0

    recall = compute_ann_recall_at_k([["v0", "v2"]], [["v2", "v1"]])
    assert recall == pytest.approx(0.5)


def test_benchmark_hnsw_configs_isolated(tmp_path: Path):
    corpus = generate_normalized_vectors(count=60, dim=32, seed=1)
    queries = generate_normalized_vectors(count=5, dim=32, seed=2)
    configs = [{"max_neighbors": 8, "ef_construction": 32, "ef_search": 16}]

    report = benchmark_hnsw_configs(
        db_dir=tmp_path,
        corpus_vectors=corpus,
        query_vectors=queries,
        configs=configs,
        k=5,
    )
    assert report["num_vectors"] == 60
    assert report["dimensions"] == 32
    assert len(report["hnsw_results"]) == 1
    assert 0.0 <= report["hnsw_results"][0]["recall_at_k"] <= 1.0


def test_benchmark_embedding_batches_with_stub():
    class StubEmbedding:
        def generate_embeddings(self, texts: list[str], batch_size: int = 32):
            return [[0.0] * 4 for _ in texts]

    rows = benchmark_embedding_batches(StubEmbedding(), ["a", "b", "c", "d"], [1, 2])
    assert [r["batch_size"] for r in rows] == [1, 2]
    assert all(r["num_texts"] == 4 for r in rows)


def test_configurable_vector_store_hnsw_and_ef_search(tmp_path: Path):
    from src.vector_store import VectorStore

    store = VectorStore(
        path=str(tmp_path),
        collection_name="custom_hnsw",
        space="cosine",
        max_neighbors=16,
        ef_construction=100,
        ef_search=40,
    )
    cfg = store.get_index_config()
    assert cfg["space"] == "cosine"
    assert cfg["max_neighbors"] == 16
    assert cfg["ef_construction"] == 100
    assert cfg["ef_search"] == 40

    updated = store.update_ef_search(120)
    assert updated["ef_search"] == 120

    with pytest.raises(ValueError, match="Unsupported HNSW space"):
        VectorStore(path=str(tmp_path), collection_name="bad_space", space="manhattan")

    with pytest.raises(ValueError, match="max_neighbors"):
        VectorStore(path=str(tmp_path), collection_name="bad_m", max_neighbors=1)


def test_multi_scale_and_concurrent_benchmarks(tmp_path: Path):
    from src.performance_benchmark import (
        benchmark_concurrent_queries,
        benchmark_multi_scale,
    )
    from src.vector_store import VectorStore

    rows = benchmark_multi_scale(
        db_dir=tmp_path / "scale",
        sizes=[30, 60],
        dim=32,
        num_queries=5,
        k=5,
    )
    assert [r["num_vectors"] for r in rows] == [30, 60]
    assert all(r["qps"] > 0 for r in rows)

    store = VectorStore(path=str(tmp_path / "conc"), collection_name="conc_test")
    vecs = generate_normalized_vectors(count=20, dim=384, seed=5)
    store.collection.upsert(
        ids=[f"id_{i}" for i in range(20)],
        documents=[f"doc {i}" for i in range(20)],
        embeddings=vecs.tolist(),
    )
    queries = generate_normalized_vectors(count=8, dim=384, seed=6)
    conc = benchmark_concurrent_queries(store.collection, queries, k=5, max_workers=2)
    assert conc["num_queries"] == 8
    assert conc["qps"] > 0
