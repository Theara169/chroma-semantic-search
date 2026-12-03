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
