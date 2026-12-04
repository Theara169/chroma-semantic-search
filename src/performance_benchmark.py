import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import chromadb
import numpy as np


def get_environment_info() -> dict[str, Any]:
    """Record hardware and software environment details for benchmark reproducibility."""
    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count() or 1,
        "python_version": platform.python_version(),
        "chromadb_version": chromadb.__version__,
        "numpy_version": np.__version__,
    }


def generate_normalized_vectors(
    count: int,
    dim: int = 384,
    seed: int = 42,
) -> np.ndarray:
    """Generate deterministic L2-normalized vectors for ANN benchmarking."""
    rng = np.random.default_rng(seed)
    vectors = rng.standard_normal((count, dim), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def exact_cosine_topk(
    corpus_vectors: np.ndarray,
    query_vectors: np.ndarray,
    k: int = 10,
) -> tuple[list[list[int]], float]:
    """Compute exact brute-force cosine top-K indices and average latency (ms)."""
    latencies_ms: list[float] = []
    topk_indices: list[list[int]] = []

    for query in query_vectors:
        start = time.perf_counter()
        # Unit-normalized vectors: cosine similarity = dot product
        similarities = corpus_vectors @ query
        top_idx = np.argpartition(-similarities, k - 1)[:k]
        top_idx = top_idx[np.argsort(-similarities[top_idx])]
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        latencies_ms.append(elapsed_ms)
        topk_indices.append(top_idx.tolist())

    avg_ms = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
    return topk_indices, avg_ms


def compute_ann_recall_at_k(
    exact_ids: list[list[str]],
    ann_ids: list[list[str]],
) -> float:
    """Compute mean Recall@K of approximate results against exact top-K ground truth."""
    if not exact_ids:
        return 0.0

    recalls: list[float] = []
    for truth, approx in zip(exact_ids, ann_ids):
        if not truth:
            continue
        hits = len(set(truth) & set(approx))
        recalls.append(hits / len(truth))

    return sum(recalls) / len(recalls) if recalls else 0.0


def benchmark_hnsw_configs(
    db_dir: Path,
    corpus_vectors: np.ndarray,
    query_vectors: np.ndarray,
    configs: list[dict[str, int]],
    k: int = 10,
) -> dict[str, Any]:
    """Benchmark exact search vs multiple ChromaDB HNSW index configurations."""
    num_vectors = len(corpus_vectors)
    ids = [f"vec_{i:05d}" for i in range(num_vectors)]
    docs = [f"Synthetic product {i}" for i in range(num_vectors)]
    corpus_list = corpus_vectors.tolist()
    query_list = query_vectors.tolist()

    exact_indices, exact_avg_ms = exact_cosine_topk(corpus_vectors, query_vectors, k=k)
    exact_id_lists = [[ids[idx] for idx in row] for row in exact_indices]

    results: list[dict[str, Any]] = []

    for index, cfg in enumerate(configs):
        cfg_dir = db_dir / f"cfg_{index}"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(cfg_dir))

        collection_name = f"bench_hnsw_{index}"
        collection = client.get_or_create_collection(
            name=collection_name,
            configuration={
                "hnsw": {
                    "space": "cosine",
                    "max_neighbors": cfg["max_neighbors"],
                    "ef_construction": cfg["ef_construction"],
                    "ef_search": cfg["ef_search"],
                }
            },
        )

        build_start = time.perf_counter()
        batch_size = 500
        for start in range(0, num_vectors, batch_size):
            end = start + batch_size
            collection.upsert(
                ids=ids[start:end],
                documents=docs[start:end],
                embeddings=corpus_list[start:end],
            )
        build_time_s = time.perf_counter() - build_start

        query_latencies_ms: list[float] = []
        ann_id_lists: list[list[str]] = []
        for q_vec in query_list:
            q_start = time.perf_counter()
            res = collection.query(query_embeddings=[q_vec], n_results=k)
            query_latencies_ms.append((time.perf_counter() - q_start) * 1000.0)
            ann_id_lists.append(res["ids"][0])

        recall = compute_ann_recall_at_k(exact_id_lists, ann_id_lists)
        sorted_lat = sorted(query_latencies_ms)
        p95_idx = min(int(0.95 * len(sorted_lat)), len(sorted_lat) - 1)
        index_bytes = sum(
            p.stat().st_size for p in cfg_dir.rglob("*") if p.is_file()
        )

        results.append(
            {
                "max_neighbors": cfg["max_neighbors"],
                "ef_construction": cfg["ef_construction"],
                "ef_search": cfg["ef_search"],
                "build_time_s": round(build_time_s, 3),
                "avg_query_ms": round(sum(query_latencies_ms) / len(query_latencies_ms), 3),
                "p95_query_ms": round(sorted_lat[p95_idx], 3),
                "recall_at_k": round(recall, 4),
                "index_size_mb": round(index_bytes / (1024 * 1024), 3),
            }
        )

    return {
        "num_vectors": num_vectors,
        "dimensions": int(corpus_vectors.shape[1]),
        "num_queries": len(query_vectors),
        "k": k,
        "exact_avg_ms": round(exact_avg_ms, 4),
        "approx_memory_mb": round(corpus_vectors.nbytes / (1024 * 1024), 3),
        "hnsw_results": results,
    }


def benchmark_embedding_batches(
    embedding_service: Any,
    texts: list[str],
    batch_sizes: list[int],
) -> list[dict[str, Any]]:
    """Measure embedding inference time and throughput across batch sizes."""
    rows: list[dict[str, Any]] = []
    for batch_size in batch_sizes:
        start = time.perf_counter()
        embedding_service.generate_embeddings(texts, batch_size=batch_size)
        elapsed_s = time.perf_counter() - start
        rows.append(
            {
                "batch_size": batch_size,
                "num_texts": len(texts),
                "total_time_s": round(elapsed_s, 3),
                "texts_per_sec": round(len(texts) / max(elapsed_s, 1e-6), 2),
            }
        )
    return rows


def benchmark_concurrent_queries(
    collection: Any,
    query_vectors: np.ndarray,
    k: int = 10,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Measure concurrent query throughput (QPS) and latency using ThreadPoolExecutor."""
    query_list = query_vectors.tolist()

    def _run_one(q_vec: list[float]) -> float:
        start = time.perf_counter()
        collection.query(query_embeddings=[q_vec], n_results=k)
        return (time.perf_counter() - start) * 1000.0

    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        latencies_ms = list(executor.map(_run_one, query_list))
    wall_s = time.perf_counter() - wall_start

    sorted_lat = sorted(latencies_ms)
    p95_idx = min(int(0.95 * len(sorted_lat)), len(sorted_lat) - 1) if sorted_lat else 0
    return {
        "workers": max_workers,
        "num_queries": len(query_list),
        "total_time_s": round(wall_s, 4),
        "qps": round(len(query_list) / max(wall_s, 1e-6), 2),
        "avg_ms": round(sum(latencies_ms) / len(latencies_ms), 3) if latencies_ms else 0.0,
        "p95_ms": round(sorted_lat[p95_idx], 3) if sorted_lat else 0.0,
    }


def benchmark_multi_scale(
    db_dir: Path,
    sizes: list[int],
    dim: int = 384,
    num_queries: int = 30,
    k: int = 10,
) -> list[dict[str, Any]]:
    """Benchmark HNSW build time, query latency, QPS, recall, and size across dataset scales."""
    query_vectors = generate_normalized_vectors(count=num_queries, dim=dim, seed=99)
    rows: list[dict[str, Any]] = []

    for size in sizes:
        corpus = generate_normalized_vectors(count=size, dim=dim, seed=42)
        scale_dir = db_dir / f"scale_{size}"
        scale_dir.mkdir(parents=True, exist_ok=True)
        report = benchmark_hnsw_configs(
            db_dir=scale_dir,
            corpus_vectors=corpus,
            query_vectors=query_vectors,
            configs=[{"max_neighbors": 32, "ef_construction": 200, "ef_search": 100}],
            k=min(k, size),
        )
        hnsw = report["hnsw_results"][0]
        qps = round(1000.0 / max(hnsw["avg_query_ms"], 1e-6), 2)
        rows.append(
            {
                "num_vectors": size,
                "raw_vector_mb": report["approx_memory_mb"],
                "index_size_mb": hnsw["index_size_mb"],
                "build_time_s": hnsw["build_time_s"],
                "avg_query_ms": hnsw["avg_query_ms"],
                "p95_query_ms": hnsw["p95_query_ms"],
                "qps": qps,
                "recall_at_k": hnsw["recall_at_k"],
            }
        )
    return rows
