import argparse
import sys
import tempfile
import time
from pathlib import Path

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from src.performance_benchmark import (
    exact_cosine_topk,
    generate_normalized_vectors,
    get_environment_info,
)


def _pct(sorted_vals: list[float], p: float) -> float:
    idx = min(int((p / 100.0) * len(sorted_vals)), len(sorted_vals) - 1)
    return round(sorted_vals[idx], 3)


def run_scale_point(db_dir: Path, num_vectors: int, dim: int = 384, num_queries: int = 20, k: int = 10) -> dict:
    corpus = generate_normalized_vectors(count=num_vectors, dim=dim, seed=42)
    queries = generate_normalized_vectors(count=num_queries, dim=dim, seed=99)

    exact_indices, exact_avg_ms = exact_cosine_topk(corpus, queries, k=k)
    exact_id_lists = [[f"v_{idx:06d}" for idx in row] for row in exact_indices]

    scale_dir = db_dir / f"scale_{num_vectors}"
    scale_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(scale_dir))
    col = client.get_or_create_collection(
        name=f"bench_{num_vectors}",
        configuration={
            "hnsw": {
                "space": "cosine",
                "max_neighbors": 32,
                "ef_construction": 200,
                "ef_search": 100,
            }
        },
    )

    build_start = time.perf_counter()
    batch_size = 5000
    for start in range(0, num_vectors, batch_size):
        end = min(start + batch_size, num_vectors)
        ids = [f"v_{i:06d}" for i in range(start, end)]
        docs = [f"vec {i}" for i in range(start, end)]
        col.upsert(ids=ids, documents=docs, embeddings=corpus[start:end].tolist())
    build_s = time.perf_counter() - build_start

    latencies_ms: list[float] = []
    recalls: list[float] = []
    precisions: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []

    for q_vec, truth_ids in zip(queries.tolist(), exact_id_lists):
        q_start = time.perf_counter()
        res = col.query(query_embeddings=[q_vec], n_results=k)
        latencies_ms.append((time.perf_counter() - q_start) * 1000.0)
        retrieved_ids = res["ids"][0]

        recalls.append(recall_at_k(retrieved_ids, truth_ids, k))
        precisions.append(precision_at_k(retrieved_ids, truth_ids, k))
        mrrs.append(reciprocal_rank(retrieved_ids, truth_ids, k))
        ndcgs.append(ndcg_at_k(retrieved_ids, truth_ids, k))

    sorted_lat = sorted(latencies_ms)
    index_bytes = sum(p.stat().st_size for p in scale_dir.rglob("*") if p.is_file())

    return {
        "num_vectors": num_vectors,
        "raw_mb": round(corpus.nbytes / (1024 * 1024), 2),
        "index_mb": round(index_bytes / (1024 * 1024), 2),
        "build_s": round(build_s, 3),
        "exact_avg_ms": round(exact_avg_ms, 3),
        "p50_ms": _pct(sorted_lat, 50),
        "p95_ms": _pct(sorted_lat, 95),
        "p99_ms": _pct(sorted_lat, 99),
        "recall_at_10": round(sum(recalls) / len(recalls), 4),
        "precision_at_10": round(sum(precisions) / len(precisions), 4),
        "mrr": round(sum(mrrs) / len(mrrs), 4),
        "ndcg_at_10": round(sum(ndcgs) / len(ndcgs), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 8: Large-scale HNSW benchmark.")
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[1000, 10000, 100000],
        help="Dataset sizes to benchmark.",
    )
    args = parser.parse_args()

    env = get_environment_info()
    print("\n" + "=" * 116)
    print("STAGE 8: LARGE-SCALE BENCHMARKING (384 dims, M=32, ef_construction=200, ef_search=100, K=10)")
    print("=" * 116)
    print(
        f"OS={env['os']} | Processor={env['processor']} | CPUs={env['cpu_count']} | "
        f"Python={env['python_version']} | ChromaDB={env['chromadb_version']}"
    )
    print("-" * 116)
    print(
        f"{'Vectors':>8} | {'Raw(MB)':>7} | {'Idx(MB)':>7} | {'Build(s)':>8} | "
        f"{'Exact(ms)':>9} | {'P50(ms)':>7} | {'P95(ms)':>7} | {'P99(ms)':>7} | "
        f"{'R@10':>6} | {'P@10':>6} | {'MRR':>6} | {'NDCG@10':>7}"
    )
    print("-" * 116)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        for size in args.sizes:
            row = run_scale_point(Path(tmp_dir), num_vectors=size)
            print(
                f"{row['num_vectors']:>8} | {row['raw_mb']:>7.2f} | {row['index_mb']:>7.2f} | "
                f"{row['build_s']:>8.3f} | {row['exact_avg_ms']:>9.3f} | "
                f"{row['p50_ms']:>7.3f} | {row['p95_ms']:>7.3f} | {row['p99_ms']:>7.3f} | "
                f"{row['recall_at_10']:>6.4f} | {row['precision_at_10']:>6.4f} | "
                f"{row['mrr']:>6.4f} | {row['ndcg_at_10']:>7.4f}"
            )
    print("=" * 116)


if __name__ == "__main__":
    main()
