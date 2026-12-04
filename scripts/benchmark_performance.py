import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embedding_service import EmbeddingService
from src.ingestion_service import build_searchable_text, load_products_from_json
from src.performance_benchmark import (
    benchmark_embedding_batches,
    benchmark_hnsw_configs,
    generate_normalized_vectors,
    get_environment_info,
)


def main() -> None:
    env = get_environment_info()
    print("\n" + "=" * 88)
    print("STAGE 6: ENVIRONMENT & DATASET CHARACTERISTICS")
    print("=" * 88)
    for key, value in env.items():
        print(f"  {key}: {value}")

    # 1. HNSW vs Exact Search benchmark (1,500 vectors x 384 dims, 50 queries)
    corpus = generate_normalized_vectors(count=1500, dim=384, seed=42)
    queries = generate_normalized_vectors(count=50, dim=384, seed=99)
    configs = [
        {"max_neighbors": 8, "ef_construction": 50, "ef_search": 20},
        {"max_neighbors": 16, "ef_construction": 100, "ef_search": 50},
        {"max_neighbors": 32, "ef_construction": 200, "ef_search": 100},
        {"max_neighbors": 48, "ef_construction": 200, "ef_search": 200},
    ]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        hnsw_report = benchmark_hnsw_configs(
            db_dir=Path(tmp_dir),
            corpus_vectors=corpus,
            query_vectors=queries,
            configs=configs,
            k=10,
        )

    print(
        f"\nDataset: {hnsw_report['num_vectors']} vectors x {hnsw_report['dimensions']} dims "
        f"(raw float32 memory: {hnsw_report['approx_memory_mb']} MB), "
        f"{hnsw_report['num_queries']} queries, K={hnsw_report['k']}"
    )
    print(f"Exact Brute-Force NumPy Avg Latency: {hnsw_report['exact_avg_ms']} ms")
    print("-" * 88)
    print(
        f"{'M (max_nb)':>10} | {'ef_const':>8} | {'ef_search':>9} | "
        f"{'Build(s)':>8} | {'Avg(ms)':>8} | {'P95(ms)':>8} | {'Recall@10':>9} | {'Size(MB)':>8}"
    )
    print("-" * 99)
    for row in hnsw_report["hnsw_results"]:
        print(
            f"{row['max_neighbors']:>10} | {row['ef_construction']:>8} | {row['ef_search']:>9} | "
            f"{row['build_time_s']:>8.3f} | {row['avg_query_ms']:>8.3f} | "
            f"{row['p95_query_ms']:>8.3f} | {row['recall_at_k']:>9.4f} | {row['index_size_mb']:>8.3f}"
        )

    # 2. Batch embedding generation benchmark
    products = load_products_from_json()
    base_texts = [build_searchable_text(p) for p in products]
    texts = (base_texts * 8)[:64]

    embedding_service = EmbeddingService()
    batch_rows = benchmark_embedding_batches(
        embedding_service=embedding_service,
        texts=texts,
        batch_sizes=[1, 8, 32, 64],
    )

    print("\n" + "=" * 88)
    print("BATCH EMBEDDING INFERENCE THROUGHPUT (64 product texts)")
    print("=" * 88)
    print(f"{'Batch Size':>10} | {'Texts':>6} | {'Total Time (s)':>14} | {'Throughput (texts/s)':>20}")
    print("-" * 88)
    for row in batch_rows:
        print(
            f"{row['batch_size']:>10} | {row['num_texts']:>6} | "
            f"{row['total_time_s']:>14.3f} | {row['texts_per_sec']:>20.2f}"
        )
    print("=" * 88)


if __name__ == "__main__":
    main()
