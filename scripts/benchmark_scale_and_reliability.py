import sys
import tempfile
import time
from pathlib import Path

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embedding_service import EmbeddingService
from src.performance_benchmark import (
    benchmark_concurrent_queries,
    benchmark_multi_scale,
    generate_normalized_vectors,
    get_environment_info,
)


def main() -> None:
    env = get_environment_info()
    print("\n" + "=" * 96)
    print("STAGE 8: MULTI-SCALE & RELIABILITY BENCHMARK")
    print("=" * 96)
    print(f"OS={env['os']} | CPUs={env['cpu_count']} | ChromaDB={env['chromadb_version']}")

    # 1. Multi-scale benchmark (small=100, medium=1000, larger=5000)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        scale_rows = benchmark_multi_scale(
            db_dir=Path(tmp_dir),
            sizes=[100, 1000, 5000],
            dim=384,
            num_queries=30,
            k=10,
        )

        print("\n1) MULTI-SCALE HNSW PERFORMANCE (M=32, ef_construction=200, ef_search=100):")
        print("-" * 96)
        print(
            f"{'Vectors':>8} | {'Raw(MB)':>7} | {'Index(MB)':>9} | {'Build(s)':>8} | "
            f"{'Avg(ms)':>8} | {'P95(ms)':>8} | {'QPS':>8} | {'Recall@10':>9}"
        )
        print("-" * 96)
        for row in scale_rows:
            print(
                f"{row['num_vectors']:>8} | {row['raw_vector_mb']:>7.3f} | "
                f"{row['index_size_mb']:>9.3f} | {row['build_time_s']:>8.3f} | "
                f"{row['avg_query_ms']:>8.3f} | {row['p95_query_ms']:>8.3f} | "
                f"{row['qps']:>8.1f} | {row['recall_at_k']:>9.4f}"
            )

        # 2. Concurrent query benchmark on 1,000-vector collection
        conc_dir = Path(tmp_dir) / "conc"
        conc_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(conc_dir))
        col = client.get_or_create_collection(
            name="conc_bench",
            configuration={"hnsw": {"space": "cosine", "max_neighbors": 32, "ef_construction": 200}},
        )
        corpus = generate_normalized_vectors(count=1000, dim=384, seed=7)
        col.upsert(
            ids=[f"v_{i}" for i in range(1000)],
            documents=[f"doc {i}" for i in range(1000)],
            embeddings=corpus.tolist(),
        )
        queries = generate_normalized_vectors(count=40, dim=384, seed=11)
        conc = benchmark_concurrent_queries(col, queries, k=10, max_workers=4)
        print("\n2) CONCURRENT QUERIES (1,000 vectors, 40 queries, 4 worker threads):")
        print(
            f"   total={conc['total_time_s']}s | QPS={conc['qps']} | "
            f"avg={conc['avg_ms']}ms | p95={conc['p95_ms']}ms"
        )

    # 3. Query embedding LRU cache benchmark
    es = EmbeddingService()
    sample_queries = [
        "I want a cold coffee with milk",
        "Give me something refreshing",
        "Show me a strong coffee",
        "I need something sweet",
    ]
    t0 = time.perf_counter()
    for q in sample_queries:
        es.generate_embedding(q)
    cold_ms = (time.perf_counter() - t0) * 1000.0 / len(sample_queries)

    t0 = time.perf_counter()
    for q in sample_queries:
        es.generate_embedding(q)
    warm_ms = (time.perf_counter() - t0) * 1000.0 / len(sample_queries)
    stats = es.get_cache_stats()

    print("\n3) QUERY EMBEDDING CACHE (4 queries):")
    print(
        f"   cold_avg={cold_ms:.3f}ms | warm_avg={warm_ms:.4f}ms | "
        f"cache_stats={stats}"
    )
    print("=" * 96)


if __name__ == "__main__":
    main()
