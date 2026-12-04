import sys
import tempfile
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embedding_service import EmbeddingService
from src.evaluation import evaluate_queries, load_evaluation_queries
from src.ingestion_service import IngestionService, load_products_from_json
from src.performance_benchmark import benchmark_hnsw_configs, generate_normalized_vectors
from src.ranking_service import RerankerService
from src.retrieval_pipeline import PipelineConfig, RetrievalPipeline
from src.search_service import SearchService
from src.vector_store import VectorStore


class PipelineAdapter:
    """Adapts RetrievalPipeline to the interface expected by evaluate_queries."""

    def __init__(self, fn: Callable):
        self._fn = fn

    def search_products(
        self,
        query: str,
        top_k: int = 5,
        max_distance: float | None = None,
    ) -> list[dict]:
        return self._fn(query=query, top_k=top_k, max_distance=max_distance)


def run_retrieval_experiments(
    embedding_service: EmbeddingService,
    reranker_service: RerankerService,
    vector_store: VectorStore,
    queries: list[dict],
) -> None:
    pipeline = RetrievalPipeline(
        embedding_service=embedding_service,
        vector_store=vector_store,
        reranker_service=reranker_service,
    )

    experiments = [
        (
            "Dense Only",
            PipelineConfig(enable_dense=True, enable_keyword=False, enable_reranking=False),
        ),
        (
            "Sparse Only (BM25)",
            PipelineConfig(enable_dense=False, enable_keyword=True, enable_reranking=False),
        ),
        (
            "Hybrid (RRF)",
            PipelineConfig(
                enable_dense=True,
                enable_keyword=True,
                fusion_method="rrf",
                enable_reranking=False,
            ),
        ),
        (
            "Hybrid (Weighted)",
            PipelineConfig(
                enable_dense=True,
                enable_keyword=True,
                fusion_method="weighted",
                semantic_weight=0.6,
                keyword_weight=0.4,
                enable_reranking=False,
            ),
        ),
        (
            "Hybrid + Reranker",
            PipelineConfig(
                enable_dense=True,
                enable_keyword=True,
                fusion_method="rrf",
                enable_reranking=True,
                candidate_k=10,
            ),
        ),
    ]

    print("\n" + "=" * 108)
    print("EXPERIMENT A: RETRIEVAL STRATEGIES (36 QUERIES, K = 5)")
    print("=" * 108)
    print(
        f"{'Strategy':<20} | {'P@5':>6} | {'R@5':>6} | {'MRR':>6} | "
        f"{'NDCG@5':>6} | {'Hit@5':>6} | {'FP':>6} | {'FN':>6} | {'Latency(ms)':>11}"
    )
    print("-" * 108)

    for name, cfg in experiments:
        embedding_service.clear_cache()
        adapter = PipelineAdapter(
            lambda query, top_k=5, max_distance=None, _cfg=cfg: pipeline.run(
                query=query,
                top_k=top_k,
                config_override=_cfg,
            )["results"]
        )
        rep = evaluate_queries(adapter, queries, top_k=5, max_distance=cfg.max_distance)
        print(
            f"{name:<20} | "
            f"{rep['avg_precision_at_k']:>6.4f} | "
            f"{rep['avg_recall_at_k']:>6.4f} | "
            f"{rep['mrr']:>6.4f} | "
            f"{rep['avg_ndcg_at_k']:>6.4f} | "
            f"{rep['hit_rate_at_k']:>6.4f} | "
            f"{rep['false_positive_rate']:>6.4f} | "
            f"{rep['false_negative_rate']:>6.4f} | "
            f"{rep['avg_latency_ms']:>11.2f}"
        )


def run_distance_metric_experiment(
    embedding_service: EmbeddingService,
    queries: list[dict],
) -> None:
    products = load_products_from_json()
    print("\n" + "=" * 86)
    print("EXPERIMENT B: DISTANCE METRICS ON L2-NORMALIZED VECTORS (max_distance=None, K=5)")
    print("=" * 86)
    print(f"{'Metric':<10} | {'P@5':>6} | {'R@5':>6} | {'MRR':>6} | {'NDCG@5':>6} | {'Latency(ms)':>11}")
    print("-" * 86)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        for space in ["cosine", "l2", "ip"]:
            embedding_service.clear_cache()
            store = VectorStore(
                path=str(Path(tmp_dir) / space),
                collection_name=f"metric_{space}",
                space=space,
            )
            IngestionService(embedding_service=embedding_service, vector_store=store).ingest_products(
                products
            )
            svc = SearchService(embedding_service=embedding_service, vector_store=store)
            rep = evaluate_queries(svc, queries, top_k=5, max_distance=None)
            print(
                f"{space:<10} | "
                f"{rep['avg_precision_at_k']:>6.4f} | "
                f"{rep['avg_recall_at_k']:>6.4f} | "
                f"{rep['mrr']:>6.4f} | "
                f"{rep['avg_ndcg_at_k']:>6.4f} | "
                f"{rep['avg_latency_ms']:>11.2f}"
            )


def run_hnsw_experiment() -> None:
    corpus = generate_normalized_vectors(count=1000, dim=384, seed=42)
    queries = generate_normalized_vectors(count=30, dim=384, seed=99)
    configs = [
        {"max_neighbors": 8, "ef_construction": 50, "ef_search": 20},
        {"max_neighbors": 16, "ef_construction": 100, "ef_search": 50},
        {"max_neighbors": 32, "ef_construction": 200, "ef_search": 100},
    ]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        report = benchmark_hnsw_configs(
            db_dir=Path(tmp_dir),
            corpus_vectors=corpus,
            query_vectors=queries,
            configs=configs,
            k=10,
        )

    print("\n" + "=" * 86)
    print(f"EXPERIMENT C: HNSW CONFIGURATIONS (1,000 vectors x 384 dims, K=10)")
    print("=" * 86)
    print(
        f"{'M':>4} | {'ef_const':>8} | {'ef_search':>9} | {'Build(s)':>8} | "
        f"{'Avg(ms)':>8} | {'P95(ms)':>8} | {'Recall@10':>9} | {'Size(MB)':>8}"
    )
    print("-" * 86)
    for row in report["hnsw_results"]:
        print(
            f"{row['max_neighbors']:>4} | {row['ef_construction']:>8} | {row['ef_search']:>9} | "
            f"{row['build_time_s']:>8.3f} | {row['avg_query_ms']:>8.3f} | "
            f"{row['p95_query_ms']:>8.3f} | {row['recall_at_k']:>9.4f} | {row['index_size_mb']:>8.3f}"
        )
    print("=" * 86)


def main() -> None:
    embedding_service = EmbeddingService()
    reranker_service = RerankerService()
    vector_store = VectorStore()
    queries = load_evaluation_queries()

    run_retrieval_experiments(embedding_service, reranker_service, vector_store, queries)
    run_distance_metric_experiment(embedding_service, queries)
    run_hnsw_experiment()


if __name__ == "__main__":
    main()
