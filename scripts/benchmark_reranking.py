import sys
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embedding_service import EmbeddingService
from src.evaluation import evaluate_queries, load_evaluation_queries
from src.ranking_service import RerankerService
from src.search_service import SearchService
from src.vector_store import VectorStore


class SearchAdapter:
    """Adapts a search callable to the interface expected by evaluate_queries."""

    def __init__(self, fn: Callable):
        self._fn = fn

    def search_products(
        self,
        query: str,
        top_k: int = 5,
        max_distance: float | None = None,
    ) -> list[dict]:
        return self._fn(query=query, top_k=top_k, max_distance=max_distance)


def main() -> None:
    embedding_service = EmbeddingService()
    reranker_service = RerankerService()
    vector_store = VectorStore()
    search_service = SearchService(
        embedding_service=embedding_service,
        vector_store=vector_store,
        reranker_service=reranker_service,
    )
    queries = load_evaluation_queries()

    strategies = [
        ("Semantic Only", SearchAdapter(search_service.search_products), 0.80),
        ("Hybrid (RRF)", SearchAdapter(search_service.hybrid_search_products), 0.80),
        (
            "Hybrid + Rerank (c=10)",
            SearchAdapter(search_service.reranked_search_products),
            0.80,
        ),
    ]

    print("\n" + "=" * 116)
    print("STAGE 5: BEFORE vs AFTER RERANKING BENCHMARK (36 QUERIES, K = 5)")
    print("=" * 116)
    print(
        f"{'Strategy':<22} | {'P@5':>6} | {'R@5':>6} | {'MRR':>6} | "
        f"{'NDCG@5':>6} | {'Hit@5':>6} | {'FP':>6} | {'FN':>6} | {'Latency(ms)':>11}"
    )
    print("-" * 116)

    for name, adapter, max_dist in strategies:
        report = evaluate_queries(
            search_service=adapter,
            queries=queries,
            top_k=5,
            max_distance=max_dist,
        )
        print(
            f"{name:<22} | "
            f"{report['avg_precision_at_k']:>6.4f} | "
            f"{report['avg_recall_at_k']:>6.4f} | "
            f"{report['mrr']:>6.4f} | "
            f"{report['avg_ndcg_at_k']:>6.4f} | "
            f"{report['hit_rate_at_k']:>6.4f} | "
            f"{report['false_positive_rate']:>6.4f} | "
            f"{report['false_negative_rate']:>6.4f} | "
            f"{report['avg_latency_ms']:>11.2f}"
        )
    print("=" * 116)


if __name__ == "__main__":
    main()
