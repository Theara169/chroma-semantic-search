import sys
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embedding_service import EmbeddingService
from src.evaluation import evaluate_queries, load_evaluation_queries
from src.search_service import SearchService
from src.vector_store import VectorStore


class SearchAdapter:
    """Adapts a search callable to the SearchService interface expected by evaluate_queries."""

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
    vector_store = VectorStore()
    search_service = SearchService(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )
    queries = load_evaluation_queries()

    strategies = [
        ("Semantic Only", SearchAdapter(search_service.search_products), 0.80),
        (
            "Keyword Only (BM25)",
            SearchAdapter(
                lambda query, top_k=5, max_distance=None: search_service.keyword_search_products(
                    query=query, top_k=top_k
                )
            ),
            None,
        ),
        ("Hybrid (RRF, k=60)", SearchAdapter(search_service.hybrid_search_products), 0.80),
    ]

    print("\n" + "=" * 92)
    print("STAGE 4: SEMANTIC vs KEYWORD vs HYBRID (RRF) BENCHMARK (K = 5)")
    print("=" * 92)
    print(
        f"{'Strategy':<22} | {'Precision@5':>11} | {'Recall@5':>8} | "
        f"{'EmptyRate':>9} | {'FP Rate':>7} | {'FN Rate':>7} | {'Latency(ms)':>11}"
    )
    print("-" * 92)

    for name, adapter, max_dist in strategies:
        report = evaluate_queries(
            search_service=adapter,
            queries=queries,
            top_k=5,
            max_distance=max_dist,
        )
        print(
            f"{name:<22} | "
            f"{report['avg_precision_at_k']:>11.4f} | "
            f"{report['avg_recall_at_k']:>8.4f} | "
            f"{report['empty_result_rate']:>9.4f} | "
            f"{report['false_positive_rate']:>7.4f} | "
            f"{report['false_negative_rate']:>7.4f} | "
            f"{report['avg_latency_ms']:>11.2f}"
        )
    print("=" * 92)


if __name__ == "__main__":
    main()
