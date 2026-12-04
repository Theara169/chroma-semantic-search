import sys
from collections import defaultdict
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
        (
            "Hybrid (Weighted)",
            SearchAdapter(
                lambda query, top_k=5, max_distance=0.80: search_service.hybrid_search_products(
                    query=query,
                    top_k=top_k,
                    max_distance=max_distance,
                    fusion_method="weighted",
                    semantic_weight=0.6,
                    keyword_weight=0.4,
                )
            ),
            0.80,
        ),
    ]

    reports = []
    print("\n" + "=" * 114)
    print("STAGE 4: SEMANTIC vs KEYWORD vs HYBRID (RRF & WEIGHTED) BENCHMARK (36 QUERIES, K = 5)")
    print("=" * 114)
    print(
        f"{'Strategy':<20} | {'P@5':>6} | {'R@5':>6} | {'MRR':>6} | "
        f"{'NDCG@5':>6} | {'Hit@5':>6} | {'FP':>6} | {'FN':>6} | {'Latency(ms)':>11}"
    )
    print("-" * 114)

    for name, adapter, max_dist in strategies:
        report = evaluate_queries(
            search_service=adapter,
            queries=queries,
            top_k=5,
            max_distance=max_dist,
        )
        reports.append((name, report))
        print(
            f"{name:<20} | "
            f"{report['avg_precision_at_k']:>6.4f} | "
            f"{report['avg_recall_at_k']:>6.4f} | "
            f"{report['mrr']:>6.4f} | "
            f"{report['avg_ndcg_at_k']:>6.4f} | "
            f"{report['hit_rate_at_k']:>6.4f} | "
            f"{report['false_positive_rate']:>6.4f} | "
            f"{report['false_negative_rate']:>6.4f} | "
            f"{report['avg_latency_ms']:>11.2f}"
        )
    print("=" * 114)

    # Per-category Recall@5 comparison across relevant query types
    categories = ["exact", "semantic", "broad", "ambiguous", "constrained", "typo", "multi_constraint"]
    print("\nPER-CATEGORY RECALL@5 BY QUERY TYPE:")
    print("-" * 96)
    print(f"{'Category':<18} | " + " | ".join(f"{name:<16}" for name, _ in reports))
    print("-" * 96)
    for cat in categories:
        row_vals = []
        for _, rep in reports:
            cat_items = [
                item["recall_at_k"]
                for item in rep["per_query"]
                if item["category"] == cat and item["recall_at_k"] is not None
            ]
            avg_r = sum(cat_items) / len(cat_items) if cat_items else 0.0
            row_vals.append(f"{avg_r:<16.4f}")
        print(f"{cat:<18} | " + " | ".join(row_vals))
    print("=" * 96)


if __name__ == "__main__":
    main()
