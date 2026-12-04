import contextlib
import io
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embedding_service import EmbeddingService
from src.evaluation import compare_thresholds, load_evaluation_queries
from src.search_service import SearchService
from src.vector_store import VectorStore


def format_threshold(value: float | None) -> str:
    return "None" if value is None else f"{value:.2f}"


def print_comparison_report(reports: list[dict]) -> None:
    print("\n" + "=" * 116)
    print("STAGE 3: THRESHOLD COMPARISON REPORT (K = 5)")
    print("=" * 116)
    header = (
        f"{'max_dist':>8} | {'P@5':>6} | {'R@5':>6} | {'MRR':>6} | "
        f"{'NDCG@5':>6} | {'Hit@5':>6} | {'Empty':>6} | {'FP':>6} | {'FN':>6} | {'Latency(ms)':>11}"
    )
    print(header)
    print("-" * 116)

    for report in reports:
        print(
            f"{format_threshold(report['max_distance']):>8} | "
            f"{report['avg_precision_at_k']:>6.4f} | "
            f"{report['avg_recall_at_k']:>6.4f} | "
            f"{report['mrr']:>6.4f} | "
            f"{report['avg_ndcg_at_k']:>6.4f} | "
            f"{report['hit_rate_at_k']:>6.4f} | "
            f"{report['empty_result_rate']:>6.4f} | "
            f"{report['false_positive_rate']:>6.4f} | "
            f"{report['false_negative_rate']:>6.4f} | "
            f"{report['avg_latency_ms']:>11.2f}"
        )
    print("=" * 116)


def print_per_query_details(report: dict) -> None:
    print(
        f"\nPer-query breakdown for max_distance = {format_threshold(report['max_distance'])}:"
    )
    print("-" * 92)
    for item in report["per_query"]:
        p_str = "-" if item["precision_at_k"] is None else f"{item['precision_at_k']:.2f}"
        r_str = "-" if item["recall_at_k"] is None else f"{item['recall_at_k']:.2f}"
        top_dist = item["distances"][0] if item["distances"] else None
        dist_str = "-" if top_dist is None else f"{top_dist:.4f}"
        print(
            f"[{item['id']}] ({item['category']:<11}) "
            f"P@5={p_str:<4} R@5={r_str:<4} top_dist={dist_str:<6} | "
            f"retrieved={item['retrieved_ids']} | query=\"{item['query']}\""
        )


def main() -> None:
    embedding_service = EmbeddingService()
    vector_store = VectorStore()
    search_service = SearchService(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    queries = load_evaluation_queries()
    thresholds: list[float | None] = [0.30, 0.45, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, None]

    # Suppress verbose debug prints inside SearchService during threshold sweep
    with contextlib.redirect_stdout(io.StringIO()):
        reports = compare_thresholds(
            search_service=search_service,
            queries=queries,
            thresholds=thresholds,
            top_k=5,
        )

    print_comparison_report(reports)

    # Show detailed breakdown for max_distance = 0.80 (and baseline None)
    for report in reports:
        if report["max_distance"] == 0.80:
            print_per_query_details(report)
            break


if __name__ == "__main__":
    main()
