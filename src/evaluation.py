import json
import math
import time
from pathlib import Path
from typing import Any

from src.config import BASE_DIR, DEFAULT_TOP_K


EVALUATION_QUERIES_PATH = BASE_DIR / "data" / "evaluation_queries.json"


def load_evaluation_queries(
    path: Path | str = EVALUATION_QUERIES_PATH,
) -> list[dict[str, Any]]:
    """Load labeled evaluation queries from a JSON file."""
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def precision_at_k(
    retrieved_ids: list[str],
    expected_ids: list[str],
    k: int,
) -> float:
    """Compute Precision@K = relevant retrieved results / total retrieved results."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    top_k_ids = retrieved_ids[:k]
    if not top_k_ids:
        return 0.0

    relevant_hits = len(set(top_k_ids) & set(expected_ids))
    return relevant_hits / len(top_k_ids)


def recall_at_k(
    retrieved_ids: list[str],
    expected_ids: list[str],
    k: int,
) -> float:
    """Compute Recall@K = relevant retrieved results / total expected relevant results."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    if not expected_ids:
        return 0.0

    top_k_ids = retrieved_ids[:k]
    relevant_hits = len(set(top_k_ids) & set(expected_ids))
    return relevant_hits / len(expected_ids)


def reciprocal_rank(
    retrieved_ids: list[str],
    expected_ids: list[str],
    k: int,
) -> float:
    """Compute Reciprocal Rank = 1 / rank of the first relevant result within top-K."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    if not expected_ids:
        return 0.0

    expected_set = set(expected_ids)
    for rank, product_id in enumerate(retrieved_ids[:k], start=1):
        if product_id in expected_set:
            return 1.0 / rank
    return 0.0


def hit_rate_at_k(
    retrieved_ids: list[str],
    expected_ids: list[str],
    k: int,
) -> float:
    """Compute Hit Rate@K = 1.0 if at least one expected item is in top-K, else 0.0."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    if not expected_ids:
        return 0.0

    return 1.0 if (set(retrieved_ids[:k]) & set(expected_ids)) else 0.0


def ndcg_at_k(
    retrieved_ids: list[str],
    expected_ids: list[str],
    k: int,
) -> float:
    """Compute Normalized Discounted Cumulative Gain (NDCG@K) for binary relevance."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    if not expected_ids:
        return 0.0

    expected_set = set(expected_ids)
    dcg = 0.0
    for rank, product_id in enumerate(retrieved_ids[:k], start=1):
        if product_id in expected_set:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(k, len(expected_set))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def evaluate_queries(
    search_service: Any,
    queries: list[dict[str, Any]],
    top_k: int = DEFAULT_TOP_K,
    max_distance: float | None = None,
) -> dict[str, Any]:
    """Run search evaluation over a labeled query dataset for a given threshold."""
    if not queries:
        raise ValueError("Evaluation query list cannot be empty.")

    per_query_results: list[dict[str, Any]] = []
    precisions: list[float] = []
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    ndcgs: list[float] = []
    hit_rates: list[float] = []
    latencies_ms: list[float] = []

    empty_results_count = 0
    unrelated_count = 0
    false_positives_count = 0
    relevant_queries_count = 0
    false_negatives_count = 0

    for item in queries:
        query_text = item["query"]
        expected_ids = item.get("expected_ids", [])

        start = time.perf_counter()
        results = search_service.search_products(
            query=query_text,
            top_k=top_k,
            max_distance=max_distance,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(elapsed_ms)

        retrieved_ids = [r["id"] for r in results]
        distances = [
            round(r["distance"], 4) if r.get("distance") is not None else None
            for r in results
        ]

        if not retrieved_ids:
            empty_results_count += 1

        is_unrelated = len(expected_ids) == 0
        if is_unrelated:
            unrelated_count += 1
            if retrieved_ids:
                false_positives_count += 1
            p_at_k = None
            r_at_k = None
        else:
            relevant_queries_count += 1
            p_at_k = precision_at_k(retrieved_ids, expected_ids, top_k)
            r_at_k = recall_at_k(retrieved_ids, expected_ids, top_k)
            rr = reciprocal_rank(retrieved_ids, expected_ids, top_k)
            ndcg = ndcg_at_k(retrieved_ids, expected_ids, top_k)
            hit = hit_rate_at_k(retrieved_ids, expected_ids, top_k)
            precisions.append(p_at_k)
            recalls.append(r_at_k)
            reciprocal_ranks.append(rr)
            ndcgs.append(ndcg)
            hit_rates.append(hit)

            relevant_hits = len(set(retrieved_ids[:top_k]) & set(expected_ids))
            if relevant_hits == 0:
                false_negatives_count += 1

        per_query_results.append(
            {
                "id": item.get("id", ""),
                "query": query_text,
                "category": item.get("category", ""),
                "expected_ids": expected_ids,
                "retrieved_ids": retrieved_ids,
                "distances": distances,
                "precision_at_k": p_at_k,
                "recall_at_k": r_at_k,
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    total_queries = len(queries)
    return {
        "max_distance": max_distance,
        "top_k": top_k,
        "total_queries": total_queries,
        "relevant_queries": relevant_queries_count,
        "unrelated_queries": unrelated_count,
        "avg_precision_at_k": (
            sum(precisions) / len(precisions) if precisions else 0.0
        ),
        "avg_recall_at_k": (
            sum(recalls) / len(recalls) if recalls else 0.0
        ),
        "mrr": (
            sum(reciprocal_ranks) / len(reciprocal_ranks)
            if reciprocal_ranks
            else 0.0
        ),
        "avg_ndcg_at_k": (
            sum(ndcgs) / len(ndcgs) if ndcgs else 0.0
        ),
        "hit_rate_at_k": (
            sum(hit_rates) / len(hit_rates) if hit_rates else 0.0
        ),
        "empty_result_rate": empty_results_count / total_queries,
        "false_positive_rate": (
            false_positives_count / unrelated_count if unrelated_count else 0.0
        ),
        "false_negative_rate": (
            false_negatives_count / relevant_queries_count
            if relevant_queries_count
            else 0.0
        ),
        "avg_latency_ms": sum(latencies_ms) / total_queries,
        "per_query": per_query_results,
    }


def compare_thresholds(
    search_service: Any,
    queries: list[dict[str, Any]],
    thresholds: list[float | None],
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    """Evaluate search quality across multiple cosine distance thresholds."""
    return [
        evaluate_queries(
            search_service=search_service,
            queries=queries,
            top_k=top_k,
            max_distance=threshold,
        )
        for threshold in thresholds
    ]
