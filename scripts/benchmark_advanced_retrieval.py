import sys
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.advanced_retrieval import (
    intent_aware_retrieve,
    multi_query_retrieve,
    rocchio_relevance_feedback,
)
from src.embedding_service import EmbeddingService
from src.evaluation import evaluate_queries, load_evaluation_queries
from src.ranking_service import filter_and_rank_results
from src.retrieval_pipeline import PipelineConfig, RetrievalPipeline
from src.search_service import SearchService
from src.vector_store import VectorStore


class SearchAdapter:
    def __init__(self, fn: Callable):
        self._fn = fn

    def search_products(
        self,
        query: str,
        top_k: int = 5,
        max_distance: float | None = None,
    ) -> list[dict]:
        return self._fn(query=query, top_k=top_k, max_distance=max_distance)


def rocchio_prf_search(
    embedding_service: EmbeddingService,
    vector_store: VectorStore,
    query: str,
    top_k: int = 5,
    max_distance: float | None = 0.80,
) -> list[dict]:
    """Pseudo-relevance feedback: shift query toward top-1 initial hit, then re-query."""
    q_vec = embedding_service.generate_embedding(query)
    initial = vector_store.search(query_embedding=q_vec, top_k=top_k)
    items, _, _ = filter_and_rank_results(initial, max_distance=max_distance)
    if not items:
        return []

    top_doc_vec = embedding_service.generate_embedding(items[0].document)
    refined_vec = rocchio_relevance_feedback(q_vec, positive_vectors=[top_doc_vec], alpha=1.0, beta=0.5)
    refined_raw = vector_store.search(query_embedding=refined_vec, top_k=top_k)
    refined_items, _, _ = filter_and_rank_results(refined_raw, max_distance=max_distance)
    return [item.model_dump() for item in refined_items]


def main() -> None:
    embedding_service = EmbeddingService()
    vector_store = VectorStore()
    search_service = SearchService(embedding_service=embedding_service, vector_store=vector_store)
    pipeline = RetrievalPipeline(embedding_service=embedding_service, vector_store=vector_store)
    queries = load_evaluation_queries()

    hybrid_cfg = PipelineConfig(enable_dense=True, enable_keyword=True, fusion_method="rrf")

    strategies = [
        ("Hybrid Baseline (RRF)", SearchAdapter(search_service.hybrid_search_products), 0.80),
        (
            "Multi-Query + RRF",
            SearchAdapter(
                lambda query, top_k=5, max_distance=0.80: multi_query_retrieve(
                    pipeline, query=query, top_k=top_k, config_override=hybrid_cfg
                )
            ),
            0.80,
        ),
        (
            "Intent-Aware Hybrid",
            SearchAdapter(
                lambda query, top_k=5, max_distance=0.80: intent_aware_retrieve(
                    search_service, query=query, top_k=top_k, max_distance=max_distance
                )
            ),
            0.80,
        ),
        (
            "Rocchio PRF (Dense)",
            SearchAdapter(
                lambda query, top_k=5, max_distance=0.80: rocchio_prf_search(
                    embedding_service, vector_store, query=query, top_k=top_k, max_distance=max_distance
                )
            ),
            0.80,
        ),
    ]

    print("\n" + "=" * 108)
    print("STAGE 4: ADVANCED RETRIEVAL ALGORITHMS BENCHMARK (36 QUERIES, K = 5)")
    print("=" * 108)
    print(
        f"{'Strategy':<24} | {'P@5':>6} | {'R@5':>6} | {'MRR':>6} | "
        f"{'NDCG@5':>6} | {'Hit@5':>6} | {'FP':>6} | {'FN':>6} | {'Latency(ms)':>11}"
    )
    print("-" * 108)

    for name, adapter, max_dist in strategies:
        embedding_service.clear_cache()
        rep = evaluate_queries(adapter, queries, top_k=5, max_distance=max_dist)
        print(
            f"{name:<24} | "
            f"{rep['avg_precision_at_k']:>6.4f} | "
            f"{rep['avg_recall_at_k']:>6.4f} | "
            f"{rep['mrr']:>6.4f} | "
            f"{rep['avg_ndcg_at_k']:>6.4f} | "
            f"{rep['hit_rate_at_k']:>6.4f} | "
            f"{rep['false_positive_rate']:>6.4f} | "
            f"{rep['false_negative_rate']:>6.4f} | "
            f"{rep['avg_latency_ms']:>11.2f}"
        )
    print("=" * 108)


if __name__ == "__main__":
    main()
