from typing import Any

from sentence_transformers import CrossEncoder

from src.config import RERANKER_MODEL_NAME
from src.schemas import SearchResultItem


def build_where_filter(
    category: str | None = None,
    available_only: bool = False,
    min_price: float | None = None,
    max_price: float | None = None,
) -> dict[str, Any] | None:
    """Build a ChromaDB metadata `where` filter from business constraints."""
    conditions: list[dict[str, Any]] = []

    if category:
        conditions.append({"category": category})

    if available_only:
        conditions.append({"available": True})

    if min_price is not None:
        conditions.append({"price": {"$gte": min_price}})

    if max_price is not None:
        conditions.append({"price": {"$lte": max_price}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def filter_and_rank_results(
    raw_results: dict[str, Any],
    max_distance: float | None = None,
    offset: int = 0,
    limit: int | None = None,
) -> tuple[list[SearchResultItem], int, int]:
    """Convert raw ChromaDB query output into threshold-filtered, ranked, paginated items."""
    ids_nested = raw_results.get("ids") or [[]]
    returned_ids: list[str] = ids_nested[0] if ids_nested else []
    total_candidates = len(returned_ids)

    if total_candidates == 0:
        return [], 0, 0

    documents = (raw_results.get("documents") or [[]])[0]
    metadatas = (raw_results.get("metadatas") or [[]])[0]
    distances = (raw_results.get("distances") or [[]])[0]

    accepted: list[dict[str, Any]] = []
    for i, product_id in enumerate(returned_ids):
        distance = float(distances[i])
        if max_distance is not None and distance > max_distance:
            continue

        similarity = 1.0 - distance
        accepted.append(
            {
                "id": product_id,
                "document": documents[i] if i < len(documents) else "",
                "metadata": metadatas[i] if i < len(metadatas) else {},
                "distance": distance,
                "similarity": similarity,
            }
        )

    # Sort by cosine distance ascending (highest similarity first)
    accepted.sort(key=lambda item: item["distance"])
    total_accepted = len(accepted)

    ranked_items = [
        SearchResultItem(rank=index, **item)
        for index, item in enumerate(accepted, start=1)
    ]

    if offset > 0:
        ranked_items = ranked_items[offset:]
    if limit is not None:
        ranked_items = ranked_items[:limit]

    return ranked_items, total_candidates, total_accepted


def reciprocal_rank_fusion(
    semantic_results: list[dict[str, Any]],
    keyword_results: list[dict[str, Any]],
    rrf_k: int = 60,
    semantic_weight: float = 1.0,
    keyword_weight: float = 1.0,
    offset: int = 0,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Combine semantic and keyword rankings using Reciprocal Rank Fusion (RRF)."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer.")

    fused: dict[str, dict[str, Any]] = {}

    for default_rank, item in enumerate(semantic_results, start=1):
        product_id = item["id"]
        rank = item.get("rank", default_rank)
        entry = fused.setdefault(
            product_id,
            {
                "id": product_id,
                "document": item["document"],
                "metadata": item["metadata"],
                "distance": item.get("distance"),
                "similarity": item.get("similarity"),
                "bm25_score": None,
                "rrf_score": 0.0,
            },
        )
        entry["rrf_score"] += semantic_weight / (rrf_k + rank)

    for default_rank, item in enumerate(keyword_results, start=1):
        product_id = item["id"]
        rank = item.get("rank", default_rank)
        entry = fused.setdefault(
            product_id,
            {
                "id": product_id,
                "document": item["document"],
                "metadata": item["metadata"],
                "distance": None,
                "similarity": None,
                "bm25_score": None,
                "rrf_score": 0.0,
            },
        )
        entry["bm25_score"] = item.get("bm25_score")
        entry["rrf_score"] += keyword_weight / (rrf_k + rank)

    ranked = sorted(
        fused.values(),
        key=lambda item: (
            -item["rrf_score"],
            -(item["bm25_score"] or 0.0),
            item["distance"] if item["distance"] is not None else float("inf"),
        ),
    )

    for index, item in enumerate(ranked, start=1):
        item["rank"] = index

    if offset > 0:
        ranked = ranked[offset:]
    if limit is not None:
        ranked = ranked[:limit]

    return ranked


class RerankerService:
    """Scores query-document pairs with a cross-encoder model and reorders candidates."""

    def __init__(
        self,
        model_name: str = RERANKER_MODEL_NAME,
        model: Any | None = None,
    ):
        self.model_name = model_name
        self.model = model if model is not None else CrossEncoder(model_name)

    def score_pairs(self, query: str, documents: list[str]) -> list[float]:
        """Compute cross-encoder relevance scores for (query, document) pairs."""
        if not documents:
            return []
        pairs = [(query, doc) for doc in documents]
        scores = self.model.predict(pairs)
        return [float(score) for score in scores]

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        offset: int = 0,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Reorder retrieved candidates by cross-encoder relevance score."""
        if not candidates:
            return []

        documents = [item["document"] for item in candidates]
        scores = self.score_pairs(query, documents)

        reranked: list[dict[str, Any]] = []
        for item, score in zip(candidates, scores):
            updated = dict(item)
            updated["rerank_score"] = score
            reranked.append(updated)

        reranked.sort(key=lambda item: item["rerank_score"], reverse=True)

        for index, item in enumerate(reranked, start=1):
            item["rank"] = index

        if offset > 0:
            reranked = reranked[offset:]
        if limit is not None:
            reranked = reranked[:limit]

        return reranked
