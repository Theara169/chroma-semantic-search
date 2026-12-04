import re
from typing import Any

import numpy as np

from src.keyword_search import preprocess_query, tokenize
from src.ranking_service import reciprocal_rank_fusion

DOMAIN_SYNONYMS: dict[str, list[str]] = {
    "affordable": ["cheap", "low price"],
    "cheap": ["affordable", "low price"],
    "refreshing": ["cold", "iced"],
    "strong": ["espresso", "coffee"],
    "sweet": ["chocolate", "caramel", "vanilla"],
    "iced": ["cold", "ice"],
    "cold": ["iced", "ice"],
}


def classify_query_intent(query: str) -> dict[str, Any]:
    """Classify query intent and extract lightweight price/negation constraints."""
    lowered = query.lower().strip()

    # 1. Exact SKU/ID lookup (e.g., coffee_001)
    if re.search(r"\b[a-z]+_\d+\b", lowered):
        return {"intent": "sku_lookup", "max_price": None, "negated_terms": []}

    # 2. Price constraint extraction (e.g., "under 4 dollars", "under $3.50")
    max_price: float | None = None
    price_match = re.search(r"(?:under|below|less than)\s*\$?(\d+(?:\.\d+)?)", lowered)
    if price_match:
        max_price = float(price_match.group(1))

    # 3. Negation / exclusion extraction (e.g., "without caffeine", "non-coffee", "without milk")
    negated_terms: list[str] = []
    for match in re.findall(r"(?:without|no|non-)\s*([a-z0-9_]+)", lowered):
        negated_terms.append(match)

    if negated_terms:
        intent = "negation_exclusion"
    elif max_price is not None:
        intent = "price_constrained"
    elif any(word in lowered for word in ("something", "give me", "i need")):
        intent = "broad_discovery"
    else:
        intent = "standard_semantic"

    return {
        "intent": intent,
        "max_price": max_price,
        "negated_terms": negated_terms,
    }


def expand_query(query: str, max_variants: int = 3) -> list[str]:
    """Generate the original query plus domain-expanded variants for multi-query retrieval."""
    cleaned = preprocess_query(query)
    variants = [cleaned]
    tokens = tokenize(cleaned, remove_stopwords=False)

    expanded_terms: list[str] = []
    for tok in tokens:
        if tok in DOMAIN_SYNONYMS:
            expanded_terms.extend(DOMAIN_SYNONYMS[tok])

    if expanded_terms:
        unique_extra = list(dict.fromkeys(expanded_terms))
        variants.append(f"{cleaned} {' '.join(unique_extra)}")

    # Add a concise keyword-focused variant
    content_tokens = tokenize(cleaned, remove_stopwords=True)
    if content_tokens and " ".join(content_tokens) != cleaned.lower():
        variants.append(" ".join(content_tokens))

    deduped = list(dict.fromkeys(variants))
    return deduped[:max_variants]


def rocchio_relevance_feedback(
    query_vector: list[float],
    positive_vectors: list[list[float]],
    negative_vectors: list[list[float]] | None = None,
    alpha: float = 1.0,
    beta: float = 0.75,
    gamma: float = 0.25,
) -> list[float]:
    """Adjust a query vector toward relevant docs and away from irrelevant docs (Rocchio)."""
    q = np.asarray(query_vector, dtype=np.float32)
    updated = alpha * q

    if positive_vectors:
        pos_mean = np.mean(np.asarray(positive_vectors, dtype=np.float32), axis=0)
        updated = updated + beta * pos_mean

    if negative_vectors:
        neg_mean = np.mean(np.asarray(negative_vectors, dtype=np.float32), axis=0)
        updated = updated - gamma * neg_mean

    norm = float(np.linalg.norm(updated))
    if norm > 1e-12:
        updated = updated / norm
    return updated.tolist()


def multi_query_retrieve(
    pipeline: Any,
    query: str,
    top_k: int = 5,
    config_override: Any | None = None,
) -> list[dict[str, Any]]:
    """Run retrieval across expanded query variants and fuse them with RRF."""
    variants = expand_query(query)
    per_variant_results: list[list[dict[str, Any]]] = []
    for variant in variants:
        out = pipeline.run(
            query=variant,
            top_k=max(top_k * 2, 8),
            config_override=config_override,
        )
        per_variant_results.append(out["results"])

    if not per_variant_results:
        return []
    if len(per_variant_results) == 1:
        return per_variant_results[0][:top_k]

    fused = per_variant_results[0]
    for nxt in per_variant_results[1:]:
        fused = reciprocal_rank_fusion(
            semantic_results=fused,
            keyword_results=nxt,
            rrf_k=60,
        )
    return fused[:top_k]


def intent_aware_retrieve(
    search_service: Any,
    query: str,
    top_k: int = 5,
    max_distance: float | None = 0.80,
) -> list[dict[str, Any]]:
    """Apply extracted price and negation constraints on top of hybrid retrieval."""
    intent_info = classify_query_intent(query)
    candidates = search_service.hybrid_search_products(
        query=query,
        top_k=max(top_k * 2, 8),
        max_price=intent_info["max_price"],
        max_distance=max_distance,
    )

    negated = intent_info["negated_terms"]
    if negated:
        filtered = []
        for item in candidates:
            doc_lower = item["document"].lower()
            cat_lower = str(item["metadata"].get("category", "")).lower()
            # Exclude items matching negated terms (e.g. "coffee" or "caffeine" -> exclude coffee category)
            if any(
                term in doc_lower
                or term in cat_lower
                or (term == "caffeine" and "coffee" in cat_lower)
                for term in negated
            ):
                continue
            filtered.append(item)
        candidates = filtered

    for rank, item in enumerate(candidates[:top_k], start=1):
        item["rank"] = rank
    return candidates[:top_k]
