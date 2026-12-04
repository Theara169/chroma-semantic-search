import math
import re
from collections import Counter
from typing import Any


STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "the",
        "to",
        "what",
    }
)


def preprocess_query(query: str) -> str:
    """Normalize whitespace and strip noisy outer punctuation while preserving SKUs."""
    cleaned = re.sub(r"\s+", " ", query.strip())
    return cleaned.strip(".,!?;:\"'")


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize text into lowercase alphanumeric/identifier terms."""
    tokens = re.findall(r"[a-z0-9_-]+", text.lower())
    if remove_stopwords:
        return [t for t in tokens if t not in STOPWORDS]
    return tokens


def matches_metadata_filters(
    metadata: dict[str, Any],
    category: str | None = None,
    available_only: bool = False,
    min_price: float | None = None,
    max_price: float | None = None,
    tenant_id: str | None = None,
) -> bool:
    """Check whether a product's metadata satisfies all business filters."""
    if tenant_id is not None and metadata.get("tenant_id") != tenant_id:
        return False
    if category and metadata.get("category") != category:
        return False
    if available_only and metadata.get("available") is not True:
        return False

    price = metadata.get("price")
    if min_price is not None and (price is None or float(price) < min_price):
        return False
    if max_price is not None and (price is None or float(price) > max_price):
        return False

    return True


def bm25_search(
    query: str,
    records: dict[str, Any],
    top_k: int = 5,
    category: str | None = None,
    available_only: bool = False,
    min_price: float | None = None,
    max_price: float | None = None,
    tenant_id: str | None = None,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict[str, Any]]:
    """Run local BM25 keyword search over stored product documents and IDs."""
    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    ids: list[str] = records.get("ids", [])
    documents: list[str] = records.get("documents", [])
    metadatas: list[dict[str, Any]] = records.get("metadatas", [])

    candidates: list[dict[str, Any]] = []
    for i, product_id in enumerate(ids):
        metadata = (metadatas[i] or {}) if i < len(metadatas) else {}
        if not matches_metadata_filters(
            metadata=metadata,
            category=category,
            available_only=available_only,
            min_price=min_price,
            max_price=max_price,
            tenant_id=tenant_id,
        ):
            continue

        document = documents[i] if i < len(documents) else ""
        # Include product_id in searchable tokens so exact IDs/SKUs can match
        doc_tokens = tokenize(f"{product_id} {document}")
        candidates.append(
            {
                "id": product_id,
                "document": document,
                "metadata": metadata,
                "tokens": doc_tokens,
                "term_freqs": Counter(doc_tokens),
            }
        )

    num_docs = len(candidates)
    if num_docs == 0:
        return []

    avg_doc_len = sum(len(c["tokens"]) for c in candidates) / num_docs
    if avg_doc_len == 0:
        return []

    # Document frequency for each unique query term
    unique_query_terms = set(query_tokens)
    doc_freq = {
        term: sum(1 for c in candidates if c["term_freqs"][term] > 0)
        for term in unique_query_terms
    }

    scored: list[dict[str, Any]] = []
    for candidate in candidates:
        doc_len = len(candidate["tokens"])
        score = 0.0

        for term in query_tokens:
            tf = candidate["term_freqs"][term]
            if tf == 0:
                continue

            df = doc_freq[term]
            idf = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
            numerator = tf * (k1 + 1.0)
            denominator = tf + k1 * (1.0 - b + b * (doc_len / avg_doc_len))
            score += idf * (numerator / denominator)

        if score > 0.0:
            scored.append(
                {
                    "id": candidate["id"],
                    "document": candidate["document"],
                    "metadata": candidate["metadata"],
                    "bm25_score": score,
                }
            )

    scored.sort(key=lambda item: item["bm25_score"], reverse=True)

    results: list[dict[str, Any]] = []
    for rank, item in enumerate(scored[:top_k], start=1):
        item["rank"] = rank
        results.append(item)

    return results
