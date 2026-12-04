import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embedding_service import EmbeddingService
from src.evaluation import evaluate_queries, load_evaluation_queries
from src.ingestion_service import build_searchable_text, load_products_from_json
from src.ranking_service import filter_and_rank_results
from src.vector_store import VectorStore


def reduce_dimensions_svd(
    corpus_vectors: np.ndarray,
    query_vectors: np.ndarray,
    target_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Project vectors to target_dim using SVD (PCA) and re-normalize to unit length."""
    # Center on corpus mean; cap components at min(n_samples, n_features)
    mean = corpus_vectors.mean(axis=0, keepdims=True)
    centered_corpus = corpus_vectors - mean
    centered_queries = query_vectors - mean

    _, _, vt = np.linalg.svd(centered_corpus, full_matrices=False)
    actual_dim = min(target_dim, vt.shape[0])
    basis = vt[:actual_dim].T

    proj_corpus = centered_corpus @ basis
    proj_queries = centered_queries @ basis

    proj_corpus /= np.maximum(np.linalg.norm(proj_corpus, axis=1, keepdims=True), 1e-12)
    proj_queries /= np.maximum(np.linalg.norm(proj_queries, axis=1, keepdims=True), 1e-12)
    return proj_corpus.astype(np.float32), proj_queries.astype(np.float32)


def get_model_param_memory_mb(embedding_service: EmbeddingService) -> float:
    """Compute PyTorch parameter memory footprint in MB if available."""
    if not hasattr(embedding_service.model, "parameters"):
        return 0.0
    total_bytes = sum(
        p.numel() * p.element_size() for p in embedding_service.model.parameters()
    )
    return round(total_bytes / (1024 * 1024), 2)


class PrecomputedSearchAdapter:
    """Evaluates precomputed query vectors against an isolated VectorStore."""

    def __init__(self, vector_store: VectorStore, query_map: dict[str, list[float]]):
        self.vector_store = vector_store
        self.query_map = query_map

    def search_products(
        self,
        query: str,
        top_k: int = 5,
        max_distance: float | None = None,
    ) -> list[dict]:
        q_vec = self.query_map[query]
        raw = self.vector_store.search(query_embedding=q_vec, top_k=top_k)
        items, _, _ = filter_and_rank_results(raw, max_distance=max_distance)
        return [item.model_dump() for item in items]


def evaluate_vector_space(
    name: str,
    products: list[dict],
    corpus_vecs: np.ndarray,
    queries: list[dict],
    query_vecs: np.ndarray,
    model_mem_mb: float,
    encode_ms_per_query: float,
) -> dict:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        store = VectorStore(
            path=tmp_dir,
            collection_name="emb_research",
            space="cosine",
        )
        ids = [p["id"] for p in products]
        docs = [build_searchable_text(p) for p in products]
        metas = [
            {
                "name": p["name"],
                "price": p["price"],
                "category": p["category"],
                "available": p["available"],
            }
            for p in products
        ]
        store.upsert_records(ids, docs, corpus_vecs.tolist(), metas)
        q_map = {q["query"]: vec.tolist() for q, vec in zip(queries, query_vecs)}
        adapter = PrecomputedSearchAdapter(store, q_map)
        rep = evaluate_queries(adapter, queries, top_k=5, max_distance=None)

    return {
        "name": name,
        "dim": int(corpus_vecs.shape[1]),
        "vec_bytes_per_item": int(corpus_vecs.shape[1] * 4),
        "model_mem_mb": model_mem_mb,
        "encode_ms": round(encode_ms_per_query, 2),
        "p_at_5": rep["avg_precision_at_k"],
        "r_at_5": rep["avg_recall_at_k"],
        "mrr": rep["mrr"],
        "ndcg_at_5": rep["avg_ndcg_at_k"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Embedding model & dimension research.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["sentence-transformers/all-MiniLM-L6-v2"],
        help="HuggingFace SentenceTransformer model names to compare.",
    )
    args = parser.parse_args()

    products = load_products_from_json()
    docs = [build_searchable_text(p) for p in products]
    queries = load_evaluation_queries()
    query_texts = [q["query"] for q in queries]

    rows = []
    for model_name in args.models:
        es = EmbeddingService(model_name=model_name)
        model_mem_mb = get_model_param_memory_mb(es)

        corpus_vecs = np.array(es.generate_embeddings(docs), dtype=np.float32)

        es.clear_cache()
        t0 = time.perf_counter()
        query_vecs = np.array(
            [es.generate_embedding(qt) for qt in query_texts],
            dtype=np.float32,
        )
        encode_ms = ((time.perf_counter() - t0) * 1000.0) / len(query_texts)

        short_name = model_name.split("/")[-1]
        rows.append(
            evaluate_vector_space(
                name=f"{short_name} (full)",
                products=products,
                corpus_vecs=corpus_vecs,
                queries=queries,
                query_vecs=query_vecs,
                model_mem_mb=model_mem_mb,
                encode_ms_per_query=encode_ms,
            )
        )

        # Dimensionality reduction experiments (SVD projection on catalog)
        # Note: max SVD rank for 8 docs is 8; we also test direct prefix truncation (Matryoshka-style)
        for target_dim in [128, 64]:
            # Truncation + re-normalization (works for any dim <= full_dim)
            trunc_c = corpus_vecs[:, :target_dim].copy()
            trunc_q = query_vecs[:, :target_dim].copy()
            trunc_c /= np.maximum(np.linalg.norm(trunc_c, axis=1, keepdims=True), 1e-12)
            trunc_q /= np.maximum(np.linalg.norm(trunc_q, axis=1, keepdims=True), 1e-12)
            rows.append(
                evaluate_vector_space(
                    name=f"{short_name} (trunc-{target_dim}d)",
                    products=products,
                    corpus_vecs=trunc_c,
                    queries=queries,
                    query_vecs=trunc_q,
                    model_mem_mb=model_mem_mb,
                    encode_ms_per_query=encode_ms,
                )
            )

        svd_c, svd_q = reduce_dimensions_svd(corpus_vecs, query_vecs, target_dim=8)
        rows.append(
            evaluate_vector_space(
                name=f"{short_name} (SVD-8d)",
                products=products,
                corpus_vecs=svd_c,
                queries=queries,
                query_vecs=svd_q,
                model_mem_mb=model_mem_mb,
                encode_ms_per_query=encode_ms,
            )
        )

    print("\n" + "=" * 104)
    print("STAGE 3: EMBEDDING MODEL & DIMENSIONALITY REDUCTION COMPARISON (36 QUERIES, K=5)")
    print("=" * 104)
    print(
        f"{'Variant':<28} | {'Dim':>4} | {'Vec(B)':>6} | {'Model(MB)':>9} | "
        f"{'Enc(ms)':>7} | {'P@5':>6} | {'R@5':>6} | {'MRR':>6} | {'NDCG@5':>6}"
    )
    print("-" * 104)
    for r in rows:
        print(
            f"{r['name']:<28} | {r['dim']:>4} | {r['vec_bytes_per_item']:>6} | "
            f"{r['model_mem_mb']:>9.2f} | {r['encode_ms']:>7.2f} | "
            f"{r['p_at_5']:>6.4f} | {r['r_at_5']:>6.4f} | "
            f"{r['mrr']:>6.4f} | {r['ndcg_at_5']:>6.4f}"
        )
    print("=" * 104)


if __name__ == "__main__":
    main()
