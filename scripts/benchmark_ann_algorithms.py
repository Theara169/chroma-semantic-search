import sys
import tempfile
import time
from pathlib import Path

import chromadb
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.performance_benchmark import (
    compute_ann_recall_at_k,
    exact_cosine_topk,
    generate_normalized_vectors,
)


def _kmeans(vectors: np.ndarray, k: int, iters: int = 12, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Minimal NumPy k-means for experimental IVF and PQ codebooks."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(vectors), size=k, replace=False)
    centroids = vectors[idx].copy()

    labels = np.zeros(len(vectors), dtype=np.int32)
    for _ in range(iters):
        # Squared Euclidean distance to centroids
        dists = (
            np.sum(vectors ** 2, axis=1, keepdims=True)
            + np.sum(centroids ** 2, axis=1)
            - 2.0 * (vectors @ centroids.T)
        )
        labels = np.argmin(dists, axis=1)
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                centroids[c] = vectors[mask].mean(axis=0)
    return centroids, labels


class ExperimentalIVFFlat:
    """Pure-NumPy IVF-Flat index for experimental comparison."""

    def __init__(self, nlist: int = 32):
        self.nlist = nlist
        self.centroids: np.ndarray | None = None
        self.lists: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def build(self, vectors: np.ndarray) -> float:
        t0 = time.perf_counter()
        self.centroids, labels = _kmeans(vectors, k=self.nlist, iters=10)
        for c in range(self.nlist):
            mask = np.where(labels == c)[0]
            self.lists[c] = (mask, vectors[mask])
        return time.perf_counter() - t0

    def memory_bytes(self, vectors: np.ndarray) -> int:
        assert self.centroids is not None
        return vectors.nbytes + self.centroids.nbytes

    def search(self, query: np.ndarray, k: int = 10, nprobe: int = 4) -> list[int]:
        assert self.centroids is not None
        c_sims = self.centroids @ query
        probe_ids = np.argpartition(-c_sims, nprobe - 1)[:nprobe]

        cand_indices = []
        cand_vecs = []
        for cid in probe_ids:
            idxs, vecs = self.lists[int(cid)]
            if len(idxs) > 0:
                cand_indices.append(idxs)
                cand_vecs.append(vecs)

        if not cand_indices:
            return []
        all_idx = np.concatenate(cand_indices)
        all_vec = np.vstack(cand_vecs)
        sims = all_vec @ query
        top_n = min(k, len(sims))
        top_local = np.argpartition(-sims, top_n - 1)[:top_n]
        top_local = top_local[np.argsort(-sims[top_local])]
        return all_idx[top_local].tolist()


class ExperimentalPQ:
    """Pure-NumPy Product Quantization (PQ) index using Asymmetric Distance Computation."""

    def __init__(self, num_subspaces: int = 48, num_centroids: int = 64):
        self.m = num_subspaces
        self.k_sub = num_centroids
        self.codebooks: list[np.ndarray] = []
        self.codes: np.ndarray | None = None

    def build(self, vectors: np.ndarray) -> float:
        t0 = time.perf_counter()
        n, d = vectors.shape
        if d % self.m != 0:
            raise ValueError(f"Dimension {d} must be divisible by num_subspaces {self.m}.")
        sub_dim = d // self.m
        self.codebooks = []
        self.codes = np.zeros((n, self.m), dtype=np.uint8)

        for s in range(self.m):
            sub_vecs = vectors[:, s * sub_dim : (s + 1) * sub_dim]
            centroids, labels = _kmeans(sub_vecs, k=self.k_sub, iters=8, seed=42 + s)
            self.codebooks.append(centroids)
            self.codes[:, s] = labels.astype(np.uint8)

        return time.perf_counter() - t0

    def memory_bytes(self) -> int:
        assert self.codes is not None
        cb_bytes = sum(cb.nbytes for cb in self.codebooks)
        return self.codes.nbytes + cb_bytes

    def search(self, query: np.ndarray, k: int = 10) -> list[int]:
        assert self.codes is not None
        sub_dim = len(query) // self.m
        # Asymmetric inner-product lookup table (m x k_sub)
        lut = np.zeros((self.m, self.k_sub), dtype=np.float32)
        for s in range(self.m):
            q_sub = query[s * sub_dim : (s + 1) * sub_dim]
            lut[s] = self.codebooks[s] @ q_sub

        approx_sims = np.zeros(len(self.codes), dtype=np.float32)
        for s in range(self.m):
            approx_sims += lut[s, self.codes[:, s]]

        top_local = np.argpartition(-approx_sims, k - 1)[:k]
        top_local = top_local[np.argsort(-approx_sims[top_local])]
        return top_local.tolist()


def main() -> None:
    num_vectors = 2000
    dim = 384
    num_queries = 40
    k = 10

    corpus = generate_normalized_vectors(count=num_vectors, dim=dim, seed=42)
    queries = generate_normalized_vectors(count=num_queries, dim=dim, seed=99)

    exact_idx, exact_ms = exact_cosine_topk(corpus, queries, k=k)
    exact_id_lists = [[f"v_{i}" for i in row] for row in exact_idx]

    rows = [
        {
            "algorithm": "Exact Flat (NumPy)",
            "build_s": 0.0,
            "avg_ms": round(exact_ms, 3),
            "recall_at_10": 1.0000,
            "memory_mb": round(corpus.nbytes / (1024 * 1024), 3),
        }
    ]

    # 1. ChromaDB HNSW
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        client = chromadb.PersistentClient(path=tmp_dir)
        col = client.get_or_create_collection(
            name="hnsw_cmp",
            configuration={
                "hnsw": {
                    "space": "cosine",
                    "max_neighbors": 32,
                    "ef_construction": 200,
                    "ef_search": 100,
                }
            },
        )
        t0 = time.perf_counter()
        col.upsert(
            ids=[f"v_{i}" for i in range(num_vectors)],
            documents=[f"doc {i}" for i in range(num_vectors)],
            embeddings=corpus.tolist(),
        )
        build_s = time.perf_counter() - t0
        lats = []
        ann_ids = []
        for q in queries:
            qs = time.perf_counter()
            res = col.query(query_embeddings=[q.tolist()], n_results=k)
            lats.append((time.perf_counter() - qs) * 1000.0)
            ann_ids.append(res["ids"][0])
        idx_bytes = sum(p.stat().st_size for p in Path(tmp_dir).rglob("*") if p.is_file())
        rows.append(
            {
                "algorithm": "ChromaDB HNSW (M=32)",
                "build_s": round(build_s, 3),
                "avg_ms": round(sum(lats) / len(lats), 3),
                "recall_at_10": round(compute_ann_recall_at_k(exact_id_lists, ann_ids), 4),
                "memory_mb": round(idx_bytes / (1024 * 1024), 3),
            }
        )

    # 2. Experimental IVF-Flat (nlist=32, nprobe=2 and nprobe=8)
    ivf = ExperimentalIVFFlat(nlist=32)
    ivf_build = ivf.build(corpus)
    for nprobe in [2, 8]:
        lats = []
        ann_ids = []
        for q in queries:
            qs = time.perf_counter()
            hits = ivf.search(q, k=k, nprobe=nprobe)
            lats.append((time.perf_counter() - qs) * 1000.0)
            ann_ids.append([f"v_{i}" for i in hits])
        rows.append(
            {
                "algorithm": f"IVF-Flat (nprobe={nprobe})",
                "build_s": round(ivf_build, 3),
                "avg_ms": round(sum(lats) / len(lats), 3),
                "recall_at_10": round(compute_ann_recall_at_k(exact_id_lists, ann_ids), 4),
                "memory_mb": round(ivf.memory_bytes(corpus) / (1024 * 1024), 3),
            }
        )

    # 3. Experimental PQ (48 subspaces x 64 centroids -> 48 bytes/vector vs 1536 bytes)
    pq = ExperimentalPQ(num_subspaces=48, num_centroids=64)
    pq_build = pq.build(corpus)
    lats = []
    ann_ids = []
    for q in queries:
        qs = time.perf_counter()
        hits = pq.search(q, k=k)
        lats.append((time.perf_counter() - qs) * 1000.0)
        ann_ids.append([f"v_{i}" for i in hits])
    rows.append(
        {
            "algorithm": "Product Quant (48x64)",
            "build_s": round(pq_build, 3),
            "avg_ms": round(sum(lats) / len(lats), 3),
            "recall_at_10": round(compute_ann_recall_at_k(exact_id_lists, ann_ids), 4),
            "memory_mb": round(pq.memory_bytes() / (1024 * 1024), 3),
        }
    )

    print("\n" + "=" * 84)
    print(f"STAGE 2: ANN ALGORITHM COMPARISON ({num_vectors} vectors x {dim} dims, K={k})")
    print("=" * 84)
    print(
        f"{'Algorithm':<24} | {'Build(s)':>8} | {'Avg(ms)':>8} | {'Recall@10':>9} | {'Footprint(MB)':>13}"
    )
    print("-" * 84)
    for r in rows:
        print(
            f"{r['algorithm']:<24} | {r['build_s']:>8.3f} | {r['avg_ms']:>8.3f} | "
            f"{r['recall_at_10']:>9.4f} | {r['memory_mb']:>13.3f}"
        )
    print("=" * 84)


if __name__ == "__main__":
    main()
