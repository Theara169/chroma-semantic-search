import numpy as np

from scripts.benchmark_ann_algorithms import ExperimentalIVFFlat, ExperimentalPQ
from src.performance_benchmark import generate_normalized_vectors


def test_experimental_ivf_flat_and_pq():
    corpus = generate_normalized_vectors(count=120, dim=32, seed=1)
    query = corpus[0]

    ivf = ExperimentalIVFFlat(nlist=8)
    ivf.build(corpus)
    hits_ivf = ivf.search(query, k=5, nprobe=4)
    assert 0 in hits_ivf
    assert len(hits_ivf) <= 5

    pq = ExperimentalPQ(num_subspaces=8, num_centroids=16)
    pq.build(corpus)
    hits_pq = pq.search(query, k=5)
    assert len(hits_pq) == 5
    # 120 vectors * 8 bytes = 960 bytes + small codebooks << raw 120*32*4 = 15360 bytes
    assert pq.memory_bytes() < corpus.nbytes
