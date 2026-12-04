import numpy as np

from scripts.experiment_embedding_models import reduce_dimensions_svd
from src.performance_benchmark import generate_normalized_vectors


def test_reduce_dimensions_svd_preserves_normalization():
    corpus = generate_normalized_vectors(count=20, dim=64, seed=1)
    queries = generate_normalized_vectors(count=5, dim=64, seed=2)

    proj_c, proj_q = reduce_dimensions_svd(corpus, queries, target_dim=16)
    assert proj_c.shape == (20, 16)
    assert proj_q.shape == (5, 16)
    assert np.allclose(np.linalg.norm(proj_c, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(proj_q, axis=1), 1.0, atol=1e-5)
