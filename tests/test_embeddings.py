import math

import numpy as np
import pytest

from src.embedding_service import EmbeddingService


@pytest.fixture(scope="module")
def embedding_service() -> EmbeddingService:
    return EmbeddingService()


def test_single_embedding_generation_dimensions_and_norm(embedding_service: EmbeddingService):
    vec = embedding_service.generate_embedding("I want a cold coffee with milk")
    assert isinstance(vec, list)
    assert len(vec) == 384
    assert all(isinstance(x, float) for x in vec)

    norm = float(np.linalg.norm(vec))
    assert math.isclose(norm, 1.0, rel_tol=1e-5, abs_tol=1e-5)


def test_batch_embedding_generation_and_normalization(embedding_service: EmbeddingService):
    texts = [
        "Product: Cappuccino. Description: Espresso coffee mixed with steamed milk.",
        "Product: Iced Latte. Description: Cold espresso mixed with fresh milk and ice.",
        "Product: Green Tea. Description: A refreshing drink prepared from green tea leaves.",
    ]
    vectors = embedding_service.generate_embeddings(texts, batch_size=2)
    assert len(vectors) == 3
    for vec in vectors:
        assert len(vec) == 384
        norm = float(np.linalg.norm(vec))
        assert math.isclose(norm, 1.0, rel_tol=1e-5, abs_tol=1e-5)


def test_embedding_determinism_and_semantic_ordering(embedding_service: EmbeddingService):
    query = "cold coffee with milk"
    v1 = np.array(embedding_service.generate_embedding(query))
    v2 = np.array(embedding_service.generate_embedding(query))
    assert np.allclose(v1, v2, atol=1e-6)

    latte = np.array(
        embedding_service.generate_embedding(
            "Product: Iced Latte. Description: Cold espresso mixed with fresh milk and ice."
        )
    )
    moto = np.array(
        embedding_service.generate_embedding("How can I repair my motorcycle?")
    )

    sim_latte = float(np.dot(v1, latte))
    sim_moto = float(np.dot(v1, moto))
    assert sim_latte > sim_moto
