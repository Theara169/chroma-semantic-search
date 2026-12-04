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


def test_model_info_and_validation_checks(embedding_service: EmbeddingService):
    info = embedding_service.get_model_info()
    assert info["dimension"] == 384
    assert info["pooling_mode"] == "mean"
    assert info["normalize_embeddings"] is True
    assert info["max_seq_length"] > 0

    # Empty input raises ValueError
    with pytest.raises(ValueError, match="empty"):
        embedding_service.generate_embedding("   ")
    with pytest.raises(ValueError, match="empty"):
        embedding_service.generate_embeddings(["valid text", "   "])

    # Dimension mismatch raises ValueError
    with pytest.raises(ValueError, match="dimension mismatch"):
        embedding_service.validate_embedding([0.1] * 10)

    # NaN/Inf raises ValueError
    bad_nan = [0.0] * 384
    bad_nan[0] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        embedding_service.validate_embedding(bad_nan)

    # Unnormalized vector raises ValueError when normalize_embeddings=True
    unnorm = [1.0] * 384
    with pytest.raises(ValueError, match="L2 norm"):
        embedding_service.validate_embedding(unnorm)


def test_configurable_max_seq_length():
    class StubModel:
        max_seq_length = 256
        device = "cpu"

        def get_sentence_embedding_dimension(self) -> int:
            return 4

        def encode(self, text, **kwargs):
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    svc = EmbeddingService(
        model_name="stub-model",
        model_version="v2",
        max_seq_length=128,
        model=StubModel(),
    )
    info = svc.get_model_info()
    assert info["model_name"] == "stub-model"
    assert info["model_version"] == "v2"
    assert info["max_seq_length"] == 128
    assert info["dimension"] == 4


def test_query_embedding_lru_cache():
    encode_calls = 0

    class CountingStubModel:
        max_seq_length = 128
        device = "cpu"

        def get_embedding_dimension(self) -> int:
            return 4

        def encode(self, text, **kwargs):
            nonlocal encode_calls
            encode_calls += 1
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    svc = EmbeddingService(cache_size=2, model=CountingStubModel())

    svc.generate_embedding("latte")
    svc.generate_embedding("latte")  # cache hit
    assert encode_calls == 1

    svc.generate_embedding("mocha")
    svc.generate_embedding("tea")  # evicts "latte" (LRU)
    assert encode_calls == 3

    svc.generate_embedding("latte")  # cache miss after eviction
    assert encode_calls == 4

    stats = svc.get_cache_stats()
    assert stats["size"] == 2
    assert stats["hits"] == 1
    assert stats["misses"] == 4

    svc.clear_cache()
    assert svc.get_cache_stats()["size"] == 0
