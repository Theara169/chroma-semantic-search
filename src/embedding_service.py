import logging
import math
import threading
from collections import OrderedDict
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_DEVICE,
    EMBEDDING_LOCAL_FILES_ONLY,
    EMBEDDING_MAX_SEQ_LENGTH,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_MODEL_VERSION,
)

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Configurable Sentence Transformer embedding service with validation and version tracking."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        model_version: str = EMBEDDING_MODEL_VERSION,
        device: str | None = EMBEDDING_DEVICE,
        max_seq_length: int | None = EMBEDDING_MAX_SEQ_LENGTH,
        normalize_embeddings: bool = True,
        local_files_only: bool = EMBEDDING_LOCAL_FILES_ONLY,
        cache_size: int = 256,
        model: Any | None = None,
    ):
        self.model_name = model_name
        self.model_version = model_version
        self.normalize_embeddings = normalize_embeddings
        self._cache_size = max(0, int(cache_size))
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._cache_hits = 0
        self._cache_misses = 0

        if model is not None:
            self.model = model
        else:
            logger.info("Loading embedding model '%s' (device=%s)...", model_name, device or "auto")
            self.model = SentenceTransformer(
                model_name,
                device=device,
                local_files_only=local_files_only,
            )

        if max_seq_length is not None:
            if max_seq_length <= 0:
                raise ValueError("max_seq_length must be a positive integer.")
            self.model.max_seq_length = max_seq_length

        if hasattr(self.model, "get_embedding_dimension"):
            self.dimension: int = int(self.model.get_embedding_dimension())
        else:
            self.dimension = int(self.model.get_sentence_embedding_dimension())
        logger.info(
            "Embedding model loaded: name=%s version=%s dim=%d max_seq_length=%s",
            self.model_name,
            self.model_version,
            self.dimension,
            getattr(self.model, "max_seq_length", None),
        )

    def get_model_info(self) -> dict[str, Any]:
        """Return model configuration, pooling details, device, and version metadata."""
        pooling_mode = "unknown"
        if hasattr(self.model, "named_modules"):
            for _, module in self.model.named_modules():
                if module.__class__.__name__ == "Pooling":
                    if getattr(module, "pooling_mode", None):
                        pooling_mode = str(module.pooling_mode)
                    elif getattr(module, "pooling_mode_mean_tokens", False):
                        pooling_mode = "mean"
                    elif getattr(module, "pooling_mode_cls_token", False):
                        pooling_mode = "cls"
                    elif getattr(module, "pooling_mode_max_tokens", False):
                        pooling_mode = "max"
                    break

        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "dimension": self.dimension,
            "max_seq_length": getattr(self.model, "max_seq_length", None),
            "device": str(getattr(self.model, "device", "unknown")),
            "pooling_mode": pooling_mode,
            "normalize_embeddings": self.normalize_embeddings,
        }

    def validate_embedding(self, vector: np.ndarray | list[float]) -> None:
        """Validate embedding dimensionality, numerical finiteness, and normalization."""
        arr = np.asarray(vector, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D embedding vector, got shape {arr.shape}.")
        if arr.shape[0] != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.dimension}, got {arr.shape[0]}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Embedding contains NaN or infinite values.")

        if self.normalize_embeddings:
            norm = float(np.linalg.norm(arr))
            if not math.isclose(norm, 1.0, rel_tol=1e-3, abs_tol=1e-3):
                raise ValueError(
                    f"Normalized embedding L2 norm expected ~1.0, got {norm:.6f}."
                )

    def get_cache_stats(self) -> dict[str, Any]:
        """Return query embedding cache hit/miss statistics."""
        with self._cache_lock:
            total = self._cache_hits + self._cache_misses
            return {
                "size": len(self._cache),
                "maxsize": self._cache_size,
                "hits": self._cache_hits,
                "misses": self._cache_misses,
                "hit_rate": round(self._cache_hits / total, 4) if total else 0.0,
            }

    def clear_cache(self) -> None:
        """Clear cached query embeddings and reset counters."""
        with self._cache_lock:
            self._cache.clear()
            self._cache_hits = 0
            self._cache_misses = 0

    def generate_embedding(self, text: str) -> list[float]:
        """Generate and validate a single text embedding with LRU caching."""
        if not text or not text.strip():
            raise ValueError("Input text for embedding cannot be empty.")

        if self._cache_size > 0:
            with self._cache_lock:
                if text in self._cache:
                    self._cache.move_to_end(text)
                    self._cache_hits += 1
                    return list(self._cache[text])
                self._cache_misses += 1

        embedding = self.model.encode(
            text,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )
        self.validate_embedding(embedding)
        result = embedding.tolist()

        if self._cache_size > 0:
            with self._cache_lock:
                self._cache[text] = result
                self._cache.move_to_end(text)
                if len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)

        return list(result)

    def generate_embeddings(
        self,
        texts: list[str],
        batch_size: int = EMBEDDING_BATCH_SIZE,
    ) -> list[list[float]]:
        """Generate and validate embeddings for a batch of texts."""
        if not texts:
            return []
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if any(not text or not text.strip() for text in texts):
            raise ValueError("Batch contains empty text; all texts must be non-empty.")

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )
        for vec in embeddings:
            self.validate_embedding(vec)
        return embeddings.tolist()
