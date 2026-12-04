import logging
import time
from typing import Any, Callable, TypeVar

from src.vector_store import VectorStore

logger = logging.getLogger(__name__)
T = TypeVar("T")


def retry_with_backoff(
    fn: Callable[[], T],
    max_retries: int = 3,
    base_delay_s: float = 0.05,
    retryable_exceptions: tuple[type[BaseException], ...] = (OSError, RuntimeError),
) -> T:
    """Execute fn with bounded exponential backoff on transient failures."""
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0.")

    attempt = 0
    while True:
        try:
            return fn()
        except retryable_exceptions as exc:
            if attempt >= max_retries:
                raise
            delay = base_delay_s * (2 ** attempt)
            logger.warning(
                "Transient error on attempt %d/%d (%s); retrying in %.3fs",
                attempt + 1,
                max_retries,
                exc,
                delay,
            )
            time.sleep(delay)
            attempt += 1


def check_model_compatibility(
    vector_store: VectorStore,
    expected_model_name: str,
    expected_model_version: str,
) -> dict[str, Any]:
    """Verify stored product vectors match the active embedding model and version."""
    records = vector_store.get_all_products()
    ids: list[str] = records.get("ids", [])
    metadatas: list[dict[str, Any]] = records.get("metadatas", [])

    mismatched_ids: list[str] = []
    legacy_ids: list[str] = []

    for i, pid in enumerate(ids):
        meta = (metadatas[i] or {}) if i < len(metadatas) else {}
        stored_model = meta.get("embedding_model")
        stored_version = meta.get("embedding_version")
        if stored_model is None:
            legacy_ids.append(pid)
        elif stored_model != expected_model_name or stored_version != expected_model_version:
            mismatched_ids.append(pid)

    return {
        "compatible": len(mismatched_ids) == 0,
        "total_records": len(ids),
        "mismatched_ids": mismatched_ids,
        "legacy_ids": legacy_ids,
    }
