import threading
import time
import tracemalloc
from collections import deque
from typing import Any


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(int((pct / 100.0) * len(ordered)), len(ordered) - 1)
    return round(ordered[idx], 3)


def get_memory_snapshot_mb() -> dict[str, float]:
    """Return Python heap memory telemetry (via tracemalloc if active)."""
    if not tracemalloc.is_tracing():
        tracemalloc.start()
    current, peak = tracemalloc.get_traced_memory()
    return {
        "python_heap_current_mb": round(current / (1024 * 1024), 3),
        "python_heap_peak_mb": round(peak / (1024 * 1024), 3),
    }


def check_recall_degradation(
    baseline_recall: float,
    current_recall: float,
    max_allowed_drop: float = 0.05,
) -> dict[str, Any]:
    """Detect whether retrieval recall degraded beyond an acceptable threshold."""
    drop = round(baseline_recall - current_recall, 4)
    return {
        "baseline_recall": round(baseline_recall, 4),
        "current_recall": round(current_recall, 4),
        "recall_drop": drop,
        "max_allowed_drop": max_allowed_drop,
        "degraded": drop > max_allowed_drop,
    }


class MetricsCollector:
    """Thread-safe collector for retrieval, embedding, reranking, and ingestion telemetry."""

    def __init__(self, max_samples: int = 1000):
        self._lock = threading.Lock()
        self._start_time = time.perf_counter()
        self._total_queries = 0
        self._error_count = 0
        self._empty_result_count = 0

        self._query_latencies: deque[float] = deque(maxlen=max_samples)
        self._embed_latencies: deque[float] = deque(maxlen=max_samples)
        self._retrieval_latencies: deque[float] = deque(maxlen=max_samples)
        self._rerank_latencies: deque[float] = deque(maxlen=max_samples)

        self._ingestion_runs = 0
        self._ingestion_errors = 0
        self._ingested_inserted = 0
        self._ingested_reembedded = 0
        self._ingested_metadata_updated = 0
        self._ingested_unchanged = 0

    def record_query(
        self,
        total_ms: float,
        returned_count: int,
        embed_ms: float | None = None,
        retrieval_ms: float | None = None,
        rerank_ms: float | None = None,
    ) -> None:
        with self._lock:
            self._total_queries += 1
            if returned_count == 0:
                self._empty_result_count += 1
            self._query_latencies.append(total_ms)
            if embed_ms is not None:
                self._embed_latencies.append(embed_ms)
            if retrieval_ms is not None:
                self._retrieval_latencies.append(retrieval_ms)
            if rerank_ms is not None:
                self._rerank_latencies.append(rerank_ms)

    def record_error(self) -> None:
        with self._lock:
            self._total_queries += 1
            self._error_count += 1

    def record_ingestion(self, summary: dict[str, int] | None = None, failed: bool = False) -> None:
        with self._lock:
            self._ingestion_runs += 1
            if failed:
                self._ingestion_errors += 1
            elif summary:
                self._ingested_inserted += summary.get("inserted", 0)
                self._ingested_reembedded += summary.get("reembedded", 0)
                self._ingested_metadata_updated += summary.get("metadata_updated", 0)
                self._ingested_unchanged += summary.get("unchanged", 0)

    def snapshot(self) -> dict[str, Any]:
        """Return an aggregated observability snapshot."""
        with self._lock:
            uptime_s = max(time.perf_counter() - self._start_time, 1e-6)
            q_list = list(self._query_latencies)
            e_list = list(self._embed_latencies)
            r_list = list(self._retrieval_latencies)
            rr_list = list(self._rerank_latencies)

            def _stats(vals: list[float]) -> dict[str, float]:
                return {
                    "avg_ms": round(sum(vals) / len(vals), 3) if vals else 0.0,
                    "p50_ms": _percentile(vals, 50),
                    "p95_ms": _percentile(vals, 95),
                }

            return {
                "uptime_s": round(uptime_s, 2),
                "queries": {
                    "total": self._total_queries,
                    "errors": self._error_count,
                    "error_rate": round(
                        self._error_count / self._total_queries, 4
                    )
                    if self._total_queries
                    else 0.0,
                    "empty_results": self._empty_result_count,
                    "empty_result_rate": round(
                        self._empty_result_count / self._total_queries, 4
                    )
                    if self._total_queries
                    else 0.0,
                    "throughput_qps": round(self._total_queries / uptime_s, 2),
                },
                "latency_ms": {
                    "total": _stats(q_list),
                    "embedding": _stats(e_list),
                    "retrieval": _stats(r_list),
                    "reranking": _stats(rr_list),
                },
                "ingestion": {
                    "runs": self._ingestion_runs,
                    "errors": self._ingestion_errors,
                    "inserted": self._ingested_inserted,
                    "reembedded": self._ingested_reembedded,
                    "metadata_updated": self._ingested_metadata_updated,
                    "unchanged": self._ingested_unchanged,
                },
                "memory": get_memory_snapshot_mb(),
            }
