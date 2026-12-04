from types import SimpleNamespace

import pytest

from api.routes.health import get_metrics
from src.observability import MetricsCollector, check_recall_degradation


def test_metrics_collector_and_recall_degradation():
    collector = MetricsCollector(max_samples=100)
    collector.record_query(total_ms=20.0, returned_count=3, embed_ms=10.0, retrieval_ms=4.0, rerank_ms=6.0)
    collector.record_query(total_ms=40.0, returned_count=0, embed_ms=15.0, retrieval_ms=5.0, rerank_ms=20.0)
    collector.record_error()
    collector.record_ingestion({"inserted": 2, "reembedded": 1, "metadata_updated": 0, "unchanged": 5})

    snap = collector.snapshot()
    assert snap["queries"]["total"] == 3
    assert snap["queries"]["errors"] == 1
    assert snap["queries"]["error_rate"] == pytest.approx(1 / 3, rel=1e-3)
    assert snap["queries"]["empty_results"] == 1
    assert snap["latency_ms"]["total"]["avg_ms"] == pytest.approx(30.0)
    assert snap["latency_ms"]["embedding"]["p50_ms"] >= 10.0
    assert snap["ingestion"]["inserted"] == 2
    assert snap["memory"]["python_heap_current_mb"] >= 0.0

    # FastAPI /metrics route
    fake_req = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(metrics_collector=collector)))
    route_snap = get_metrics(fake_req)
    assert route_snap["queries"]["total"] == 3

    # Recall degradation check
    ok_check = check_recall_degradation(baseline_recall=0.87, current_recall=0.85, max_allowed_drop=0.05)
    assert ok_check["degraded"] is False

    bad_check = check_recall_degradation(baseline_recall=0.87, current_recall=0.75, max_allowed_drop=0.05)
    assert bad_check["degraded"] is True
    assert bad_check["recall_drop"] == pytest.approx(0.12)
