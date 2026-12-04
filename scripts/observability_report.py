import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embedding_service import EmbeddingService
from src.evaluation import evaluate_queries, load_evaluation_queries
from src.observability import MetricsCollector, check_recall_degradation
from src.ranking_service import RerankerService
from src.retrieval_pipeline import PipelineConfig, RetrievalPipeline
from src.search_service import SearchService
from src.vector_store import VectorStore


def main() -> None:
    es = EmbeddingService()
    vs = VectorStore()
    reranker = RerankerService()
    pipeline = RetrievalPipeline(es, vs, reranker_service=reranker)
    collector = MetricsCollector()

    cfg = PipelineConfig(enable_dense=True, enable_keyword=True, enable_reranking=True)
    queries = load_evaluation_queries()

    for q_item in queries[:12]:
        es.clear_cache()
        out = pipeline.run(query=q_item["query"], top_k=5, config_override=cfg)
        timings = out["stage_timings_ms"]
        total_ms = sum(timings.values())
        collector.record_query(
            total_ms=total_ms,
            returned_count=out["returned_count"],
            embed_ms=timings.get("embed"),
            retrieval_ms=timings.get("dense", 0.0) + timings.get("keyword", 0.0),
            rerank_ms=timings.get("rerank"),
        )

    # Recall degradation check against calibrated Stage 3 baseline (0.8740)
    search_svc = SearchService(es, vs)
    current_eval = evaluate_queries(search_svc, queries, top_k=5, max_distance=0.80)
    recall_status = check_recall_degradation(
        baseline_recall=0.8740,
        current_recall=current_eval["avg_recall_at_k"],
        max_allowed_drop=0.05,
    )

    report = {
        "observability_snapshot": collector.snapshot(),
        "recall_health": recall_status,
    }
    print("\n=== STAGE 7: RETRIEVAL OBSERVABILITY REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
