from pathlib import Path

import pytest

from experiments.rag_pipeline import (
    ExperimentalRAGPipeline,
    chunk_by_sentences,
    chunk_by_words,
    evaluate_rag_pipeline,
)
from src.embedding_service import EmbeddingService


def test_chunking_strategies():
    text = "First sentence here. Second sentence is slightly longer. Third sentence ends it."
    sent_chunks = chunk_by_sentences(text, max_words_per_chunk=8)
    assert len(sent_chunks) >= 2

    word_chunks = chunk_by_words("one two three four five six seven", chunk_size=4, overlap=1)
    assert word_chunks == ["one two three four", "four five six seven"]


@pytest.fixture(scope="module")
def embedding_service() -> EmbeddingService:
    return EmbeddingService()


def test_rag_pipeline_grounding_citations_and_abstention(
    tmp_path: Path,
    embedding_service: EmbeddingService,
):
    docs = [
        {
            "id": "doc_cold_brew",
            "text": "Cold brew is steeped in cold water for 12 to 18 hours for a smooth taste.",
        },
        {
            "id": "doc_green_tea",
            "text": "Green tea should be brewed at 80 degrees Celsius for 2 minutes.",
        },
    ]
    eval_cases = [
        {"question": "How long is cold brew steeped?", "expected_doc_id": "doc_cold_brew"},
        {"question": "How do I repair a motorcycle engine?", "expected_doc_id": None},
    ]

    rag = ExperimentalRAGPipeline(embedding_service, tmp_path, max_distance=0.80)
    assert rag.ingest_documents(docs, chunking_strategy="sentence") == 2

    ans = rag.answer("How long is cold brew steeped?", top_k=2)
    assert not ans["abstained"]
    assert "[doc_cold_brew#0]" in ans["citations"]

    abstain = rag.answer("How do I repair a motorcycle engine?", top_k=2)
    assert abstain["abstained"] is True
    assert abstain["citations"] == []

    metrics = evaluate_rag_pipeline(rag, eval_cases, top_k=2)
    assert metrics["retrieval_hit_rate"] == pytest.approx(1.0)
    assert metrics["citation_rate"] == pytest.approx(1.0)
    assert metrics["abstention_accuracy"] == pytest.approx(1.0)
