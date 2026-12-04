import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embedding_service import EmbeddingService


def chunk_by_words(text: str, chunk_size: int = 40, overlap: int = 10) -> list[str]:
    """Fixed-size word chunking with overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size.")

    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])
        chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


def chunk_by_sentences(text: str, max_words_per_chunk: int = 45) -> list[str]:
    """Sentence-aware chunking that groups sentences up to max_words_per_chunk."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        word_count = len(sentence.split())
        if current and current_words + word_count > max_words_per_chunk:
            chunks.append(" ".join(current))
            current = [sentence]
            current_words = word_count
        else:
            current.append(sentence)
            current_words += word_count

    if current:
        chunks.append(" ".join(current))
    return chunks


def build_rag_context(retrieved_chunks: list[dict[str, Any]], max_chars: int = 1500) -> str:
    """Format retrieved chunks into a cited context block within a character budget."""
    blocks: list[str] = []
    used = 0
    for item in retrieved_chunks:
        citation = f"[{item['doc_id']}#{item['chunk_index']}]"
        block = f"{citation} {item['text']}"
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        used += len(block) + 1
    return "\n".join(blocks)


def build_rag_prompt(question: str, context: str) -> str:
    """Construct a grounded prompt instructing the generator to cite sources or abstain."""
    return (
        "Answer the question using ONLY the provided context. "
        "Include source citations like [doc_id#chunk_idx]. "
        "If the context does not contain the answer, say 'I do not have enough information.'\n\n"
        f"Context:\n{context or '(no relevant context)'}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def extractive_grounded_generator(question: str, retrieved_chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic grounded generator that synthesizes an answer with explicit citations."""
    if not retrieved_chunks:
        return {
            "answer": "I do not have enough information in the knowledge base to answer that.",
            "citations": [],
            "abstained": True,
        }

    top_chunks = retrieved_chunks[:2]
    citations = [f"[{c['doc_id']}#{c['chunk_index']}]" for c in top_chunks]
    evidence = " ".join(f"{c['text']} [{c['doc_id']}#{c['chunk_index']}]" for c in top_chunks)
    return {
        "answer": evidence,
        "citations": citations,
        "abstained": False,
    }


class ExperimentalRAGPipeline:
    """Self-contained experimental RAG pipeline isolated from the product search app."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        db_dir: Path,
        max_distance: float = 0.80,
        generator_fn: Callable[[str, list[dict[str, Any]]], dict[str, Any]] | None = None,
    ):
        self.embedding_service = embedding_service
        self.max_distance = max_distance
        self.generator_fn = generator_fn or extractive_grounded_generator
        self.client = chromadb.PersistentClient(path=str(db_dir))
        self.collection = self.client.get_or_create_collection(
            name="rag_knowledge_base",
            configuration={"hnsw": {"space": "cosine"}},
        )

    def ingest_documents(
        self,
        documents: list[dict[str, str]],
        chunking_strategy: str = "sentence",
    ) -> int:
        """Chunk documents, embed chunks, and store with doc_id/chunk_index metadata."""
        chunk_ids: list[str] = []
        chunk_texts: list[str] = []
        chunk_metas: list[dict[str, Any]] = []

        for doc in documents:
            doc_id = doc["id"]
            text = doc["text"]
            chunks = (
                chunk_by_sentences(text)
                if chunking_strategy == "sentence"
                else chunk_by_words(text)
            )
            for idx, chunk_text in enumerate(chunks):
                chunk_ids.append(f"{doc_id}__chunk_{idx}")
                chunk_texts.append(chunk_text)
                chunk_metas.append(
                    {
                        "doc_id": doc_id,
                        "title": doc.get("title", doc_id),
                        "chunk_index": idx,
                    }
                )

        if not chunk_texts:
            return 0

        embeddings = self.embedding_service.generate_embeddings(chunk_texts)
        self.collection.upsert(
            ids=chunk_ids,
            documents=chunk_texts,
            embeddings=embeddings,
            metadatas=chunk_metas,
        )
        return len(chunk_texts)

    def retrieve(self, question: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieve relevant chunks filtered by max_distance."""
        total = self.collection.count()
        if total == 0:
            return []

        q_vec = self.embedding_service.generate_embedding(question)
        raw = self.collection.query(query_embeddings=[q_vec], n_results=min(top_k, total))

        hits: list[dict[str, Any]] = []
        for i, cid in enumerate(raw["ids"][0]):
            dist = float(raw["distances"][0][i])
            if dist > self.max_distance:
                continue
            meta = raw["metadatas"][0][i]
            hits.append(
                {
                    "chunk_id": cid,
                    "doc_id": meta["doc_id"],
                    "chunk_index": meta["chunk_index"],
                    "text": raw["documents"][0][i],
                    "distance": dist,
                }
            )
        return hits

    def answer(self, question: str, top_k: int = 3) -> dict[str, Any]:
        """Run retrieve -> context -> prompt -> grounded generation."""
        retrieved = self.retrieve(question, top_k=top_k)
        context = build_rag_context(retrieved)
        prompt = build_rag_prompt(question, context)
        generated = self.generator_fn(question, retrieved)
        return {
            "question": question,
            "retrieved": retrieved,
            "prompt": prompt,
            "answer": generated["answer"],
            "citations": generated["citations"],
            "abstained": generated["abstained"],
        }


def evaluate_rag_pipeline(
    rag: ExperimentalRAGPipeline,
    eval_cases: list[dict[str, Any]],
    top_k: int = 3,
) -> dict[str, float]:
    """Evaluate retrieval Hit@K, citation presence, and abstention accuracy."""
    relevant_total = 0
    retrieval_hits = 0
    grounded_answers = 0
    unanswerable_total = 0
    correct_abstentions = 0

    for case in eval_cases:
        out = rag.answer(case["question"], top_k=top_k)
        expected_doc = case.get("expected_doc_id")

        if expected_doc is None:
            unanswerable_total += 1
            if out["abstained"]:
                correct_abstentions += 1
        else:
            relevant_total += 1
            retrieved_docs = {c["doc_id"] for c in out["retrieved"]}
            if expected_doc in retrieved_docs:
                retrieval_hits += 1
            if out["citations"] and not out["abstained"]:
                grounded_answers += 1

    return {
        "retrieval_hit_rate": retrieval_hits / relevant_total if relevant_total else 0.0,
        "citation_rate": grounded_answers / relevant_total if relevant_total else 0.0,
        "abstention_accuracy": (
            correct_abstentions / unanswerable_total if unanswerable_total else 0.0
        ),
    }


def main() -> None:
    docs = [
        {
            "id": "brewing_guide",
            "title": "Cold Brew Guide",
            "text": (
                "Cold brew coffee is steeped in cold water for 12 to 18 hours. "
                "This slow extraction produces lower acidity and a smooth chocolatey flavor. "
                "Serve cold brew over ice with optional milk."
            ),
        },
        {
            "id": "espresso_guide",
            "title": "Espresso & Milk Drinks",
            "text": (
                "A Cappuccino combines one shot of espresso with steamed milk and thick milk foam. "
                "An Iced Latte uses cold espresso poured over fresh milk and ice cubes. "
                "A Mocha blends espresso with rich chocolate syrup and steamed milk."
            ),
        },
        {
            "id": "tea_guide",
            "title": "Green Tea Preparation",
            "text": (
                "Green tea leaves should be brewed in hot water around 80 degrees Celsius for 2 to 3 minutes. "
                "Boiling water can make green tea bitter."
            ),
        },
    ]
    eval_cases = [
        {"question": "How long should cold brew coffee steep?", "expected_doc_id": "brewing_guide"},
        {"question": "What temperature water should be used for green tea?", "expected_doc_id": "tea_guide"},
        {"question": "What is in an Iced Latte?", "expected_doc_id": "espresso_guide"},
        {"question": "How do I replace a car alternator?", "expected_doc_id": None},
    ]

    es = EmbeddingService()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        rag = ExperimentalRAGPipeline(es, Path(tmp_dir), max_distance=0.80)
        num_chunks = rag.ingest_documents(docs, chunking_strategy="sentence")
        metrics = evaluate_rag_pipeline(rag, eval_cases, top_k=2)

        print("\n=== STAGE 6: EXPERIMENTAL RAG PIPELINE ===")
        print(f"Ingested chunks: {num_chunks}")
        print(f"Evaluation metrics: {metrics}")

        sample = rag.answer("How long should cold brew coffee steep?", top_k=2)
        print("\nSample Grounded Answer:")
        print("  Answer:", sample["answer"])
        print("  Citations:", sample["citations"])


if __name__ == "__main__":
    main()
