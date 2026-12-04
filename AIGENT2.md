# AIAgent.md — Advanced Vector Database Research and Engineering

## Mission

My existing vector database project has completed its previous 10 development stages.

I now want to advance it toward the engineering principles used in modern large-scale retrieval systems.

This phase is focused on understanding internal algorithms, conducting experiments, evaluating trade-offs, and improving the architecture.

Do not assume that every previous stage is correct. Audit the existing implementation first.

## Stage 1 — Vector Database Internals

Investigate:

- How ChromaDB stores embeddings.
- Collection and segment architecture.
- Persistent storage.
- Metadata storage and indexing.
- HNSW index lifecycle.
- Query execution flow.
- Data updates and deletion.

Explain the internal data flow and identify what can be verified from the actual implementation versus what requires external documentation.

## Stage 2 — ANN Algorithm Comparison

Study and compare:

- HNSW.
- IVF.
- IVF-Flat.
- IVF-PQ.
- Product Quantization.
- DiskANN.

Explain how each algorithm works, its strengths, limitations, memory requirements, and suitable use cases.

Do not implement an algorithm inside ChromaDB if the installed version does not support it.

Use a separate experimental benchmark where necessary.

## Stage 3 — Embedding Model Research

Investigate:

- Bi-encoder architectures.
- Contrastive learning.
- Transformer embeddings.
- Domain-specific embeddings.
- Fine-tuning.
- Embedding model evaluation.
- Dimensionality reduction.

Experiment with multiple suitable embedding models.

Compare retrieval quality, inference latency, memory usage, and vector dimensions using the same dataset.

## Stage 4 — Advanced Retrieval Algorithms

Investigate:

- Query expansion.
- Multi-query retrieval.
- Hybrid retrieval.
- BM25.
- Reciprocal Rank Fusion.
- Cross-encoder reranking.
- Relevance feedback.
- Query intent classification.

Evaluate each technique against the existing baseline.

## Stage 5 — Distributed Vector Database Architecture

Study:

- Horizontal scaling.
- Sharding.
- Replication.
- Partitioning.
- Distributed indexing.
- Data consistency.
- Failure recovery.
- Load balancing.

Create architecture diagrams and a small simulation or separate proof of concept where appropriate.

Do not claim that the existing local ChromaDB installation supports distributed functionality unless verified.

## Stage 6 — RAG Architecture

Build a separate experimental RAG pipeline.

Study:

- Document ingestion.
- Chunking strategies.
- Embedding generation.
- Vector retrieval.
- Context construction.
- Prompt construction.
- Grounded generation.
- Citation and source tracking.
- RAG evaluation.

Keep the RAG experiment separate from the existing product search application.

## Stage 7 — Retrieval Observability

Investigate:

- Query latency.
- Retrieval latency.
- Embedding latency.
- Reranking latency.
- Throughput.
- Memory consumption.
- Error rates.
- Recall degradation.
- Data ingestion monitoring.

Build dashboards or structured reports where useful.

## Stage 8 — Large-Scale Benchmarking

Create reproducible experiments using progressively larger datasets.

Compare:

- 1,000 vectors.
- 10,000 vectors.
- 100,000 vectors.
- Larger datasets only if hardware permits.

Measure:

- Recall@K.
- Precision@K.
- MRR.
- NDCG@K.
- P50, P95 and P99 latency.
- Index construction time.
- Memory consumption.

Document hardware and experimental conditions.

Do not fabricate benchmark results or claim large-scale performance based on small experiments.

## Stage 9 — Production Reliability

Investigate:

- Backup and recovery.
- Database migrations.
- Model version compatibility.
- Concurrent ingestion.
- Request timeouts.
- Retry strategies.
- Failure handling.
- Monitoring.
- Security and tenant isolation.

Implement improvements only when supported by the current architecture.

## Stage 10 — Engineering Research Report

Produce a technical report containing:

1. Existing architecture.
2. Algorithm explanations.
3. Experiment methodology.
4. Benchmark results.
5. Performance comparisons.
6. Limitations.
7. Architecture diagrams.
8. Engineering recommendations.
9. Suggested next research directions.

## Strict Development Rules

- Inspect before modifying.
- Do not rewrite working code unnecessarily.
- Do not fabricate implementation details.
- Do not fabricate benchmark results.
- Separate theory, verified implementation, and experimental findings.
- Use isolated experiments for unsupported algorithms.
- Add tests to implementation changes.
- Explain the reason behind every major engineering decision.
- Work incrementally and wait for approval before major changes.

My goal is to understand how modern vector databases and large-scale retrieval systems work internally, not merely to accumulate features.