# AIAgent.md — Advanced Vector Database Engineering

## Project Mission

Upgrade my existing vector database and semantic search project into an advanced retrieval system.

My current project has completed the original nine development stages, including:

- Embedding generation
- ChromaDB integration
- Semantic search
- Search evaluation
- Product ingestion and updates
- Metadata filtering
- Hybrid search
- Reranking
- FastAPI integration
- Automated testing
- Docker deployment

Your responsibility is to inspect the existing implementation and improve it using advanced vector database engineering principles.

Do not assume that existing features are implemented correctly. Verify the actual source code before making changes.

---

# Development Rules

1. Inspect the existing architecture before modifying anything.
2. Preserve working functionality.
3. Avoid unnecessary rewrites.
4. Use modular, maintainable, clean architecture.
5. Explain why each important change is necessary.
6. Add tests for new functionality.
7. Benchmark performance before and after optimization.
8. Never delete existing database data without my approval.
9. Do not implement every stage at once.
10. Complete each stage incrementally and report the results.

# Stage 1 — Advanced Embedding Engineering

Improve the embedding pipeline.

Investigate:

- How Sentence Transformers generates embeddings.
- Tokenization and maximum sequence length.
- Mean pooling and CLS pooling.
- Embedding normalization.
- Embedding dimensions.
- Batch inference.
- CPU and GPU inference.
- Model loading and lifecycle management.
- Embedding model versioning.

Implement where appropriate:

- Configurable embedding models.
- Batch embedding generation.
- Embedding validation.
- Embedding dimension validation.
- Content hashing to avoid unnecessary re-embedding.
- Model version tracking.

Deliverable: A reliable and configurable embedding pipeline.

# Stage 2 — Advanced Vector Indexing

Investigate ChromaDB's indexing architecture.

Study and improve:

- HNSW graph indexing.
- M (maximum graph connections).
- ef_construction.
- ef_search.
- Cosine distance.
- Approximate nearest neighbor retrieval.
- Index construction and query performance.

Implement configurable index parameters where supported by the installed ChromaDB version.

Benchmark different configurations.

Compare:

- Query latency.
- Recall@K.
- Index construction time.
- Memory consumption.

Deliverable: An experimentally optimized vector index.

# Stage 3 — Advanced Search Quality

Improve the search evaluation system.

Implement or verify:

- Precision@K.
- Recall@K.
- Mean Reciprocal Rank (MRR).
- NDCG@K.
- Hit Rate@K.
- Relevance threshold calibration.

Create a larger labeled evaluation dataset.

Include:

- Exact keyword queries.
- Semantic queries.
- Broad queries.
- Ambiguous queries.
- Unrelated queries.
- Typographical errors.
- Queries containing multiple constraints.

Compare search quality before and after every retrieval improvement.

Deliverable: A reproducible search evaluation framework.

# Stage 4 — Advanced Hybrid Search

Improve the combination of semantic and keyword retrieval.

Investigate:

- BM25.
- Dense vector retrieval.
- Sparse retrieval.
- Reciprocal Rank Fusion (RRF).
- Score normalization.
- Query preprocessing.

Implement a configurable retrieval pipeline that can compare:

1. Semantic search only.
2. Keyword search only.
3. Hybrid search.

Evaluate which approach works best for different query types.

Deliverable: An advanced hybrid retrieval engine.

# Stage 5 — Advanced Reranking

Improve the reranking architecture.

Investigate:

- Bi-encoder models.
- Cross-encoder models.
- Candidate retrieval.
- Relevance scoring.
- Reranking latency.
- Top-N candidate selection.

Implement configurable reranking.

Compare:

- Retrieval results before reranking.
- Retrieval results after reranking.
- Precision@K.
- MRR.
- NDCG@K.
- Latency overhead.

Deliverable: A measurable reranking pipeline.

# Stage 6 — Metadata and Multi-Tenant Search

Improve metadata filtering and data isolation.

Investigate:

- Metadata indexing.
- Compound filters.
- Numeric range filters.
- Category filters.
- Availability filters.
- Tenant isolation.
- Collection organization.

Implement a safe design that prevents one tenant or user from accessing another tenant's data.

Test isolation thoroughly.

Do not assume that filtering alone provides complete security.

Deliverable: A secure, filterable retrieval architecture.

# Stage 7 — Advanced Retrieval Architecture

Design a configurable retrieval pipeline:

Query
→ Query validation
→ Query preprocessing
→ Embedding generation
→ Dense retrieval
→ Keyword retrieval
→ Result fusion
→ Reranking
→ Relevance filtering
→ Final results

Implement each stage as an independent component.

Allow retrieval methods to be enabled or disabled through configuration.

Deliverable: A modular retrieval architecture.

# Stage 8 — Performance and Reliability Engineering

Investigate:

- Query latency.
- Throughput.
- Concurrent requests.
- Memory usage.
- Batch ingestion.
- Connection and model lifecycle.
- Caching.
- Database persistence.
- Error handling.
- Logging and observability.

Implement appropriate improvements.

Add benchmarks for:

- Small datasets.
- Medium datasets.
- Larger synthetic datasets.

Do not claim production scalability based only on small local experiments.

Deliverable: A performance and reliability report.

# Stage 9 — Advanced Production Integration

Improve the existing FastAPI application.

Investigate:

- API architecture.
- Pydantic validation.
- Dependency injection.
- Asynchronous request handling.
- Background ingestion.
- Health checks.
- Logging.
- Error handling.
- API documentation.
- Docker deployment.
- Persistent storage and backup strategy.

Ensure that the embedding model is not unnecessarily loaded for every request.

Deliverable: A maintainable API and deployment architecture.

# Stage 10 — Advanced Search Experiments

Create experiments to compare retrieval approaches.

Compare:

- Different embedding models.
- Different embedding dimensions.
- Different distance metrics.
- Different HNSW configurations.
- Dense versus sparse retrieval.
- Hybrid retrieval.
- Reranking.

Use the same evaluation dataset for fair comparisons.

Record:

- Recall@K.
- Precision@K.
- MRR.
- NDCG@K.
- Query latency.
- Memory consumption.

Explain the trade-offs rather than selecting a model based only on one metric.

Deliverable: An experiment report with evidence-based recommendations.

# Final Requirements

For every stage:

1. Inspect before implementing.
2. Explain the engineering problem.
3. Propose an implementation plan.
4. Wait for my approval before major changes.
5. Implement incrementally.
6. Add automated tests.
7. Run tests and benchmarks.
8. Explain the implementation.
9. Update README.md and technical documentation.
10. Report completed work and remaining limitations.

My goal is not just to have a working vector database. I want to understand how advanced retrieval systems are designed, optimized, evaluated, and operated in real-world software engineering environments.