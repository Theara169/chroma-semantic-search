# Vector Database Project — Engineering Understanding Audit

I have completed all nine implementation stages in my `AIAgent.md`.

Now I want to move from implementation to deep engineering understanding.

Do not immediately modify or rewrite the project.

First, inspect the entire repository and prepare a detailed engineering audit.

## 1. Architecture understanding
- Explain the complete project architecture.
- Explain the responsibility of every module.
- Trace the complete data flow from product ingestion to search results.
- Explain how the embedding model, ChromaDB, search service, and API communicate.

## 2. Embedding internals
- Explain how Sentence Transformers converts text into vectors.
- Explain tokenization, model inference, pooling, vector dimensions, and normalization.
- Identify where these operations happen in the source code.

## 3. Vector mathematics
- Explain cosine similarity, cosine distance, dot product, and Euclidean distance.
- Identify which distance metric the project actually uses.
- Verify whether the implementation interprets distances correctly.

## 4. ANN and HNSW
- Explain how ANN works.
- Explain HNSW graph construction and search.
- Explain M, ef_construction, and ef_search.
- Identify which HNSW settings are configured in the project.
- Explain their performance and accuracy trade-offs.

## 5. Search quality
- Explain Precision@K, Recall@K, MRR, and relevance threshold calibration.
- Inspect the evaluation dataset and evaluation implementation.
- Identify weaknesses in the current evaluation methodology.

## 6. Advanced retrieval
- Explain the hybrid search implementation.
- Explain BM25 and Reciprocal Rank Fusion.
- Explain the reranking implementation and how its model works.
- Identify how each retrieval stage affects search quality.

## 7. Production engineering
- Explain persistence, indexing, metadata filtering, batching, caching, API lifecycle, error handling, and deployment.
- Identify potential performance bottlenecks and reliability risks.

## 8. Final report
For each topic, provide:
1. What it is.
2. Why it exists.
3. How it works internally.
4. Where it is implemented in my project.
5. An example from my project.
6. Potential weaknesses or limitations.

Separate verified implementation facts from recommendations.

Do not invent features that are not present in the source code.

Do not make changes until I review and approve the audit.