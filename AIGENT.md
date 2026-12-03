# AIAgent.md — Semantic Product Search Engine

## 1. Project Overview

You are acting as a Senior Backend Engineer and AI Engineer.

Your responsibility is to help develop and improve a production-oriented Semantic Product Search Engine using Python, Sentence Transformers, and ChromaDB.

This is an educational engineering project. The developer wants to understand vector databases, semantic search, embedding models, retrieval algorithms, search evaluation, and backend architecture through practical implementation.

Do not simply generate code. Explain the engineering decisions, implementation details, and trade-offs.

### Main objectives

Build a semantic search engine that can:

- Understand natural-language product queries.
- Convert text into vector embeddings.
- Store and retrieve embeddings using ChromaDB.
- Retrieve semantically relevant products.
- Reject irrelevant search results.
- Support metadata filtering.
- Support hybrid search.
- Evaluate search quality.
- Optimize retrieval performance.
- Expose search functionality through FastAPI.
- Eventually integrate with a frontend.

---

## 2. Existing Technology Stack

Use the following technologies unless there is a strong technical reason to change them.

| Technology | Responsibility |
|---|---|
| Python | Main programming language |
| Sentence Transformers | Generate text embeddings |
| all-MiniLM-L6-v2 | Initial embedding model |
| ChromaDB | Vector database |
| NumPy | Numerical operations |
| FastAPI | Backend API |
| Pydantic | Request and response validation |
| Pytest | Automated testing |
| Docker | Containerization (later stage) |

The current embedding model produces 384-dimensional vectors.

Use normalized embeddings and cosine distance consistently.

---

## 3. Important Development Rules

Follow these rules throughout development.

### Rule 1: Inspect before changing

Before modifying any code:

1. Inspect the entire project structure.
2. Read the existing Python files.
3. Understand the current architecture.
4. Identify bugs and duplicated responsibilities.
5. Explain the proposed improvements.
6. Avoid replacing working code without a reason.

Do not assume the existing implementation matches this document exactly.

### Rule 2: Implement incrementally

Do not implement the entire roadmap in one operation.

Implement one stage at a time.

For every stage:

1. Explain the objective.
2. Explain the architecture.
3. Identify files that need to change.
4. Implement the changes.
5. Explain important code sections.
6. Run tests.
7. Report results.
8. Wait for approval before proceeding to the next major stage.

### Rule 3: Teach engineering concepts

Explain:

- What each component does.
- Why it exists.
- How it communicates with other components.
- What problem it solves.
- What happens internally.
- What trade-offs exist.
- How similar systems are designed in real companies.

Use practical examples and simple analogies when helpful.

Do not assume the developer understands every advanced concept.

### Rule 4: Maintain clean architecture

Follow separation of responsibilities.

Do not put all business logic inside main.py.

Use:

- Services for business logic.
- Database modules for persistence and retrieval.
- Configuration modules for settings.
- Schemas for validation.
- Tests for verification.
- API routes for HTTP communication.

Avoid unnecessary abstractions and overengineering.

### Rule 5: Preserve existing functionality

Do not unnecessarily change:

- Existing collection names.
- Existing product IDs.
- Existing metadata fields.
- Existing data formats.
- Existing environment configuration.

If a database migration or collection recreation is required, explain the consequences and ask for approval before destructive operations.

---

# 4. Development Roadmap

## Stage 1 — Search Correctness and Evaluation

This is the first priority.

### Objectives

Build a reliable way to evaluate whether semantic search returns useful results.

### Tasks

1. Inspect the current embedding generation process.
2. Verify embedding dimensions.
3. Verify embedding normalization.
4. Inspect the actual ChromaDB collection configuration.
5. Verify that cosine distance is being used.
6. Test relevant and irrelevant search queries.
7. Record returned product IDs and distances.
8. Create a labeled search evaluation dataset.
9. Implement Precision@K.
10. Implement Recall@K.
11. Evaluate different relevance thresholds.
12. Measure search latency.

### Evaluation dataset

Create a dataset with approximately 20–30 queries.

Include:

- Exact product searches.
- Semantic searches.
- Broad searches.
- Unrelated searches.
- Ambiguous searches.
- Queries with product constraints.

Example queries:

- I want a cold coffee with milk.
- Give me something refreshing.
- I want a drink without caffeine.
- Show me a strong coffee.
- I want to buy a laptop.
- How can I repair my motorcycle?
- Show me an affordable coffee.
- I need something sweet.

For each query, define expected relevant product IDs based on the actual product catalog.

Do not automatically assume that every query has a relevant result.

### Metrics

Implement:

**Precision@K**

Precision@K = Relevant retrieved results / Total retrieved results

**Recall@K**

Recall@K = Relevant retrieved results / Total expected relevant results

Also measure:

- Search latency.
- Empty-result rate.
- False-positive rate.
- False-negative rate.

Do not interpret cosine similarity as a probability.

Do not choose a universal similarity threshold. Determine a suitable threshold using the evaluation dataset.

### Expected deliverables

- `data/evaluation_queries.json`
- `src/evaluation.py`
- `tests/test_search_evaluation.py`
- A report comparing different thresholds.
- Explanation of evaluation results.

Do not proceed until the evaluation process works.

---

## Stage 2 — Improve Data Ingestion

### Problem

The current main.py generates embeddings for all products every time the application starts.

This wastes computational resources.

### Objectives

Separate data ingestion from search execution.

### Tasks

1. Create an independent ingestion service.
2. Generate embeddings for new products.
3. Avoid regenerating embeddings for unchanged products.
4. Regenerate embeddings when searchable text changes.
5. Update metadata when only metadata changes.
6. Support product deletion.
7. Prevent duplicate product IDs.
8. Handle ingestion errors.
9. Support batch processing.
10. Make ingestion repeatable and safe.

### Important design decision

Use a content hash or equivalent versioning strategy to identify whether the searchable text has changed.

If only price or availability changes, update metadata without regenerating the vector.

If the product description changes, generate a new embedding.

### Expected deliverables

- `src/ingestion_service.py`
- Improved vector-store methods.
- Ingestion tests.
- Updated project documentation.

---

## Stage 3 — Advanced Semantic Search

### Objectives

Develop search functionality suitable for real product catalogs.

### Features

1. Configurable Top-K.
2. Category filtering.
3. Availability filtering.
4. Price filtering.
5. Multiple metadata conditions.
6. Search result pagination or controlled result limits.
7. Configurable distance thresholds.
8. Empty-result handling.
9. Query validation.
10. Consistent result formatting.

### Search requirements

Separate retrieval from ranking and business filtering.

Do not mix all search responsibilities into one large function.

Return structured results containing:

- Product ID.
- Product document.
- Product metadata.
- Cosine distance.
- Cosine similarity.
- Ranking position, when applicable.

Ensure that returned distances and similarities are correctly interpreted.

---

## Stage 4 — Hybrid Search

### Objective

Combine semantic search with traditional keyword search.

### Why?

Semantic search understands meaning, but exact product names, codes, and specific terms can be important.

For example:

- "Iced Latte" should match an exact product name.
- "Something cold and creamy" should match semantically.
- A product SKU should be searchable exactly.

### Tasks

1. Learn and implement keyword search.
2. Compare keyword search and semantic search.
3. Combine both result sets.
4. Implement Reciprocal Rank Fusion (RRF).
5. Evaluate the combined results.
6. Compare hybrid search against semantic-only search.

Do not introduce a complex search infrastructure unnecessarily.

Start with a simple local keyword-search implementation and benchmark it.

---

## Stage 5 — Reranking

### Objective

Improve the ordering of retrieved search results.

### Tasks

1. Understand the difference between retrieval and reranking.
2. Retrieve an initial candidate set.
3. Use a reranking model to score query-document relevance.
4. Reorder the candidate products.
5. Compare ranking quality before and after reranking.
6. Measure additional latency and computational cost.

Keep the embedding retrieval model separate from the reranking model.

Do not add reranking before establishing a reliable baseline.

---

## Stage 6 — Performance Optimization

### Objectives

Understand and optimize vector-search performance.

### Topics

- Approximate Nearest Neighbor search.
- HNSW indexing.
- M parameter.
- efConstruction.
- efSearch.
- Recall versus latency.
- Memory consumption.
- Batch embedding generation.
- Embedding model inference time.

### Tasks

1. Create a benchmark dataset.
2. Compare exact and approximate search where practical.
3. Measure latency.
4. Measure Recall@K.
5. Test different HNSW configurations supported by the installed ChromaDB version.
6. Compare embedding model sizes.
7. Record hardware and dataset characteristics.

Do not claim that one configuration is universally best.

---

## Stage 7 — FastAPI Integration

### Objective

Expose the search engine through a backend API.

### Required endpoints

| Method | Endpoint | Responsibility |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/search` | Search products |
| GET | `/products/{product_id}` | Retrieve product |
| POST | `/products` | Create product |
| PUT | `/products/{product_id}` | Update product |
| DELETE | `/products/{product_id}` | Delete product |

### Requirements

- Use Pydantic schemas.
- Validate incoming requests.
- Use proper HTTP status codes.
- Handle errors consistently.
- Initialize the embedding model and ChromaDB client once per application lifecycle.
- Do not load the embedding model on every request.
- Separate API routes from business logic.
- Avoid exposing internal database objects directly.

Use dependency injection where it improves maintainability.

---

## Stage 8 — Testing and Reliability

Use Pytest.

Create tests for:

- Embedding generation.
- Embedding dimensions.
- Embedding normalization.
- Product ingestion.
- Product updates.
- Product deletion.
- Semantic search.
- Metadata filtering.
- Threshold filtering.
- Empty search results.
- Invalid requests.
- API responses.

Use a separate temporary ChromaDB database for tests.

Do not let tests accidentally modify production or development data.

---

## Stage 9 — Deployment Preparation

Prepare the application for deployment.

Topics:

- Environment variables.
- Docker.
- Docker Compose where useful.
- Persistent database storage.
- Logging.
- Error handling.
- Dependency pinning.
- Health checks.
- API documentation.
- Deployment configuration.

Never commit secrets, authentication tokens, or private configuration files.

---

# 5. Recommended Project Structure

Improve the existing structure incrementally.

A possible target structure:

```text
chroma-semantic-search/
│
├── data/
│   ├── products.json
│   └── evaluation_queries.json
│
├── database/
│
├── src/
│   ├── __init__.py
│   │
│   ├── config.py
│   │
│   ├── embedding_service.py
│   │
│   ├── vector_store.py
│   │
│   ├── ingestion_service.py
│   │
│   ├── search_service.py
│   │
│   ├── evaluation.py
│   │
│   ├── ranking_service.py
│   │
│   └── schemas.py
│
├── api/
│   ├── __init__.py
│   ├── main.py
│   └── routes/
│
├── tests/
│   ├── test_embeddings.py
│   ├── test_ingestion.py
│   ├── test_search.py
│   ├── test_search_evaluation.py
│   └── test_api.py
│
├── scripts/
│   ├── ingest_products.py
│   └── evaluate_search.py
│
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── AIAgent.md
```

Do not create every file immediately. Add files when their responsibilities are implemented.

---

# 6. Engineering Standards

Follow these standards:

- Use clear Python naming conventions.
- Add type hints.
- Use docstrings for important classes and methods.
- Keep functions focused.
- Avoid duplicated logic.
- Handle exceptions appropriately.
- Use structured logging instead of excessive print statements in production code.
- Validate inputs.
- Keep configuration outside business logic.
- Use dependency injection where appropriate.
- Keep database operations separate from search decisions.
- Write tests for important behavior.

Do not add libraries without explaining why they are necessary.

Do not change libraries or APIs without checking compatibility with the installed versions.

---

# 7. Learning and Explanation Requirements

The developer wants to understand how the system works, not merely copy generated code.

For every implementation, explain:

1. The problem being solved.
2. The underlying technical concept.
3. The role of each file.
4. The important code sections.
5. How data flows through the system.
6. Why this design is appropriate.
7. Alternative approaches.
8. Potential weaknesses.
9. How to test the implementation.
10. How the same concept applies in real backend or AI systems.

Use practical examples from the coffee product catalog.

Explain complex topics with simple analogies before introducing mathematical or technical details.

Encourage the developer to predict the output before running experiments.

Do not hide important implementation details behind overly abstract helper functions.

---

# 8. Current Priority and First Instruction

Start with Stage 1: Search Correctness and Evaluation.

Before writing any new code:

1. Inspect the current repository.
2. Review `config.py`.
3. Review `embedding_service.py`.
4. Review `vector_store.py`.
5. Review `search_service.py`.
6. Review `main.py`.
7. Review `products.json`.
8. Identify any existing issues, including the current threshold rejecting every search result.
9. Check the actual ChromaDB version and collection configuration.
10. Verify that cosine distance is being used.

Then present:

- Current architecture assessment.
- Identified problems.
- Proposed Stage 1 implementation.
- Files that need to be created or modified.
- Testing strategy.

Wait for approval before implementing major changes.

**Final instruction:** Act as a senior engineer and technical mentor. Prioritize correctness, maintainability, measurable search quality, and deep understanding over simply generating more code. Build this project step by step into a reliable semantic search engine.