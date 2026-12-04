# ChromaDB Semantic Search Engine

A Python-based semantic search application built with **ChromaDB** and **Sentence Transformers**. This project demonstrates how vector databases store embeddings, perform similarity searches, and retrieve relevant information using natural-language queries.

The goal is to understand and implement vector database technology through a practical project while learning how real-world AI search systems are designed.

## 1. Project Overview

Traditional search systems often rely on exact keyword matching. However, users do not always search using the exact words stored in a database.

Semantic search solves this problem by understanding the meaning of text through vector embeddings.

This project uses ChromaDB to store product embeddings and retrieve semantically similar products based on natural-language queries.

### Example

**User query:**

```text
I want a cold coffee with milk.
```

**Expected search result:**

- Iced Latte
- Cold Brew
- Other semantically relevant products

The system can also apply metadata filters such as product category, price, and availability.

## 2. Project Objectives

- Understand how vector databases work in practical applications.
- Generate text embeddings using Sentence Transformers.
- Store and manage embeddings using ChromaDB.
- Implement semantic search using cosine distance.
- Understand HNSW approximate nearest-neighbor indexing.
- Implement metadata filtering.
- Perform CRUD operations on vector records.
- Understand how to organize a maintainable Python application.
- Prepare the foundation for building RAG applications.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| ChromaDB | Vector database and similarity search |
| Sentence Transformers | Generate text embeddings |
| all-MiniLM-L6-v2 | Pretrained embedding model |
| NumPy | Numerical operations |
| JSON | Product dataset storage |
| VS Code | Development environment |
| Git & GitHub | Version control |

## 4. System Architecture

```text
                 USER
                   |
                   v
          Natural Language Query
                   |
                   v
          +--------------------+
          |   SearchService    |
          | Search & Filtering|
          +--------------------+
                   |
                   v
          +--------------------+
          | EmbeddingService   |
          | SentenceTransformers|
          +--------------------+
                   |
                   v
          Query Embedding
                   |
                   v
          +--------------------+
          |     VectorStore    |
          |     ChromaDB       |
          +--------------------+
                   |
                   v
          Vector Similarity Search
                   |
                   v
          Metadata Filtering
                   |
                   v
          Relevant Search Results
```

### Data Ingestion Workflow

```text
products.json
     |
     v
Load Product Data
     |
     v
Prepare Product Text
     |
     v
Sentence Transformer
     |
     v
Generate Embeddings
     |
     v
ChromaDB Collection
     |
     v
Store IDs + Vectors + Metadata
```

### Search Workflow

```text
User Search Query
       |
       v
Generate Query Embedding
       |
       v
ChromaDB Query
       |
       v
HNSW Similarity Search
       |
       v
Metadata Filtering
       |
       v
Return Top-K Results
```

## 5. Project Structure

```text
chroma-semantic-search/
│
├── api/
│   ├── __init__.py
│   ├── dependencies.py
│   ├── main.py
│   └── routes/
│       ├── __init__.py
│       ├── health.py
│       ├── products.py
│       └── search.py
│
├── data/
│   ├── products.json
│   └── evaluation_queries.json
│
├── database/
│   └── ChromaDB persistent storage
│
├── scripts/
│   ├── backup_database.py
│   ├── benchmark_hybrid.py
│   ├── benchmark_performance.py
│   ├── benchmark_reranking.py
│   ├── benchmark_scale_and_reliability.py
│   ├── evaluate_search.py
│   ├── ingest_products.py
│   └── run_experiments.py
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── embedding_service.py
│   ├── evaluation.py
│   ├── ingestion_service.py
│   ├── keyword_search.py
│   ├── logging_config.py
│   ├── performance_benchmark.py
│   ├── ranking_service.py
│   ├── retrieval_pipeline.py
│   ├── schemas.py
│   ├── search_service.py
│   └── vector_store.py
│
├── tests/
│   ├── test_api.py
│   ├── test_api_routes.py
│   ├── test_embeddings.py
│   ├── test_hybrid_search.py
│   ├── test_ingestion.py
│   ├── test_multi_tenant.py
│   ├── test_performance_benchmark.py
│   ├── test_reranking.py
│   ├── test_retrieval_pipeline.py
│   ├── test_search.py
│   └── test_search_evaluation.py
│
├── .env.example
├── .dockerignore
├── Dockerfile
├── docker-compose.yml
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

### File Responsibilities

| File | Responsibility |
|---|---|
| `config.py` | Application configuration |
| `embedding_service.py` | Generate text embeddings |
| `vector_store.py` | Manage ChromaDB operations |
| `search_service.py` | Semantic search and metadata filtering |
| `main.py` | Application entry point |
| `products.json` | Sample product dataset |

## 6. Installation and Setup

### Prerequisites

- Python 3.10 or later
- Visual Studio Code
- Git
- Internet connection for downloading the embedding model

### Step 1: Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/chroma-semantic-search.git

cd chroma-semantic-search
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the application

```bash
python main.py
```

The application will load the embedding model, initialize ChromaDB, insert product records, and perform a semantic search.

## 7. How the System Works

### 7.1 Text Embeddings

The project uses:

`sentence-transformers/all-MiniLM-L6-v2`

This pretrained model converts text into 384-dimensional vectors.

Example:

```text
Input:
"Espresso mixed with steamed milk"

Output:
[0.21, -0.15, 0.82, ...]
```

The embedding represents learned semantic features of the text.

### 7.2 Vector Storage

ChromaDB stores three important components:

| Component | Description |
|---|---|
| ID | Unique product identifier |
| Embedding | Numerical representation of product text |
| Metadata | Product name, price, category, availability |

### 7.3 Similarity Search

The project configures ChromaDB to use cosine distance.

Cosine similarity:

\[
\operatorname{CosineSimilarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Cosine distance:

\[
\operatorname{CosineDistance}(A,B)=
1-\operatorname{CosineSimilarity}(A,B)
\]

A smaller cosine distance indicates more similar vectors.

### 7.4 HNSW Indexing

ChromaDB uses HNSW (Hierarchical Navigable Small World) for approximate nearest-neighbor search.

HNSW organizes vectors into a graph to find likely nearest neighbors without exhaustively comparing every stored vector.

Important parameters include:

- `max_neighbors`: Graph connectivity.
- `ef_construction`: Search exploration during index construction.
- `ef_search`: Search exploration during retrieval.

These parameters influence index construction cost, memory usage, search latency, and retrieval recall.

### 7.5 Metadata Filtering

The application supports structured filters:

- Product category
- Product availability
- Maximum price

Example:

```python
where = {
    "$and": [
        {"available": True},
        {"price": {"$lte": 4.00}}
    ]
}
```

This combines semantic retrieval with exact structured conditions.

## 8. Main Features

- [x] Persistent ChromaDB storage
- [x] Text embedding generation
- [x] Semantic product search
- [x] Cosine-distance retrieval
- [x] HNSW index configuration
- [x] Metadata filtering
- [x] Product insertion and upsert
- [x] Product retrieval by ID
- [x] Product deletion
- [x] Modular Python architecture
- [x] FastAPI backend integration (`/health`, `/search`, `/products`, `/products/ingest`)
- [x] Search evaluation and benchmarking (`Precision@K`, `Recall@K`, `MRR`, `NDCG@K`, `Hit Rate@K`)
- [x] Hybrid search (BM25 + RRF & weighted score fusion) and cross-encoder reranking
- [x] Multi-tenant collection isolation and LRU query embedding cache
- [x] Docker & Docker Compose deployment with persistent storage and backup script
- [ ] RAG implementation
- [ ] Frontend integration

### Quick Commands

```powershell
# Incremental ingestion
python scripts/ingest_products.py

# Search evaluation & experiments
python scripts/evaluate_search.py
python scripts/run_experiments.py

# Run FastAPI server locally
uvicorn api.main:app --reload

# Run tests
python -m pytest -v

# Run with Docker Compose
docker compose up --build
```

## 9. Future Improvements

### Backend Integration

Connect ChromaDB with FastAPI to expose search functionality through REST APIs.

Potential endpoints:

```text
POST   /products
GET    /products/{id}
GET    /search
PUT    /products/{id}
DELETE /products/{id}
```

### Search Optimization

- Compare exact search with approximate search.
- Benchmark latency and Recall@K.
- Tune HNSW parameters.
- Explore hybrid search using BM25 and vector retrieval.
- Implement reranking.

### RAG Integration

Extend the system into a Retrieval-Augmented Generation application.

```text
User Question
      |
      v
Embedding Model
      |
      v
ChromaDB Retrieval
      |
      v
Relevant Documents
      |
      v
Large Language Model
      |
      v
Generated Answer
```

## 10. Learning Outcomes

Through this project, the main learning objectives are:

1. Understand the architecture of vector databases.
2. Understand how embedding models represent text numerically.
3. Understand semantic similarity and cosine distance.
4. Learn how HNSW supports approximate nearest-neighbor search.
5. Implement vector database CRUD operations.
6. Combine semantic retrieval with metadata filtering.
7. Design modular Python services.
8. Prepare for backend development and RAG architecture.

## 11. References and Documentation

- [ChromaDB Official Documentation](https://docs.trychroma.com/)
- [ChromaDB GitHub Repository](https://github.com/chroma-core/chroma)
- [Sentence Transformers Documentation](https://sbert.net/)
- [FAISS GitHub Repository](https://github.com/facebookresearch/faiss)
- [Hugging Face](https://huggingface.co/)

## 12. License

This project is intended for educational and learning purposes.

If this project incorporates code or other materials from third-party repositories, retain their original copyright notices and comply with their respective licenses.

The license for this project's original contributions should be specified separately when published.

---

**Built with Python, ChromaDB, and Sentence Transformers.**

Learning how modern AI applications retrieve information through vector search.