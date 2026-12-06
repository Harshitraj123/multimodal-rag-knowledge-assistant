<div align="center">

# Multimodal RAG Knowledge Assistant

**Document intelligence with hybrid retrieval, visual evidence and grounded citations**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Interface-FF4B4B?logo=streamlit&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-7547C8)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-222222)
![License](https://img.shields.io/badge/License-MIT-green)

[Architecture](#architecture) · [Quick start](#quick-start) · [API](#api-reference) · [Evaluation](#evaluation) · [Documentation](#documentation)

</div>

---

## Overview

A retrieval-augmented generation system designed to answer questions over document collections containing text, tables and visual content. It separates ingestion, indexing, query processing, retrieval and generation so that retrieval strategies can be evaluated independently of the language model.

The goal is not merely to chat with PDFs, but to retrieve relevant evidence, expose citations and make retrieval behavior inspectable.

## Core capabilities

| Capability | Approach |
| --- | --- |
| Document ingestion | PDF, DOCX, TXT, Markdown, CSV, PPTX and PNG/JPEG loaders |
| Text and visual evidence | Text chunks, extracted tables, PDF page renders and image-oriented retrieval |
| Dense retrieval | Sentence Transformers embeddings with ChromaDB |
| Sparse retrieval | BM25 keyword matching |
| Hybrid retrieval | Reciprocal Rank Fusion (RRF) of semantic and lexical rankings |
| Retrieval refinement | Optional cross-encoder reranking and Maximal Marginal Relevance (MMR) |
| Query processing | Rewrite, expansion, decomposition, multi-query and HyDE strategies |
| Answer generation | Configurable text provider, vision provider and citation handling |
| Interfaces | FastAPI endpoints, Streamlit UI and CLI scripts |
| Evaluation | Synthetic corpus, ranking metrics and unit tests |

## Architecture

```mermaid
flowchart TD
    A[Documents] --> B[Load and extract]
    B --> C[Chunk text and prepare metadata]
    B --> V[Tables and visual evidence]
    C --> D[(ChromaDB)]
    C --> E[BM25 index]
    V --> F[Visual retrieval]
    Q[User question] --> P[Optional query enhancement]
    P --> D
    P --> E
    P --> F
    D --> R[Hybrid rank fusion]
    E --> R
    R --> S[Optional reranking and MMR]
    S --> G[Evidence assembly]
    F --> G
    G --> L[LLM and vision generation]
    L --> O[Answer with source references]
    O --> U[Streamlit or API client]
```

This diagram summarizes the available modules and optional retrieval paths, not a guarantee that every strategy is active by default. The UI and API have their own component entry points.

## Repository structure

```text
.
├── app/
│   ├── api/                 # FastAPI application and routes
│   ├── config/              # Environment settings and logging
│   ├── ingestion/           # Document loaders and extraction
│   ├── chunking/            # Chunking and metadata
│   ├── embeddings/          # Sentence Transformers
│   ├── storage/             # Vector storage and manifests
│   ├── retrieval/           # Dense, sparse, fusion, MMR and reranking
│   ├── query_processing/    # Query enhancement strategies
│   ├── generation/          # LLM, vision and citations
│   ├── pipeline/            # Ingestion and RAG orchestration
│   ├── services/            # Document management
│   └── evaluation/          # Retrieval and answer metrics
├── frontend/streamlit_app.py
├── scripts/                 # Demo, ingestion and benchmarks
├── data/demo_corpus/
├── data/evaluation/
├── tests/
├── docs/
├── .env.example
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Quick start

**Prerequisites:** Python 3.11 or compatible later version, Git, and Ollama for the default local text/vision providers. Model downloads require sufficient disk space and memory.

```bash
git clone https://github.com/Harshitraj123/multimodal-rag-knowledge-assistant.git
cd multimodal-rag-knowledge-assistant
python -m venv .venv
```

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Configure local inference

Create a private `.env` with these settings (or copy the values from [.env.example](.env.example)):

```dotenv
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_MODEL=llama3.2
VISION_PROVIDER=ollama
VISION_MODEL=llava
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
TOP_K=5
CANDIDATE_K=20
RERANKER_ENABLED=false
MMR_ENABLED=false
```

Start Ollama and download the configured models:

```bash
ollama pull llama3.2
ollama pull llava
```

For Groq text generation, use the supported provider settings and supply your own private API key. Check the current settings before enabling optional retrieval features.

### Run the application

In separate terminals, from the repository root:

```bash
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

```bash
streamlit run frontend/streamlit_app.py
```

- Streamlit: http://localhost:8501
- Swagger UI: http://localhost:8000/docs

Upload and ingest documents, then ask a question. Inspect the retrieved sources and citation warnings rather than accepting the answer uncritically.

### Run a reproducible CLI demo

```bash
python scripts/create_demo_corpus.py
python scripts/ingest.py --dir data/demo_corpus
python scripts/query_demo.py "What embedding model is used and what is its dimension?"
```

## API reference

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Health status |
| POST | `/upload` | Upload a document |
| POST | `/ingest` | Index a document using its server-side file path |
| GET | `/documents` | List indexed documents |
| DELETE | `/documents/{doc_id}` | Request document removal |
| POST | `/search` | Retrieve evidence without answer generation |
| POST | `/query` | Generate an answer with sources and retrieval metadata |

Example query after ingestion:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What does the technical report describe?","retrieval_method":"hybrid","top_k":5}'
```

## Evaluation

The benchmark compares dense, sparse BM25 and hybrid RRF retrieval at k=5 against the included evaluation dataset.

```bash
python -m pytest tests/unit
python scripts/evaluate_retrieval.py
```

Index the demo corpus before benchmarking. Results are written to `data/evaluation/benchmark_results.json`.

| Metric | What it measures |
| --- | --- |
| Hit@k | Whether at least one relevant item is retrieved |
| Recall@k | Proportion of relevant evidence retrieved |
| MRR | Rank of the first relevant result |
| nDCG@k | Quality of ranked retrieval with relevance weighting |

Report actual results alongside corpus version, model choices and retrieval configuration. No unmeasured benchmark scores are claimed.

## Docker

```bash
docker compose up --build
```

Review [docker-compose.yml](docker-compose.yml) before starting. The default setup expects an accessible Ollama service on the host; ensure the container base URL is appropriate for your operating system. Validate API/UI indexing consistency before using both processes concurrently.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Design decisions](docs/DESIGN_DECISIONS.md)
- [Limitations](docs/LIMITATIONS.md)
- [Learning guide](docs/LEARNING_GUIDE.md)
- [Interview preparation](docs/INTERVIEW_PREPARATION.md)

## Security and current limitations

This is a local development and portfolio project, not a hardened multi-tenant service. Add authentication, restrict ingestion to authorized upload paths, enforce upload limits and review document deletion across every index before public deployment. Keep private files, embeddings and API keys out of Git. Citations improve traceability but do not guarantee factual correctness. Validate provider connectivity, visual retrieval and cross-process storage behavior locally.

## Author

**Harshit Raj** — AI Engineering · Generative AI · Information Retrieval

[GitHub](https://github.com/Harshitraj123) · [LinkedIn](https://www.linkedin.com/in/harshitraj010204)

## License and acknowledgment

Distributed under the [MIT License](LICENSE). Architecture concepts were informed in part by [techwithprateek/agenticai-projects](https://github.com/techwithprateek/agenticai-projects).
