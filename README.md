# Workshop Reference (BMW E36 Manual & Spec Finder)

Lightweight, 100% offline BMW E36 Bentley Factory Service Manual search tool, chapter browser, torque spec extractor, and shop playbook — **with zero LLM RAM overhead** (~150 MB total RAM).

> Looking for the earlier `oMLX` + `Gemma 4 12B` local chatbot? It is preserved as prior art in [`archive/local-llm-chatbot/`](./archive/local-llm-chatbot/).

## Architecture Overview

```mermaid
flowchart LR
    User["Browser UI (React + Vite) at 127.0.0.1:8001"] -->|"/api/manual/*, /api/notes"| API["FastAPI + Uvicorn (Port 8001)"]

    subgraph Backend["Python Backend (~150 MB RAM, CPU-only)"]
        API --> RAG["Hybrid Search + Torque Extractor (rag.py + RRF)"]
        API --> PDF["PDF Page Renderer (PyMuPDF)"]
        RAG --> FTS["SQLite FTS5 Keyword Search"]
        RAG --> VEC["FastEmbed Vectors (bge-small-en-v1.5 on CPU)"]
    end

    subgraph Volumes["Local Data Folders"]
        Manuals["./manuals (Bentley E36 PDF)"]
        Data["./data (manual_index.sqlite3, fastembed_cache, workshop_notes.md)"]
    end

    PDF -.->|"renders 2x PNG pages"| Manuals
    FTS -.->|"reads index"| Data
    VEC -.->|"reads embeddings + model cache"| Data
    API -.->|"reads/writes Shop Notes"| Data
```

## How Lookups Work

```mermaid
sequenceDiagram
    participant Browser as React UI
    participant API as FastAPI Backend
    participant Search as Hybrid Search (FTS5 + FastEmbed)
    participant PDF as PyMuPDF

    Browser->>API: GET /api/manual/search?q="bell housing bolts"
    API->>Search: Query SQLite FTS5 + bge-small-en-v1.5 embeddings
    Search-->>API: Merge via RRF + extract torque lines (e.g. Bentley 230-7, PDF p.227)
    API-->>Browser: Instant JSON results with highlighted Nm / ft-lb specs
    Browser->>API: GET /api/manual/page/227 (on View Page click)
    API->>PDF: Render PDF page 227 at 2x resolution
    PDF-->>Browser: PNG image for visual verification
```

## Tech Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Frontend** | React + Vite | Spec Search, 50-chapter Bentley TOC browser, Shop Notes editor, PDF page modal |
| **Backend** | Python + FastAPI + Uvicorn | Serves the built UI, runs hybrid search, renders PDF pages, saves notes |
| **PDF Processing** | PyMuPDF (`fitz`) | Extracts & cleans Bentley text (collapses dot leaders, fixes OCR units) + renders PNGs |
| **Keyword Search** | SQLite FTS5 | Sub-10ms exact lookups for engine codes, bolt sizes, and torque specs |
| **Semantic Search** | FastEmbed (`BAAI/bge-small-en-v1.5`) | CPU-only embeddings merged with FTS5 via Reciprocal Rank Fusion (RRF) |
| **Packaging** | Native (`./run.sh`) or Docker | Run directly in ~150 MB RAM or reproducibly via `docker-compose` |

## Quick Start

### Option 1: Native Mac (Lowest RAM — No Docker VM)

```bash
# One-time setup (if not already installed)
cd backend && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && cd ..
cd frontend && npm install && npm run build && cd ..

# Start on http://127.0.0.1:8001
./run.sh
```

### Option 2: Docker Compose

```bash
docker-compose up -d --build
```

Then open `http://127.0.0.1:8001` in your browser. Place any manual PDF(s) in `manuals/` (gitignored); they are automatically indexed into `data/manual_index.sqlite3` on startup.

## Running Tests

```bash
cd backend && .venv/bin/pytest -v
```
