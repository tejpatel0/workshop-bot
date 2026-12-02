# Workshop Bot

Local car workshop chat UI + BMW E36 Bentley Factory Service Manual RAG powered by `oMLX` running locally on your Mac.

## Architecture Overview

Everything stays 100% local on your machine. The web app, PDF parser, and hybrid search engine run inside a reproducible Docker container (`workshop-bot`), while `oMLX` runs directly on your Mac host to use Apple Silicon's Metal GPU.

```mermaid
flowchart LR
    User["Browser UI (React + Vite) at 127.0.0.1:8001"] -->|"/api/chat, /api/manual/*, /api/notes"| API["Docker Container: workshop-bot (FastAPI + Uvicorn)"]

    subgraph Container["Docker Container (Python 3.11)"]
        API --> RAG["Hybrid RAG Engine (rag.py + RRF)"]
        API --> PDF["PDF Page Renderer (PyMuPDF)"]
        RAG --> FTS["SQLite FTS5 Keyword Search"]
        RAG --> VEC["FastEmbed Vectors (bge-small-en-v1.5 on CPU)"]
    end

    subgraph Volumes["Local Host Folders (Bind Mounts)"]
        Manuals["./manuals (Bentley E36 PDF, read-only)"]
        Data["./data (manual_index.sqlite3, fastembed_cache, workshop_notes.md)"]
    end

    PDF -.->|"reads pages"| Manuals
    FTS -.->|"reads index"| Data
    VEC -.->|"reads embeddings + model cache"| Data
    API -.->|"reads/writes Shop Notes"| Data

    API -->|"http://host.docker.internal:8000 (Bearer Key)"| OMLX["Host Mac: oMLX Server (Port 8000)"]
    OMLX -->|"Metal GPU"| Model["Gemma 4 12B (gemma-4-12B-it-oQ4e-mtp)"]
```

## How a Question Flows Through the System

```mermaid
sequenceDiagram
    participant Browser as React UI
    participant API as FastAPI Backend
    participant Search as Hybrid Search (FTS5 + FastEmbed)
    participant OMLX as oMLX (Gemma 4 12B)

    Browser->>API: POST /api/chat ("bell housing bolt torque?")
    API->>Search: Query SQLite FTS5 + bge-small-en-v1.5 embeddings
    Search-->>API: Merge via RRF -> Top 4 chunks (e.g. Bentley 230-7, PDF p.227)
    API->>API: Combine System Prompt + Shop Notes + Manual Excerpts
    API-->>Browser: SSE event with clickable citation badges
    API->>OMLX: POST /v1/chat/completions (stream=true)
    OMLX-->>API: Streamed tokens from local Metal GPU
    API-->>Browser: Forward streamed markdown response
    Browser->>API: GET /api/manual/page/227 (on citation click)
    API-->>Browser: 2x PNG render of original Bentley page
```

## Tech Stack (What Each Piece Does)

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Frontend** | React + Vite | Chat interface, **Spec Search** drawer, **Shop Notes** editor, and PDF page modal |
| **Backend** | Python + FastAPI + Uvicorn | Serves the built UI, keeps `.env` API keys server-side, runs RAG, and proxies `oMLX` |
| **PDF Processing** | PyMuPDF (`fitz`) | Extracts & cleans Bentley text (collapses dot leaders, fixes OCR units) and renders pages as PNGs |
| **Keyword Search** | SQLite FTS5 | Sub-10ms exact lookups for engine codes, fault codes, and torque specs |
| **Semantic Search** | FastEmbed (`BAAI/bge-small-en-v1.5`) | CPU-only embeddings merged with FTS5 via Reciprocal Rank Fusion (RRF) for terminology mismatches |
| **Local LLM** | `oMLX` + `Gemma 4 12B` | Runs inference locally on Apple Silicon GPU with zero outbound internet traffic |
| **Packaging** | Docker + Docker Compose | Reproducible multi-stage build binding `./manuals`, `./data`, and `host.docker.internal:8000` |

## Prerequisites

- `oMLX` running on the host at port `8000` (configured in `.env`)
- Docker Desktop / Docker Compose (recommended) **or** Python 3.9+ & Node.js

## Quick Start (Docker — Recommended)

1. Configure your `.env` (set `OMLX_API_KEY` if your `oMLX` server requires auth):
   ```bash
   cp .env.example .env
   ```
2. Put your manual PDF(s) in `manuals/` (gitignored):
   ```bash
   mkdir -p manuals
   cp ~/Downloads/Bentley_BMW_3-Series_Service_Manual_\(e36\).pdf manuals/
   ```
3. Build and start the container:
   ```bash
   docker-compose up -d --build
   ```
4. Open `http://127.0.0.1:8001` in your browser.

On first startup, the backend automatically cleans, embeds, and indexes any PDFs in `manuals/` into `data/manual_index.sqlite3` so subsequent restarts are instant. Persistent **Shop Notes** are saved in `data/workshop_notes.md`.

## Local Development (Without Docker)

```bash
# Backend + unit tests
cd backend
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest -v
.venv/bin/uvicorn app:app --reload --port 8001

# Frontend dev server (in another terminal)
cd frontend
npm install
npm run dev
```
