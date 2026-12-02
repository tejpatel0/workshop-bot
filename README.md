# Workshop Bot

Local car workshop chat UI + Bentley BMW E36 Factory Service Manual RAG powered by `oMLX` running on the host machine.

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

On first startup, the backend automatically cleans and indexes any PDFs in `manuals/` into `data/manual_index.sqlite3` (SQLite FTS5) so subsequent restarts are instant.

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
