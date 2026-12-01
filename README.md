# Workshop Chat

Local chat interface powered by `oMLX` (`127.0.0.1:8000`), built with a Python FastAPI backend and a React (Vite) frontend. Designed as a clean starting point for a local car workshop assistant.

## Prerequisites

- `oMLX` running locally on port `8000` (or set `OMLX_BASE_URL` in `.env`)
- Python 3.9+
- Node.js + npm

## Setup

### 1. Environment

```bash
cp .env.example .env
# If your oMLX server uses an API key, set OMLX_API_KEY in .env
```

### 2. Backend (port 8001)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload --port 8001
```

### 3. Frontend (dev server on port 5173)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. Vite proxies `/api/*` requests to the FastAPI backend on port `8001`.

### Production / Single-Server Mode

Build the frontend and serve it directly from FastAPI on `http://127.0.0.1:8001`:

```bash
cd frontend && npm run build
cd ../backend && source .venv/bin/activate && uvicorn app:app --port 8001
```
