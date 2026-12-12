# Prior Art: Local LLM Workshop Chatbot (`oMLX` + `Gemma 4 12B`)

This directory preserves the original LLM-backed chatbot implementation before `workshop-bot` was refactored into a lightweight, zero-LLM manual search and reference app (to eliminate the ~8–14 GB RAM footprint of running `Gemma 4 12B` locally).

## What Was In This Version
- **Backend (`backend/`):** FastAPI proxy to `oMLX` (`127.0.0.1:8000` / `host.docker.internal:8000`) with SSE streaming (`POST /api/chat`), `GET /api/models`, SQLite FTS5 + `FastEmbed` hybrid RAG, PDF page rendering, and Shop Notes.
- **Frontend (`frontend/`):** React streaming chat UI with model selector, system prompt presets, `Manual RAG` toggle, clickable citations, `Spec Search`, and `Shop Notes`.
- **Docker (`Dockerfile`, `docker-compose.yml`):** Containerized build expecting `OMLX_BASE_URL` and `OMLX_API_KEY` in `.env`.

## Reviving It Later
Copy these files back or run directly from this folder (pointing `MANUALS_DIR` and `MANUAL_DB_PATH` at the repo's `manuals/` and `data/` folders) with `oMLX` running on port `8000`.
