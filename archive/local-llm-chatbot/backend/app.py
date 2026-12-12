from __future__ import annotations

import json
import os
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

import fitz
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ingest import DEFAULT_DB_PATH, DEFAULT_MANUALS_DIR, ensure_manuals_indexed
from rag import (
    DEFAULT_NOTES_PATH,
    build_rag_system_prompt,
    get_manual_status,
    load_shop_notes,
    save_shop_notes,
    search_manual,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

OMLX_BASE_URL = os.getenv("OMLX_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
OMLX_API_KEY = os.getenv("OMLX_API_KEY", "").strip()
OMLX_DEFAULT_MODEL = os.getenv("OMLX_DEFAULT_MODEL", "gemma-4-12B-it-oQ4e-mtp")
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"


class ChatMessage(BaseModel):
    """Single chat turn sent by the frontend."""

    role: str
    content: str


class ChatRequest(BaseModel):
    """Payload accepted by POST /api/chat."""

    model: Optional[str] = None
    messages: List[ChatMessage]
    system_prompt: Optional[str] = None
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=2048, ge=1, le=32768)
    stream: bool = True
    use_manual: bool = True
    vehicle_filter: Optional[str] = None


class ShopNotesPayload(BaseModel):
    """Editable persistent shop notes / BMW playbook."""

    content: str


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Ensure any PDFs in manuals/ are indexed on startup."""
    ensure_manuals_indexed(manuals_dir=DEFAULT_MANUALS_DIR, db_path=DEFAULT_DB_PATH)
    yield


app = FastAPI(title="Workshop Chat API", version="0.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _omlx_headers() -> Dict[str, str]:
    """Build headers for upstream oMLX requests."""
    headers = {"Content-Type": "application/json"}
    if OMLX_API_KEY:
        headers["Authorization"] = f"Bearer {OMLX_API_KEY}"
    return headers


def _build_upstream_messages(
    messages: List[ChatMessage], system_prompt: Optional[str]
) -> List[Dict[str, str]]:
    """Prepend an optional system prompt to the conversation history."""
    payload: List[Dict[str, str]] = []
    if system_prompt and system_prompt.strip():
        payload.append({"role": "system", "content": system_prompt.strip()})
    for msg in messages:
        payload.append({"role": msg.role, "content": msg.content})
    return payload


def _create_http_client(timeout: Optional[float] = 10.0) -> httpx.AsyncClient:
    """Create an async HTTP client configured for oMLX."""
    return httpx.AsyncClient(base_url=OMLX_BASE_URL, timeout=timeout)


def _format_sources(hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert retrieved RAG chunks into compact UI citation metadata."""
    return [
        {
            "pdf_page": h["pdf_page"],
            "bentley_page": h["bentley_page"],
            "chapter": h["chapter"],
            "has_torque": h["has_torque"],
            "snippet": h["content"][:320],
        }
        for h in hits
    ]


def _resolve_manual_pdf_path(manual_id: Optional[int] = None) -> Optional[Path]:
    """Look up the PDF path from the SQLite index or fallback to manuals/."""
    if DEFAULT_DB_PATH.is_file():
        conn = sqlite3.connect(str(DEFAULT_DB_PATH))
        try:
            if manual_id is not None:
                row = conn.execute(
                    "SELECT filename, path FROM manuals WHERE id = ?", (manual_id,)
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT filename, path FROM manuals ORDER BY id LIMIT 1"
                ).fetchone()
            if row:
                in_manuals = DEFAULT_MANUALS_DIR / row[0]
                if in_manuals.is_file():
                    return in_manuals
                if Path(row[1]).is_file():
                    return Path(row[1])
        finally:
            conn.close()

    if DEFAULT_MANUALS_DIR.exists():
        pdfs = sorted(DEFAULT_MANUALS_DIR.glob("*.pdf"))
        if pdfs:
            return pdfs[0]
    return None


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    """Report backend readiness and whether the upstream oMLX server responds."""
    try:
        async with _create_http_client(timeout=3.0) as client:
            resp = await client.get("/v1/models", headers=_omlx_headers())
        return {
            "status": "ok",
            "omlx_reachable": resp.status_code == 200,
            "omlx_auth_required": resp.status_code == 401,
            "omlx_status_code": resp.status_code,
            "omlx_base_url": OMLX_BASE_URL,
        }
    except httpx.HTTPError as exc:
        return {
            "status": "ok",
            "omlx_reachable": False,
            "omlx_error": str(exc),
            "omlx_base_url": OMLX_BASE_URL,
        }


@app.get("/api/models")
async def list_models() -> Dict[str, Any]:
    """Fetch available models from the local oMLX server."""
    try:
        async with _create_http_client(timeout=5.0) as client:
            resp = await client.get("/v1/models", headers=_omlx_headers())
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503, detail=f"Cannot reach oMLX at {OMLX_BASE_URL}: {exc}"
        ) from exc

    if resp.status_code != 200:
        raise HTTPException(
            status_code=resp.status_code,
            detail=f"oMLX returned {resp.status_code}: {resp.text}",
        )

    data = resp.json()
    models = [item.get("id") for item in data.get("data", []) if item.get("id")]
    return {
        "models": models,
        "default_model": OMLX_DEFAULT_MODEL,
    }


@app.get("/api/manual/status")
async def manual_status() -> Dict[str, Any]:
    """Return indexing status and metadata for loaded service manuals."""
    return get_manual_status(db_path=DEFAULT_DB_PATH)


@app.get("/api/manual/search")
async def manual_search(
    q: str = Query(..., min_length=1),
    vehicle: Optional[str] = Query(default=None),
    limit: int = Query(default=8, ge=1, le=20),
) -> Dict[str, Any]:
    """Fast direct FTS5 search over indexed service manuals."""
    results = search_manual(
        query=q,
        limit=limit,
        vehicle_filter=vehicle,
        db_path=DEFAULT_DB_PATH,
        max_chars=16000,
    )
    return {"query": q, "results": results}


@app.get("/api/manual/page/{page_num}")
async def manual_page_image(
    page_num: int, manual_id: Optional[int] = Query(default=None)
) -> Response:
    """Render a 1-based PDF page as a PNG image for visual spec verification."""
    pdf_path = _resolve_manual_pdf_path(manual_id)
    if pdf_path is None:
        raise HTTPException(status_code=404, detail="No manual PDF available")

    doc = fitz.open(str(pdf_path))
    try:
        if page_num < 1 or page_num > len(doc):
            raise HTTPException(
                status_code=404,
                detail=f"Page {page_num} out of range (1..{len(doc)})",
            )
        page = doc[page_num - 1]
        pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False)
        png_bytes = pix.tobytes("png")
    finally:
        doc.close()

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/api/notes")
async def get_notes() -> Dict[str, str]:
    """Return the persistent garage / BMW shop playbook notes."""
    return {"content": load_shop_notes(DEFAULT_NOTES_PATH)}


@app.put("/api/notes")
async def update_notes(body: ShopNotesPayload) -> Dict[str, str]:
    """Save updated garage / BMW shop playbook notes."""
    saved = save_shop_notes(body.content, DEFAULT_NOTES_PATH)
    return {"status": "saved", "content": saved}


@app.post("/api/chat")
async def chat(body: ChatRequest, request: Request) -> Any:
    """Proxy chat completions to oMLX with optional Bentley RAG grounding."""
    if not body.messages:
        raise HTTPException(status_code=400, detail="messages must not be empty")

    shop_notes = load_shop_notes(DEFAULT_NOTES_PATH)
    hits: List[Dict[str, Any]] = []
    if body.use_manual:
        last_user = next(
            (m.content for m in reversed(body.messages) if m.role == "user"), ""
        )
        if last_user.strip():
            hits = search_manual(
                query=last_user,
                limit=4,
                vehicle_filter=body.vehicle_filter,
                db_path=DEFAULT_DB_PATH,
            )
        effective_system = build_rag_system_prompt(
            body.system_prompt,
            hits,
            vehicle_filter=body.vehicle_filter,
            shop_notes=shop_notes,
        )
    else:
        effective_system = build_rag_system_prompt(
            body.system_prompt,
            [],
            vehicle_filter=body.vehicle_filter,
            shop_notes=shop_notes,
        )

    sources = _format_sources(hits)
    upstream_payload: Dict[str, Any] = {
        "model": body.model or OMLX_DEFAULT_MODEL,
        "messages": _build_upstream_messages(body.messages, effective_system),
        "temperature": body.temperature,
        "stream": body.stream,
    }
    if body.max_tokens is not None:
        upstream_payload["max_tokens"] = body.max_tokens

    if body.stream:
        timeout = httpx.Timeout(connect=10.0, read=None, write=30.0, pool=10.0)
        client = _create_http_client(timeout=timeout)
        try:
            stream_ctx = client.stream(
                "POST",
                "/v1/chat/completions",
                headers=_omlx_headers(),
                json=upstream_payload,
            )
            upstream_resp = await stream_ctx.__aenter__()
        except httpx.HTTPError as exc:
            await client.aclose()
            raise HTTPException(
                status_code=503, detail=f"Cannot reach oMLX at {OMLX_BASE_URL}: {exc}"
            ) from exc

        if upstream_resp.status_code != 200:
            err_bytes = await upstream_resp.aread()
            await stream_ctx.__aexit__(None, None, None)
            await client.aclose()
            raise HTTPException(
                status_code=upstream_resp.status_code,
                detail=f"oMLX error: {err_bytes.decode('utf-8', errors='replace')}",
            )

        async def event_generator() -> AsyncIterator[bytes]:
            try:
                if sources:
                    yield f"data: {json.dumps({'sources': sources})}\n\n".encode("utf-8")
                async for chunk in upstream_resp.aiter_bytes():
                    if await request.is_disconnected():
                        break
                    if chunk:
                        yield chunk
            finally:
                await stream_ctx.__aexit__(None, None, None)
                await client.aclose()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    try:
        async with _create_http_client(timeout=120.0) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers=_omlx_headers(),
                json=upstream_payload,
            )
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503, detail=f"Cannot reach oMLX at {OMLX_BASE_URL}: {exc}"
        ) from exc

    if resp.status_code != 200:
        raise HTTPException(
            status_code=resp.status_code,
            detail=f"oMLX error: {resp.text}",
        )
    data = resp.json()
    data["sources"] = sources
    return data


if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str) -> FileResponse:
        """Serve the built React SPA when frontend/dist is present."""
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
