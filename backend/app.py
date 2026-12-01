from __future__ import annotations

import os
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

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
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=2048, ge=1, le=32768)
    stream: bool = True


app = FastAPI(title="Workshop Chat API", version="0.1.0")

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


@app.post("/api/chat")
async def chat(body: ChatRequest, request: Request) -> Any:
    """Proxy chat completions to oMLX with optional SSE streaming."""
    if not body.messages:
        raise HTTPException(status_code=400, detail="messages must not be empty")

    upstream_payload: Dict[str, Any] = {
        "model": body.model or OMLX_DEFAULT_MODEL,
        "messages": _build_upstream_messages(body.messages, body.system_prompt),
        "temperature": body.temperature,
        "stream": body.stream,
    }
    if body.max_tokens is not None:
        upstream_payload["max_tokens"] = body.max_tokens

    if body.stream:
        # Validate upstream connection before returning StreamingResponse so errors map cleanly.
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
    return resp.json()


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
