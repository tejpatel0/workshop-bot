from __future__ import annotations

import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

import fitz
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ingest import DEFAULT_DB_PATH, DEFAULT_MANUALS_DIR, ensure_manuals_indexed
from rag import (
    DEFAULT_NOTES_PATH,
    extract_torque_lines,
    get_manual_status,
    list_chapters,
    load_shop_notes,
    save_shop_notes,
    search_manual,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"


class ShopNotesPayload(BaseModel):
    """Editable persistent shop notes / BMW playbook."""

    content: str


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Ensure any PDFs in manuals/ are indexed on startup."""
    ensure_manuals_indexed(manuals_dir=DEFAULT_MANUALS_DIR, db_path=DEFAULT_DB_PATH)
    yield


app = FastAPI(title="Workshop Reference API", version="0.3.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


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
    """Report backend readiness and local manual index status."""
    status = get_manual_status(db_path=DEFAULT_DB_PATH)
    return {
        "status": "ok",
        "mode": "offline-reference",
        "indexed": status["indexed"],
        "total_chunks": status["total_chunks"],
        "has_embeddings": status["has_embeddings"],
    }


@app.get("/api/manual/status")
async def manual_status() -> Dict[str, Any]:
    """Return indexing status and metadata for loaded service manuals."""
    return get_manual_status(db_path=DEFAULT_DB_PATH)


@app.get("/api/manual/chapters")
async def manual_chapters() -> Dict[str, Any]:
    """Return all indexed TOC chapters with page ranges and torque counts."""
    return {"chapters": list_chapters(db_path=DEFAULT_DB_PATH)}


@app.get("/api/manual/chapter/{chapter_id}")
async def manual_chapter_detail(
    chapter_id: int,
    torque_only: bool = Query(default=False),
) -> Dict[str, Any]:
    """Return pages/chunks belonging to a specific TOC chapter."""
    if not DEFAULT_DB_PATH.is_file():
        raise HTTPException(status_code=404, detail="Manual index not found")

    conn = sqlite3.connect(str(DEFAULT_DB_PATH))
    try:
        chap = conn.execute(
            "SELECT id, manual_id, title, start_page, end_page FROM chapters WHERE id = ?",
            (chapter_id,),
        ).fetchone()
        if not chap:
            raise HTTPException(status_code=404, detail="Chapter not found")

        sql = """
            SELECT id, pdf_page, bentley_page, chapter, content, has_torque
            FROM chunks
            WHERE manual_id = ?
              AND pdf_page BETWEEN ? AND ?
        """
        params: List[Any] = [chap[1], chap[3], chap[4]]
        if torque_only:
            sql += " AND has_torque = 1"
        sql += " ORDER BY pdf_page, id"
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()

    results = [
        {
            "id": int(r[0]),
            "pdf_page": int(r[1]),
            "bentley_page": r[2] or f"p.{r[1]}",
            "chapter": r[3],
            "content": r[4],
            "has_torque": bool(r[5]),
            "torque_lines": extract_torque_lines(r[4]),
        }
        for r in rows
    ]
    return {
        "chapter": {
            "id": int(chap[0]),
            "title": chap[2],
            "start_page": int(chap[3]),
            "end_page": int(chap[4]),
        },
        "results": results,
    }


@app.get("/api/manual/search")
async def manual_search(
    q: str = Query(..., min_length=1),
    vehicle: Optional[str] = Query(default=None),
    chapter: Optional[str] = Query(default=None),
    torque_only: bool = Query(default=False),
    limit: int = Query(default=10, ge=1, le=25),
) -> Dict[str, Any]:
    """Fast hybrid FTS5 + vector search over indexed service manuals."""
    results = search_manual(
        query=q,
        limit=limit,
        vehicle_filter=vehicle,
        chapter_filter=chapter,
        torque_only=torque_only,
        db_path=DEFAULT_DB_PATH,
        max_chars=20000,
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
