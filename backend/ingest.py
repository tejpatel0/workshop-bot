from __future__ import annotations

import argparse
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import fitz
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MANUALS_DIR = Path(os.getenv("MANUALS_DIR", str(ROOT_DIR / "manuals")))
DEFAULT_DB_PATH = Path(
    os.getenv("MANUAL_DB_PATH", str(ROOT_DIR / "data" / "manual_index.sqlite3"))
)
DEFAULT_EMBED_CACHE = Path(
    os.getenv("FASTEMBED_CACHE_PATH", str(ROOT_DIR / "data" / "fastembed_cache"))
)
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "BAAI/bge-small-en-v1.5")

_LEADER_DOTS_RE = re.compile(r"(?:\s*\.\s*){3,}")
_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,:;)])")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_BENTLEY_PAGE_RE = re.compile(r"\b(\d{3})[ \t]*-[ \t]*(\d{1,2}(?:[ \t]\d)?)\b")
_TORQUE_SIGNAL_RE = re.compile(
    r"(?:tightening\s+torques?|\b\d+(?:\.\d+)?\s*(?:nm|ft-lb|in-lb)\b)",
    re.IGNORECASE,
)

_EMBEDDER = None


def get_embedder():
    """Lazily initialize and cache the CPU-only FastEmbed model."""
    global _EMBEDDER
    if _EMBEDDER is None:
        from fastembed import TextEmbedding

        DEFAULT_EMBED_CACHE.mkdir(parents=True, exist_ok=True)
        _EMBEDDER = TextEmbedding(
            model_name=EMBED_MODEL_NAME,
            cache_dir=str(DEFAULT_EMBED_CACHE),
        )
    return _EMBEDDER


def clean_page_text(raw_text: str) -> str:
    """Normalize OCR noise and collapse leader dots to keep chunks compact."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Fix common Bentley OCR character and unit typos (including glued digits like 53ft-Ib).
    text = text.replace("¡", "l")
    text = re.sub(r"(\d+)\s*ft[\s-]*[Il1]b\b", r"\1 ft-lb", text)
    text = re.sub(r"\bft[\s-]*[Il1]b\b", "ft-lb", text)
    text = re.sub(r"(\d+)\s*in[\s-]*[Il1]b\b", r"\1 in-lb", text)
    text = re.sub(r"\bin[\s-]*[Il1]b\b", "in-lb", text)
    text = re.sub(r"\b(\d+)\s+Nm\b", r"\1 Nm", text)

    # Collapse dotted leader lines ("Stage 1 . . . . . 30 Nm" -> "Stage 1: 30 Nm").
    text = _LEADER_DOTS_RE.sub(": ", text)
    # Rejoin words split across line wraps.
    text = _HYPHEN_WRAP_RE.sub(r"\1\2", text)

    cleaned_lines: List[str] = []
    for raw_line in text.split("\n"):
        line = _MULTI_SPACE_RE.sub(" ", raw_line).strip()
        if not line:
            continue
        if sum(ch.isalnum() for ch in line) < 2:
            continue
        line = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", line)
        line = re.sub(r"^:\s*", "", line)
        line = re.sub(r"\s*:\s*:", ":", line)
        if line:
            cleaned_lines.append(line)

    joined = "\n".join(cleaned_lines)
    return _MULTI_NEWLINE_RE.sub("\n\n", joined).strip()


def extract_bentley_page(raw_text: str, chapter: str) -> str:
    """Extract the printed Bentley section-page code (e.g. '230-7'), if present."""
    chapter_num = chapter.split(" ", 1)[0] if chapter else ""
    if chapter_num:
        for sec, pg in _BENTLEY_PAGE_RE.findall(raw_text):
            if sec == chapter_num:
                normalized_pg = re.sub(r"[ \t]+", "", pg)
                return f"{sec}-{normalized_pg}"

    edge_matches = _BENTLEY_PAGE_RE.findall(raw_text[:450] + "\n" + raw_text[-350:])
    if edge_matches:
        sec, pg = edge_matches[0]
        normalized_pg = re.sub(r"[ \t]+", "", pg)
        return f"{sec}-{normalized_pg}"
    return ""


def _build_chapter_lookup(doc: fitz.Document) -> Dict[int, str]:
    """Map 1-based PDF page numbers to the active top-level TOC chapter."""
    toc = doc.get_toc()
    starts: List[Tuple[int, str]] = []
    for level, title, page_num in toc:
        if level == 1 and page_num >= 1:
            clean_title = re.sub(r"\s+", " ", title).strip()
            starts.append((page_num, clean_title))
    starts.sort(key=lambda item: item[0])

    lookup: Dict[int, str] = {}
    current = "Manual"
    idx = 0
    for pdf_page in range(1, len(doc) + 1):
        while idx < len(starts) and starts[idx][0] <= pdf_page:
            current = starts[idx][1]
            idx += 1
        lookup[pdf_page] = current
    return lookup


def chunk_text(text: str, max_chars: int = 1350, overlap_lines: int = 2) -> List[str]:
    """Split long cleaned pages along line boundaries without fragmenting lines."""
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    lines = text.split("\n")
    chunks: List[str] = []
    start = 0
    while start < len(lines):
        total = 0
        end = start
        while end < len(lines):
            line_len = len(lines[end]) + 1
            if end > start and total + line_len > max_chars:
                break
            total += line_len
            end += 1
        chunk = "\n".join(lines[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(lines):
            break
        start = max(start + 1, end - overlap_lines)
    return chunks


def _init_schema(conn: sqlite3.Connection) -> None:
    """Create SQLite tables, embedding column, and FTS5 index if missing."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS manuals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            path TEXT NOT NULL UNIQUE,
            page_count INTEGER NOT NULL,
            chunk_count INTEGER NOT NULL,
            indexed_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            manual_id INTEGER NOT NULL REFERENCES manuals(id) ON DELETE CASCADE,
            pdf_page INTEGER NOT NULL,
            bentley_page TEXT NOT NULL,
            chapter TEXT NOT NULL,
            content TEXT NOT NULL,
            has_torque INTEGER NOT NULL DEFAULT 0,
            embedding BLOB
        );

        CREATE INDEX IF NOT EXISTS idx_chunks_pdf_page ON chunks(pdf_page);

        CREATE TABLE IF NOT EXISTS chapters (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            manual_id INTEGER NOT NULL REFERENCES manuals(id) ON DELETE CASCADE,
            title TEXT NOT NULL,
            start_page INTEGER NOT NULL,
            end_page INTEGER NOT NULL
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            chapter,
            bentley_page,
            content,
            content='chunks',
            content_rowid='id',
            tokenize='porter unicode61'
        );

        CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
            INSERT INTO chunks_fts(rowid, chapter, bentley_page, content)
            VALUES (new.id, new.chapter, new.bentley_page, new.content);
        END;

        CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, chapter, bentley_page, content)
            VALUES ('delete', old.id, old.chapter, old.bentley_page, old.content);
        END;
        """
    )
    cols = {r[1] for r in conn.execute("PRAGMA table_info(chunks)").fetchall()}
    if "embedding" not in cols:
        conn.execute("ALTER TABLE chunks ADD COLUMN embedding BLOB")


def _extract_chapter_ranges(doc: fitz.Document) -> List[Tuple[str, int, int]]:
    """Build ordered (title, start_page, end_page) tuples from the PDF TOC."""
    toc = doc.get_toc()
    starts: List[Tuple[int, str]] = []
    for level, title, page_num in toc:
        if level == 1 and page_num >= 1:
            clean_title = re.sub(r"\s+", " ", title).strip()
            starts.append((page_num, clean_title))
    starts.sort(key=lambda item: item[0])

    total_pages = len(doc)
    ranges: List[Tuple[str, int, int]] = []
    for i, (start_page, title) in enumerate(starts):
        next_start = starts[i + 1][0] if i + 1 < len(starts) else total_pages + 1
        end_page = max(start_page, next_start - 1)
        ranges.append((title, start_page, end_page))
    return ranges


def _populate_chapters(
    conn: sqlite3.Connection, manual_id: int, doc: fitz.Document
) -> None:
    """Populate the chapters table for a manual from its PDF TOC."""
    conn.execute("DELETE FROM chapters WHERE manual_id = ?", (manual_id,))
    ranges = _extract_chapter_ranges(doc)
    if ranges:
        conn.executemany(
            """
            INSERT INTO chapters(manual_id, title, start_page, end_page)
            VALUES (?, ?, ?, ?)
            """,
            [(manual_id, title, start, end) for title, start, end in ranges],
        )


def _compute_embeddings(texts: List[str]) -> List[bytes]:
    """Compute normalized float32 embedding blobs using CPU FastEmbed."""
    if not texts:
        return []
    embedder = get_embedder()
    blobs: List[bytes] = []
    for vec in embedder.embed(texts, batch_size=64):
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr = arr / norm
        blobs.append(arr.tobytes())
    return blobs


def ingest_pdf(
    pdf_path: Path,
    db_path: Path = DEFAULT_DB_PATH,
    force: bool = False,
    with_embeddings: bool = True,
) -> Dict[str, int]:
    """Extract, clean, chunk, embed, and index a PDF manual into SQLite."""
    pdf_path = pdf_path.resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Manual PDF not found: {pdf_path}")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON;")
    _init_schema(conn)

    existing = conn.execute(
        "SELECT id, page_count, chunk_count FROM manuals WHERE filename = ?",
        (pdf_path.name,),
    ).fetchone()
    if existing and not force:
        chap_count = conn.execute(
            "SELECT COUNT(*) FROM chapters WHERE manual_id = ?", (existing[0],)
        ).fetchone()[0]
        if chap_count == 0:
            doc = fitz.open(str(pdf_path))
            _populate_chapters(conn, existing[0], doc)
            doc.close()
            conn.commit()
        if with_embeddings:
            missing_emb = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE manual_id = ? AND embedding IS NULL",
                (existing[0],),
            ).fetchone()[0]
            if missing_emb == 0:
                conn.close()
                return {
                    "pages": int(existing[1]),
                    "chunks": int(existing[2]),
                    "skipped": 1,
                }
        else:
            conn.close()
            return {
                "pages": int(existing[1]),
                "chunks": int(existing[2]),
                "skipped": 1,
            }

    if existing:
        conn.execute("DELETE FROM manuals WHERE id = ?", (existing[0],))

    doc = fitz.open(str(pdf_path))
    chapter_by_page = _build_chapter_lookup(doc)
    now_iso = datetime.now(timezone.utc).isoformat()

    cur = conn.execute(
        """
        INSERT INTO manuals(filename, path, page_count, chunk_count, indexed_at)
        VALUES (?, ?, ?, 0, ?)
        """,
        (pdf_path.name, str(pdf_path), len(doc), now_iso),
    )
    manual_id = cur.lastrowid

    chunk_meta: List[Tuple[int, int, str, str, str, int]] = []
    embed_inputs: List[str] = []

    for idx in range(len(doc)):
        pdf_page = idx + 1
        raw = doc[idx].get_text("text")
        cleaned = clean_page_text(raw)
        if not cleaned:
            continue
        chapter = chapter_by_page.get(pdf_page, "Manual")
        bentley_page = extract_bentley_page(raw, chapter)
        for chunk in chunk_text(cleaned):
            has_torque = 1 if _TORQUE_SIGNAL_RE.search(chunk) else 0
            chunk_meta.append(
                (manual_id, pdf_page, bentley_page, chapter, chunk, has_torque)
            )
            embed_inputs.append(f"[{chapter} | {bentley_page}]\n{chunk}")

    blobs: List[Optional[bytes]]
    if with_embeddings and embed_inputs:
        blobs = _compute_embeddings(embed_inputs)
    else:
        blobs = [None] * len(chunk_meta)

    rows = [(*meta, blob) for meta, blob in zip(chunk_meta, blobs)]
    conn.executemany(
        """
        INSERT INTO chunks(
            manual_id, pdf_page, bentley_page, chapter, content, has_torque, embedding
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.execute(
        "UPDATE manuals SET chunk_count = ? WHERE id = ?",
        (len(rows), manual_id),
    )
    _populate_chapters(conn, manual_id, doc)
    conn.commit()
    page_count = len(doc)
    doc.close()
    conn.close()
    return {"pages": page_count, "chunks": len(rows), "skipped": 0}


def ensure_manuals_indexed(
    manuals_dir: Path = DEFAULT_MANUALS_DIR,
    db_path: Path = DEFAULT_DB_PATH,
    force: bool = False,
    with_embeddings: bool = True,
) -> List[Dict[str, object]]:
    """Index every PDF found in manuals_dir if not already indexed."""
    if not manuals_dir.exists():
        return []
    results: List[Dict[str, object]] = []
    for pdf_file in sorted(manuals_dir.glob("*.pdf")):
        stats = ingest_pdf(
            pdf_file, db_path=db_path, force=force, with_embeddings=with_embeddings
        )
        results.append({"filename": pdf_file.name, **stats})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDF manuals into SQLite.")
    parser.add_argument("--manuals-dir", type=Path, default=DEFAULT_MANUALS_DIR)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--force", action="store_true", help="Rebuild existing indexes.")
    parser.add_argument(
        "--no-embeddings", action="store_true", help="Skip computing vector embeddings."
    )
    args = parser.parse_args()

    results = ensure_manuals_indexed(
        manuals_dir=args.manuals_dir,
        db_path=args.db,
        force=args.force,
        with_embeddings=not args.no_embeddings,
    )
    if not results:
        print(f"No PDF files found in {args.manuals_dir}")
        return
    for item in results:
        print(item)


if __name__ == "__main__":
    main()
