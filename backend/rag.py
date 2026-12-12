from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from ingest import DEFAULT_DB_PATH, ROOT_DIR, get_embedder

MAX_RAG_CHARS = 4200
DEFAULT_NOTES_PATH = Path(
    os.getenv("WORKSHOP_NOTES_PATH", str(ROOT_DIR / "data" / "workshop_notes.md"))
)

DEFAULT_SHOP_NOTES = """# Shop Notes & BMW E36 Playbook

- Verify fastener size (M8 / M10 / M12) and head style (E-Torx vs hex) before applying torque.
- Torx-head bellhousing bolts on E36 transmissions must always be installed with washers.
- Support the engine from above before unbolting the transmission crossmember or mounts.
- When working on older E36 cooling or suspension hardware, inspect plastic fittings and replace one-time locknuts.
"""

_STOP_WORDS: Set[str] = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "e36",
    "for",
    "from",
    "get",
    "how",
    "i",
    "in",
    "is",
    "it",
    "know",
    "me",
    "my",
    "of",
    "on",
    "or",
    "should",
    "tell",
    "that",
    "the",
    "this",
    "to",
    "what",
    "when",
    "where",
    "which",
    "with",
    "you",
    "your",
    "bmw",
}

_SYNONYMS: Dict[str, List[str]] = {
    "guibo": ["flex", "disc", "driveshaft"],
    "rtab": ["trailing", "arm", "bushing"],
    "fcab": ["control", "arm", "bushing"],
    "lug": ["wheel", "bolt"],
    "lugs": ["wheel", "bolt"],
    "bellhousing": ["bellhousing", "transmission", "torx", "flywheel"],
    "headbolt": ["cylinder", "head", "bolt"],
    "headbolts": ["cylinder", "head", "bolt"],
    "spark": ["spark", "plug"],
    "plugs": ["spark", "plug"],
    "oil": ["oil", "drain", "filter"],
    "coolant": ["coolant", "bleed", "radiator"],
    "torque": ["tightening", "torque", "nm"],
    "torques": ["tightening", "torque", "nm"],
    "spec": ["tightening", "torque"],
    "specs": ["tightening", "torque"],
}

_COMPOUND_PAIRS: Dict[Tuple[str, str], str] = {
    ("bell", "housing"): "bellhousing",
    ("head", "bolt"): "headbolt",
    ("head", "bolts"): "headbolts",
    ("fly", "wheel"): "flywheel",
    ("drive", "shaft"): "driveshaft",
}

_TORQUE_QUERY_RE = re.compile(
    r"\b(?:torque|torques|tighten|tightening|spec|specs|nm|ft-lb|ft\s*lb|angle|stage)\b",
    re.IGNORECASE,
)

# Cached vector matrix per db_path: (chunk_count, ids, matrix, row_meta)
_VECTOR_CACHE: Dict[str, Tuple[int, List[int], np.ndarray, Dict[int, Tuple[int, str, str, str, int]]]] = {}


def extract_search_terms(query: str) -> List[str]:
    """Extract clean search tokens, compound joins, and automotive synonyms."""
    raw_tokens = re.findall(r"[A-Za-z0-9]+", query.lower())
    terms: List[str] = []
    seen: Set[str] = set()

    def add_term(tok: str) -> None:
        if tok not in seen:
            seen.add(tok)
            terms.append(tok)
        for syn in _SYNONYMS.get(tok, []):
            if syn not in seen:
                seen.add(syn)
                terms.append(syn)

    for idx, tok in enumerate(raw_tokens):
        if idx + 1 < len(raw_tokens):
            joined = _COMPOUND_PAIRS.get((tok, raw_tokens[idx + 1]))
            if joined:
                add_term(joined)
        if len(tok) < 2 or tok in _STOP_WORDS:
            continue
        add_term(tok)
    return terms


def _build_fts_query(terms: List[str]) -> str:
    """Build a safe FTS5 OR query from sanitized alphanumeric tokens."""
    quoted = [f'"{term}"' for term in terms[:14]]
    return " OR ".join(quoted)


def _load_vector_index(
    db_path: Path,
) -> Optional[Tuple[List[int], np.ndarray, Dict[int, Tuple[int, str, str, str, int]]]]:
    """Load and cache normalized chunk embeddings from SQLite."""
    cache_key = str(db_path.resolve())
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            """
            SELECT id, pdf_page, bentley_page, chapter, content, has_torque, embedding
            FROM chunks
            WHERE embedding IS NOT NULL
            ORDER BY id
            """
        ).fetchall()
    except sqlite3.Error:
        return None
    finally:
        conn.close()

    if not rows:
        return None

    cached = _VECTOR_CACHE.get(cache_key)
    if cached and cached[0] == len(rows):
        return cached[1], cached[2], cached[3]

    ids: List[int] = []
    vectors: List[np.ndarray] = []
    meta: Dict[int, Tuple[int, str, str, str, int]] = {}
    for row_id, pdf_page, bentley_page, chapter, content, has_torque, blob in rows:
        vec = np.frombuffer(blob, dtype=np.float32)
        if vec.size == 0:
            continue
        ids.append(int(row_id))
        vectors.append(vec)
        meta[int(row_id)] = (int(pdf_page), bentley_page, chapter, content, int(has_torque))

    if not vectors:
        return None

    matrix = np.vstack(vectors)
    _VECTOR_CACHE[cache_key] = (len(rows), ids, matrix, meta)
    return ids, matrix, meta


def _semantic_search(
    query: str, db_path: Path, top_k: int = 50
) -> Tuple[List[Tuple[int, float]], Dict[int, Tuple[int, str, str, str, int]]]:
    """Return top_k (chunk_id, cosine_score) hits using CPU FastEmbed."""
    loaded = _load_vector_index(db_path)
    if loaded is None:
        return [], {}

    ids, matrix, meta = loaded
    embedder = get_embedder()
    q_vec = next(embedder.embed([query]))
    q_arr = np.asarray(q_vec, dtype=np.float32)
    q_norm = float(np.linalg.norm(q_arr))
    if q_norm > 0.0:
        q_arr = q_arr / q_norm

    scores = np.sum(matrix * q_arr, axis=1)
    k = min(top_k, len(ids))
    top_indices = np.argpartition(scores, -k)[-k:]
    sorted_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
    return [(ids[i], float(scores[i])) for i in sorted_indices], meta


def get_manual_status(db_path: Path = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """Return metadata about indexed manuals without failing if DB is absent."""
    if not db_path.is_file():
        return {"indexed": False, "manuals": [], "total_chunks": 0, "has_embeddings": False}

    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT id, filename, path, page_count, chunk_count, indexed_at FROM manuals ORDER BY id"
        ).fetchall()
        manuals = [
            {
                "id": r[0],
                "filename": r[1],
                "path": r[2],
                "page_count": r[3],
                "chunk_count": r[4],
                "indexed_at": r[5],
            }
            for r in rows
        ]
        total_chunks = sum(m["chunk_count"] for m in manuals)
        emb_count = conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL"
        ).fetchone()[0]
        return {
            "indexed": len(manuals) > 0,
            "manuals": manuals,
            "total_chunks": total_chunks,
            "has_embeddings": emb_count > 0,
        }
    except sqlite3.Error:
        return {"indexed": False, "manuals": [], "total_chunks": 0, "has_embeddings": False}
    finally:
        conn.close()


def extract_torque_lines(content: str, max_lines: int = 18) -> List[str]:
    """Pull torque spec lines and immediate component headings from chunk text."""
    lines = [line.strip() for line in content.split("\n") if line.strip()]
    unit_re = re.compile(
        r"(?:\b\d+(?:[.,-]\d+)*\s*(?:nm|ft-lb|in-lb)\b|\+\s*\d+°|stage\s+[123])",
        re.IGNORECASE,
    )
    ignore_prev_re = re.compile(r"(?:following|follows|below):?$", re.IGNORECASE)
    selected: List[str] = []
    seen: Set[str] = set()

    for idx, line in enumerate(lines):
        if not unit_re.search(line):
            continue
        if idx > 0:
            prev = lines[idx - 1].lstrip('" ').strip()
            if (
                prev
                and prev not in seen
                and not unit_re.search(prev)
                and not ignore_prev_re.search(prev)
                and len(prev) < 90
                and (
                    "tightening" in prev.lower()
                    or '"' in lines[idx - 1]
                    or prev.lower().startswith("m")
                    or "bolt" in prev.lower()
                    or "nut" in prev.lower()
                    or "plug" in prev.lower()
                    or "to " in prev.lower()
                )
            ):
                seen.add(prev)
                selected.append(prev)
        clean_line = line.lstrip('" ').strip()
        if clean_line not in seen:
            seen.add(clean_line)
            selected.append(clean_line)
        if len(selected) >= max_lines:
            break
    return selected


def list_chapters(db_path: Path = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """Return TOC chapters with page ranges and indexed chunk counts."""
    if not db_path.is_file():
        return []
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            """
            SELECT
                ch.id,
                ch.title,
                ch.start_page,
                ch.end_page,
                COUNT(c.id) AS chunk_count,
                COALESCE(SUM(c.has_torque), 0) AS torque_chunks
            FROM chapters ch
            LEFT JOIN chunks c
                ON c.manual_id = ch.manual_id
               AND c.pdf_page BETWEEN ch.start_page AND ch.end_page
            GROUP BY ch.id, ch.title, ch.start_page, ch.end_page
            ORDER BY ch.start_page, ch.id
            """
        ).fetchall()
        return [
            {
                "id": int(r[0]),
                "title": r[1],
                "start_page": int(r[2]),
                "end_page": int(r[3]),
                "chunk_count": int(r[4]),
                "torque_chunks": int(r[5]),
            }
            for r in rows
        ]
    except sqlite3.Error:
        return []
    finally:
        conn.close()


def search_manual(
    query: str,
    limit: int = 8,
    vehicle_filter: Optional[str] = None,
    chapter_filter: Optional[str] = None,
    torque_only: bool = False,
    db_path: Path = DEFAULT_DB_PATH,
    max_chars: int = MAX_RAG_CHARS,
    use_semantic: bool = True,
) -> List[Dict[str, Any]]:
    """Hybrid search combining FTS5 BM25 + semantic embeddings via RRF."""
    if not db_path.is_file():
        return []

    terms = extract_search_terms(query)
    if not terms:
        return []

    fts_query = _build_fts_query(terms)
    is_torque_query = bool(_TORQUE_QUERY_RE.search(query))
    filter_tokens = (
        [t.lower() for t in re.findall(r"[A-Za-z0-9]+", vehicle_filter) if len(t) >= 2]
        if vehicle_filter
        else []
    )

    conn = sqlite3.connect(str(db_path))
    try:
        fts_rows = conn.execute(
            """
            SELECT
                c.id,
                c.pdf_page,
                c.bentley_page,
                c.chapter,
                c.content,
                c.has_torque
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
            ORDER BY bm25(chunks_fts, 2.0, 1.5, 1.0)
            LIMIT 80
            """,
            (fts_query,),
        ).fetchall()
    except sqlite3.Error:
        fts_rows = []
    finally:
        conn.close()

    candidates: Dict[int, Tuple[int, str, str, str, int]] = {}
    fts_ranks: Dict[int, int] = {}
    for rank_idx, (row_id, pdf_page, bentley_page, chapter, content, has_torque) in enumerate(fts_rows):
        cid = int(row_id)
        candidates[cid] = (int(pdf_page), bentley_page, chapter, content, int(has_torque))
        fts_ranks[cid] = rank_idx + 1

    vec_ranks: Dict[int, int] = {}
    vec_sims: Dict[int, float] = {}
    if use_semantic:
        try:
            sem_hits, sem_meta = _semantic_search(query, db_path=db_path, top_k=60)
            for rank_idx, (cid, sim) in enumerate(sem_hits):
                vec_ranks[cid] = rank_idx + 1
                vec_sims[cid] = sim
                if cid not in candidates and cid in sem_meta:
                    candidates[cid] = sem_meta[cid]
        except Exception:
            # Degrade cleanly to FTS5-only if embedding model cannot load.
            pass

    if not candidates:
        return []

    core_terms = [
        t
        for t in re.findall(r"[A-Za-z0-9]+", query.lower())
        if t not in _STOP_WORDS and len(t) >= 2
    ]
    core_bigrams = [
        f"{core_terms[i]} {core_terms[i + 1]}" for i in range(len(core_terms) - 1)
    ]

    rrf_k = 40.0
    chapter_filter_lower = chapter_filter.strip().lower() if chapter_filter else ""
    scored: List[Tuple[float, Dict[str, Any]]] = []
    for cid, (pdf_page, bentley_page, chapter, content, has_torque) in candidates.items():
        if torque_only and not has_torque:
            continue
        chapter_lower = chapter.lower()
        if chapter_filter_lower and chapter_filter_lower not in chapter_lower:
            continue
        haystack = f"{chapter}\n{content}".lower()

        rrf = 0.0
        if cid in fts_ranks:
            rrf += 1.0 / (rrf_k + fts_ranks[cid])
        if cid in vec_ranks:
            rrf += 1.25 / (rrf_k + vec_ranks[cid])

        term_hits = sum(1 for t in core_terms if t in haystack)
        chapter_hits = sum(1 for t in core_terms if t in chapter_lower)
        bigram_hits = sum(1 for bg in core_bigrams if bg in haystack)
        torque_bonus = 0.012 if (is_torque_query and has_torque) else 0.0
        variant_bonus = 0.010 if any(ft in haystack for ft in filter_tokens) else 0.0
        index_penalty = -0.05 if chapter_lower == "index" else 0.0

        score = (
            rrf
            + (term_hits * 0.004)
            + (chapter_hits * 0.003)
            + (bigram_hits * 0.005)
            + torque_bonus
            + variant_bonus
            + index_penalty
        )

        scored.append(
            (
                score,
                {
                    "id": cid,
                    "pdf_page": pdf_page,
                    "bentley_page": bentley_page or f"p.{pdf_page}",
                    "chapter": chapter,
                    "content": content,
                    "has_torque": bool(has_torque),
                    "torque_lines": extract_torque_lines(content),
                    "semantic": round(vec_sims.get(cid, 0.0), 3),
                    "score": round(score, 4),
                },
            )
        )

    scored.sort(key=lambda item: item[0], reverse=True)

    selected: List[Dict[str, Any]] = []
    seen_pages: Set[int] = set()
    used_chars = 0

    for _, item in scored:
        if item["pdf_page"] in seen_pages:
            continue
        if selected and used_chars + len(item["content"]) > max_chars:
            continue
        seen_pages.add(item["pdf_page"])
        used_chars += len(item["content"])
        selected.append(item)
        if len(selected) >= limit:
            break

    return selected


def load_shop_notes(notes_path: Path = DEFAULT_NOTES_PATH) -> str:
    """Read persistent garage/BMW playbook notes, seeding defaults on first use."""
    if not notes_path.is_file():
        notes_path.parent.mkdir(parents=True, exist_ok=True)
        notes_path.write_text(DEFAULT_SHOP_NOTES, encoding="utf-8")
        return DEFAULT_SHOP_NOTES
    return notes_path.read_text(encoding="utf-8")


def save_shop_notes(content: str, notes_path: Path = DEFAULT_NOTES_PATH) -> str:
    """Persist updated garage/BMW playbook notes."""
    notes_path.parent.mkdir(parents=True, exist_ok=True)
    notes_path.write_text(content, encoding="utf-8")
    return content

