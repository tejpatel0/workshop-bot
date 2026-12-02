from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from ingest import DEFAULT_DB_PATH

MAX_RAG_CHARS = 4000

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

_TORQUE_QUERY_RE = re.compile(
    r"\b(?:torque|torques|tighten|tightening|spec|specs|nm|ft-lb|ft\s*lb|angle|stage)\b",
    re.IGNORECASE,
)


def extract_search_terms(query: str) -> List[str]:
    """Extract clean alphanumeric search tokens plus garage synonym expansions."""
    raw_tokens = re.findall(r"[A-Za-z0-9]+", query.lower())
    terms: List[str] = []
    seen: Set[str] = set()

    for tok in raw_tokens:
        if len(tok) < 2 or tok in _STOP_WORDS:
            continue
        if tok not in seen:
            seen.add(tok)
            terms.append(tok)
        for syn in _SYNONYMS.get(tok, []):
            if syn not in seen:
                seen.add(syn)
                terms.append(syn)
    return terms


def _build_fts_query(terms: List[str]) -> str:
    """Build a safe FTS5 OR query from sanitized alphanumeric tokens."""
    quoted = [f'"{term}"' for term in terms[:12]]
    return " OR ".join(quoted)


def get_manual_status(db_path: Path = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """Return metadata about indexed manuals without failing if DB is absent."""
    if not db_path.is_file():
        return {"indexed": False, "manuals": [], "total_chunks": 0}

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
        return {
            "indexed": len(manuals) > 0,
            "manuals": manuals,
            "total_chunks": total_chunks,
        }
    except sqlite3.Error:
        return {"indexed": False, "manuals": [], "total_chunks": 0}
    finally:
        conn.close()


def search_manual(
    query: str,
    limit: int = 5,
    vehicle_filter: Optional[str] = None,
    db_path: Path = DEFAULT_DB_PATH,
    max_chars: int = MAX_RAG_CHARS,
) -> List[Dict[str, Any]]:
    """Search indexed manual chunks via FTS5 BM25 + torque/variant re-ranking."""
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
        rows = conn.execute(
            """
            SELECT
                c.id,
                c.pdf_page,
                c.bentley_page,
                c.chapter,
                c.content,
                c.has_torque,
                bm25(chunks_fts, 2.0, 1.5, 1.0) AS rank
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
            ORDER BY rank
            LIMIT 120
            """,
            (fts_query,),
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()

    scored: List[Tuple[float, Dict[str, Any]]] = []
    core_terms = [
        t
        for t in re.findall(r"[A-Za-z0-9]+", query.lower())
        if t not in _STOP_WORDS and len(t) >= 2
    ]
    core_bigrams = [
        f"{core_terms[i]} {core_terms[i + 1]}" for i in range(len(core_terms) - 1)
    ]

    for row_id, pdf_page, bentley_page, chapter, content, has_torque, bm25_rank in rows:
        haystack = f"{chapter}\n{content}".lower()
        chapter_lower = chapter.lower()
        # More distinct core query terms matched -> stronger relevance.
        term_hits = sum(1 for t in core_terms if t in haystack)
        chapter_hits = sum(1 for t in core_terms if t in chapter_lower)
        bigram_hits = sum(1 for bg in core_bigrams if bg in haystack)
        torque_bonus = 1.5 if (is_torque_query and has_torque) else 0.0
        variant_bonus = 1.2 if any(ft in haystack for ft in filter_tokens) else 0.0
        # Penalize back-of-book INDEX pages when substantive manual pages exist.
        index_penalty = -6.0 if chapter_lower == "index" else 0.0
        # bm25() in SQLite is negative (more negative = better match).
        score = (
            (-float(bm25_rank))
            + (term_hits * 3.5)
            + (chapter_hits * 2.0)
            + (bigram_hits * 3.0)
            + torque_bonus
            + variant_bonus
            + index_penalty
        )

        scored.append(
            (
                score,
                {
                    "id": row_id,
                    "pdf_page": int(pdf_page),
                    "bentley_page": bentley_page or f"p.{pdf_page}",
                    "chapter": chapter,
                    "content": content,
                    "has_torque": bool(has_torque),
                    "score": round(score, 2),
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


def build_rag_system_prompt(
    base_prompt: Optional[str],
    hits: List[Dict[str, Any]],
    vehicle_filter: Optional[str] = None,
) -> str:
    """Append compact, cited manual excerpts and anti-hallucination rules."""
    sections: List[str] = []
    if base_prompt and base_prompt.strip():
        sections.append(base_prompt.strip())

    if vehicle_filter and vehicle_filter.strip():
        sections.append(f"Target vehicle/engine variant: {vehicle_filter.strip()}.")

    if not hits:
        sections.append(
            "No matching excerpts were found in the Bentley E36 manual for this turn. "
            "If the user asks for an exact torque spec or factory figure you are not 100% sure of, "
            "explicitly say it was not found in the retrieved manual pages instead of guessing."
        )
        return "\n\n".join(sections)

    excerpt_blocks = []
    for hit in hits:
        header = f"[Bentley {hit['bentley_page']} | PDF p.{hit['pdf_page']} | {hit['chapter']}]"
        excerpt_blocks.append(f"{header}\n{hit['content']}")

    sections.append(
        "Use the Bentley BMW E36 Factory Service Manual excerpts below as your primary source of truth. "
        "Quote exact Nm and ft-lb values along with the Bentley section/page (e.g. 'Bentley 113-7, PDF p.73'). "
        "Note any engine-specific conditions (M42, M44, M50, M52, S50, S52, Stage 1/2/angle). "
        "If the exact spec is missing from these excerpts, clearly state that it is not in the retrieved pages rather than guessing.\n\n"
        "=== BENTLEY E36 MANUAL EXCERPTS ===\n"
        + "\n\n---\n\n".join(excerpt_blocks)
    )
    return "\n\n".join(sections)
