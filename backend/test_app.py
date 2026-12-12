import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

import app as backend_app
from ingest import _init_schema, clean_page_text, extract_bentley_page
from rag import extract_torque_lines, search_manual


def _create_sample_db(db_path: Path) -> None:
    """Seed a tiny SQLite FTS5 index for deterministic API/search tests."""
    conn = sqlite3.connect(str(db_path))
    _init_schema(conn)
    cur = conn.execute(
        """
        INSERT INTO manuals(filename, path, page_count, chunk_count, indexed_at)
        VALUES ('e36.pdf', '/tmp/e36.pdf', 100, 2, '2026-12-01T00:00:00Z')
        """
    )
    manual_id = cur.lastrowid
    conn.executemany(
        """
        INSERT INTO chapters(manual_id, title, start_page, end_page)
        VALUES (?, ?, ?, ?)
        """,
        [
            (manual_id, "020 Maintenance Program", 23, 42),
            (manual_id, "113 Cylinder Head Removal and Installation", 67, 84),
        ],
    )
    conn.executemany(
        """
        INSERT INTO chunks(manual_id, pdf_page, bentley_page, chapter, content, has_torque)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                manual_id,
                32,
                "020-10",
                "020 Maintenance Program",
                "Tightening Torques\nEngine oil drain plug\nM12 bolt: 25 Nm (18 ft-lb)\nM22 bolt: 60 Nm (44 ft-lb)",
                1,
            ),
            (
                manual_id,
                73,
                "113-7",
                "113 Cylinder Head Removal and Installation",
                "Tightening Torques\nCylinder head to engine block\nStage 1: 30 Nm (22 ft-lb)\nStage 2: +90°\nStage 3: +90°",
                1,
            ),
        ],
    )
    conn.commit()
    conn.close()


def test_clean_page_text_compacts_leaders_and_fixes_units() -> None:
    raw = (
        "Tightening Torques\n"
        "Stage 1 . . . . . . . . 30 Nm (22 ft-Ib)\n"
        "M12 . . . 72 Nm (53ft-Ib)\n"
        "Re-\ninstall bolt.\n"
        ".\n"
    )
    cleaned = clean_page_text(raw)
    assert "ft-lb" in cleaned
    assert "53 ft-lb" in cleaned
    assert "ft-Ib" not in cleaned
    assert ". . ." not in cleaned
    assert "Reinstall bolt." in cleaned


def test_extract_bentley_page_normalizes_spaces() -> None:
    assert extract_bentley_page("020- 1 0\nMAINTENANCE", "020 Maintenance") == "020-10"
    assert extract_bentley_page("113-7\nCYLINDER", "113 Cylinder Head") == "113-7"
    mid = ("x " * 300) + "\nMANUAL TRANSMISSION\n230-7\n"
    assert extract_bentley_page(mid, "230 Manual Transmission") == "230-7"


def test_extract_torque_lines_pulls_specs() -> None:
    sample = (
        "1. Drain oil.\n"
        "Tightening Torques\n"
        "Engine oil drain plug\n"
        "M12 bolt: 25 Nm (18 ft-lb)\n"
        "2. Check for leaks."
    )
    lines = extract_torque_lines(sample)
    assert any("25 Nm (18 ft-lb)" in line for line in lines)


def test_health_chapters_search_and_notes(monkeypatch, tmp_path: Path) -> None:
    db_path = tmp_path / "manual_index.sqlite3"
    notes_path = tmp_path / "workshop_notes.md"
    _create_sample_db(db_path)
    monkeypatch.setattr(backend_app, "DEFAULT_DB_PATH", db_path)
    monkeypatch.setattr(backend_app, "DEFAULT_NOTES_PATH", notes_path)

    hits = search_manual("oil drain plug torque", db_path=db_path, use_semantic=False)
    assert hits and hits[0]["bentley_page"] == "020-10"
    assert hits[0]["torque_lines"]

    client = TestClient(backend_app.app)

    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["mode"] == "offline-reference"
    assert health_resp.json()["indexed"] is True

    chapters_resp = client.get("/api/manual/chapters")
    assert chapters_resp.status_code == 200
    chapters = chapters_resp.json()["chapters"]
    assert len(chapters) == 2
    assert chapters[0]["title"] == "020 Maintenance Program"

    chap_detail = client.get(f"/api/manual/chapter/{chapters[1]['id']}")
    assert chap_detail.status_code == 200
    assert chap_detail.json()["results"][0]["bentley_page"] == "113-7"

    search_resp = client.get(
        "/api/manual/search",
        params={"q": "cylinder head bolt", "torque_only": "true"},
    )
    assert search_resp.status_code == 200
    assert search_resp.json()["results"][0]["bentley_page"] == "113-7"

    notes_resp = client.put(
        "/api/notes", json={"content": "- Always check E-Torx socket size."}
    )
    assert notes_resp.status_code == 200
    assert "E-Torx" in client.get("/api/notes").json()["content"]
