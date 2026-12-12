import json
import sqlite3
from pathlib import Path
from typing import Any, Dict

import httpx
from fastapi.testclient import TestClient

import app as backend_app
from ingest import _init_schema, clean_page_text, extract_bentley_page
from rag import search_manual


def _make_mock_client(handler) -> httpx.AsyncClient:
    """Create an httpx.AsyncClient backed by a MockTransport."""
    transport = httpx.MockTransport(handler)
    return httpx.AsyncClient(base_url="http://127.0.0.1:8000", transport=transport)


def _create_sample_db(db_path: Path) -> None:
    """Seed a tiny SQLite FTS5 index for deterministic API/RAG tests."""
    conn = sqlite3.connect(str(db_path))
    _init_schema(conn)
    cur = conn.execute(
        """
        INSERT INTO manuals(filename, path, page_count, chunk_count, indexed_at)
        VALUES ('e36.pdf', '/tmp/e36.pdf', 2, 2, '2026-12-01T00:00:00Z')
        """
    )
    manual_id = cur.lastrowid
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
                "Tightening Torques\nEngine oil drain plug M12 bolt: 25 Nm (18 ft-lb)\nM22 bolt: 60 Nm (44 ft-lb)",
                1,
            ),
            (
                manual_id,
                73,
                "113-7",
                "113 Cylinder Head Removal and Installation",
                "Tightening Torques\nCylinder head to engine block: Stage 1: 30 Nm (22 ft-lb), Stage 2: +90°, Stage 3: +90°",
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


def test_health_ok(monkeypatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "gemma-4-12B-it-oQ4e-mtp"}]})

    monkeypatch.setattr(
        backend_app, "_create_http_client", lambda timeout=10.0: _make_mock_client(handler)
    )
    client = TestClient(backend_app.app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["omlx_reachable"] is True


def test_list_models(monkeypatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "gemma-4-12B-it-oQ4e-mtp"},
                    {"id": "Qwen3.5-9B-MLX-4bit"},
                ]
            },
        )

    monkeypatch.setattr(
        backend_app, "_create_http_client", lambda timeout=10.0: _make_mock_client(handler)
    )
    client = TestClient(backend_app.app)
    resp = client.get("/api/models")
    assert resp.status_code == 200
    assert resp.json()["models"] == [
        "gemma-4-12B-it-oQ4e-mtp",
        "Qwen3.5-9B-MLX-4bit",
    ]


def test_manual_search_and_rag_chat(monkeypatch, tmp_path: Path) -> None:
    db_path = tmp_path / "manual_index.sqlite3"
    notes_path = tmp_path / "workshop_notes.md"
    _create_sample_db(db_path)
    monkeypatch.setattr(backend_app, "DEFAULT_DB_PATH", db_path)
    monkeypatch.setattr(backend_app, "DEFAULT_NOTES_PATH", notes_path)

    hits = search_manual("oil drain plug torque", db_path=db_path, use_semantic=False)
    assert hits and hits[0]["bentley_page"] == "020-10"

    captured: Dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": "25 Nm (18 ft-lb)."}}
                ]
            },
        )

    monkeypatch.setattr(
        backend_app, "_create_http_client", lambda timeout=10.0: _make_mock_client(handler)
    )
    client = TestClient(backend_app.app)

    status_resp = client.get("/api/manual/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["indexed"] is True

    search_resp = client.get("/api/manual/search", params={"q": "cylinder head bolt"})
    assert search_resp.status_code == 200
    assert search_resp.json()["results"][0]["bentley_page"] == "113-7"

    chat_resp = client.post(
        "/api/chat",
        json={
            "model": "gemma-4-12B-it-oQ4e-mtp",
            "system_prompt": "You are a car workshop assistant.",
            "messages": [{"role": "user", "content": "oil drain plug torque"}],
            "stream": False,
            "use_manual": True,
        },
    )
    assert chat_resp.status_code == 200
    assert "020-10" in captured["payload"]["messages"][0]["content"]
    assert "GARAGE SHOP NOTES" in captured["payload"]["messages"][0]["content"]
    assert chat_resp.json()["sources"][0]["bentley_page"] == "020-10"

    notes_resp = client.put("/api/notes", json={"content": "- Always check E-Torx socket size."})
    assert notes_resp.status_code == 200
    assert "E-Torx" in client.get("/api/notes").json()["content"]


def test_chat_streaming_sse_emits_sources(monkeypatch, tmp_path: Path) -> None:
    db_path = tmp_path / "manual_index.sqlite3"
    notes_path = tmp_path / "workshop_notes.md"
    _create_sample_db(db_path)
    monkeypatch.setattr(backend_app, "DEFAULT_DB_PATH", db_path)
    monkeypatch.setattr(backend_app, "DEFAULT_NOTES_PATH", notes_path)

    sse_payload = (
        b'data: {"choices":[{"delta":{"content":"25 Nm"}}]}\n\n'
        b"data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_payload,
        )

    monkeypatch.setattr(
        backend_app, "_create_http_client", lambda timeout=10.0: _make_mock_client(handler)
    )
    client = TestClient(backend_app.app)
    with client.stream(
        "POST",
        "/api/chat",
        json={
            "messages": [{"role": "user", "content": "oil drain plug torque"}],
            "stream": True,
            "use_manual": True,
        },
    ) as resp:
        assert resp.status_code == 200
        text = "".join(resp.iter_text())
        assert '"sources"' in text
        assert "020-10" in text
        assert "25 Nm" in text
        assert "[DONE]" in text
