import json
from typing import Any, Dict

import httpx
from fastapi.testclient import TestClient

import app as backend_app


def _make_mock_client(handler) -> httpx.AsyncClient:
    """Create an httpx.AsyncClient backed by a MockTransport."""
    transport = httpx.MockTransport(handler)
    return httpx.AsyncClient(base_url="http://127.0.0.1:8000", transport=transport)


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


def test_chat_non_streaming_prepends_system_prompt(monkeypatch) -> None:
    captured: Dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": "Check battery voltage."}}
                ]
            },
        )

    monkeypatch.setattr(
        backend_app, "_create_http_client", lambda timeout=10.0: _make_mock_client(handler)
    )
    client = TestClient(backend_app.app)
    resp = client.post(
        "/api/chat",
        json={
            "model": "gemma-4-12B-it-oQ4e-mtp",
            "system_prompt": "You are a car workshop assistant.",
            "messages": [{"role": "user", "content": "Engine cranks slowly."}],
            "stream": False,
        },
    )
    assert resp.status_code == 200
    assert captured["payload"]["messages"] == [
        {"role": "system", "content": "You are a car workshop assistant."},
        {"role": "user", "content": "Engine cranks slowly."},
    ]
    assert resp.json()["choices"][0]["message"]["content"] == "Check battery voltage."


def test_chat_streaming_sse(monkeypatch) -> None:
    sse_payload = (
        b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":" mechanic"}}]}\n\n'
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
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        },
    ) as resp:
        assert resp.status_code == 200
        text = "".join(resp.iter_text())
        assert "Hello" in text
        assert "[DONE]" in text
