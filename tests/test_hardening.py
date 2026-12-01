"""API hardening: auth, rate limits, body/question limits, timeouts."""

import time
import uuid

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.config import settings
from app.main import ConfigError, app
from app.rag import RAGEngine
from app.security import APIKeyAuth, RateLimiter, caller_id, retry_after_header


def sid() -> str:
    return uuid.uuid4().hex


@pytest.fixture
def anon(client):
    """The shared client's app, but a second client that sends no API key."""
    return TestClient(app)


# --- auth -----------------------------------------------------------------


@pytest.mark.parametrize(
    "method,path,kwargs",
    [
        ("post", "/chat", {"json": {"question": "hi", "session_id": "s"}}),
        ("post", "/clear", {"params": {"session_id": "s"}}),
        ("post", "/reset", {"params": {"session_id": "s"}}),
        ("get", "/health", {"params": {"session_id": "s"}}),
    ],
)
@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_endpoints_require_api_key(anon, method, path, kwargs, headers):
    r = getattr(anon, method)(path, headers=headers, **kwargs)
    assert r.status_code == 401
    assert r.headers["WWW-Authenticate"] == "X-API-Key"


def test_upload_rejected_before_body_is_read(anon):
    r = anon.post(
        "/upload",
        params={"session_id": "s"},
        files=[("files", ("a.pdf", b"%PDF-1.4" + b"x" * 1000, "application/pdf"))],
    )
    assert r.status_code == 401


def test_plain_health_is_open(anon):
    r = anon.get("/health")
    assert r.status_code == 200
    assert r.json()["docs_ingested"] == []


def test_cors_preflight_on_upload_not_blocked(anon):
    r = anon.options(
        "/upload",
        headers={"Origin": "https://example.com", "Access-Control-Request-Method": "POST"},
    )
    assert r.status_code == 200


def test_startup_refuses_without_keys(monkeypatch):
    monkeypatch.setattr(main, "auth", APIKeyAuth([]))
    monkeypatch.setattr(settings, "allow_anonymous", False)
    with pytest.raises(ConfigError):
        with TestClient(app):
            pass


def test_anonymous_mode(monkeypatch, client, llm_calls):
    monkeypatch.setattr(main, "auth", APIKeyAuth([]))
    monkeypatch.setattr(settings, "allow_anonymous", True)
    r = TestClient(app).post("/chat", json={"question": "hi", "session_id": sid()})
    assert r.status_code == 200


# --- rate limiting --------------------------------------------------------


def test_rate_limit_429_with_retry_after(monkeypatch, client, llm_calls):
    monkeypatch.setattr(main, "limiter", RateLimiter(2))
    body = {"question": "hi", "session_id": sid()}
    assert client.post("/chat", json=body).status_code == 200
    assert client.post("/chat", json=body).status_code == 200
    r = client.post("/chat", json=body)
    assert r.status_code == 429
    assert int(r.headers["Retry-After"]) >= 1


def test_rate_limit_is_per_key(monkeypatch, client, llm_calls):
    monkeypatch.setattr(main, "auth", APIKeyAuth(["a", "b"]))
    monkeypatch.setattr(main, "limiter", RateLimiter(1))
    body = {"question": "hi", "session_id": sid()}
    assert client.post("/chat", json=body, headers={"X-API-Key": "a"}).status_code == 200
    assert client.post("/chat", json=body, headers={"X-API-Key": "a"}).status_code == 429
    assert client.post("/chat", json=body, headers={"X-API-Key": "b"}).status_code == 200


def test_rate_limiter_refills():
    t = [0.0]
    rl = RateLimiter(60, clock=lambda: t[0])
    for _ in range(60):
        assert rl.acquire("k") == 0.0
    assert rl.acquire("k") == pytest.approx(1.0)
    t[0] += 1.0
    assert rl.acquire("k") == 0.0


def test_rate_limiter_bounds_memory():
    t = [0.0]
    rl = RateLimiter(5, clock=lambda: t[0], max_tracked=10)
    for i in range(100):
        rl.acquire(f"c{i}")
        t[0] += 0.001
    assert len(rl._buckets) <= 10


def test_helpers():
    assert caller_id("secret", "1.2.3.4").startswith("key:")
    assert "secret" not in caller_id("secret", None)
    assert caller_id(None, "1.2.3.4") == "ip:1.2.3.4"
    assert retry_after_header(0.1) == "1"
    auth = APIKeyAuth(["x", ""])
    assert auth.check("x") and not auth.check("y") and not auth.check(None)


# --- size limits ----------------------------------------------------------


def test_question_length_limit(monkeypatch, client, llm_calls):
    monkeypatch.setattr(settings, "max_question_chars", 10)
    s = sid()
    assert client.post("/chat", json={"question": "x" * 10, "session_id": s}).status_code == 200
    r = client.post("/chat", json={"question": "x" * 11, "session_id": s})
    assert r.status_code == 422
    assert "10 characters" in r.json()["detail"]


def test_json_body_limit(client):
    big = {"question": "x" * 4000, "session_id": "s", "pad": "y" * 20_000}
    assert client.post("/chat", json=big).status_code == 413


def test_chunked_body_limit(client):
    def chunks():
        yield b'{"question": "'
        yield b"x" * 20_000
        yield b'", "session_id": "s"}'

    r = client.post("/chat", content=chunks(), headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def test_upload_allows_larger_body_than_json(client, pdf_bytes):
    pdf = pdf_bytes(["The repo rate is 6.50 percent."])
    assert len(pdf) > 0
    r = client.post(
        "/upload",
        params={"session_id": sid()},
        files=[("files", ("a.pdf", pdf + b"\n%" + b"0" * 20_000, "application/pdf"))],
    )
    assert r.status_code == 200, r.text


# --- timeouts -------------------------------------------------------------


def test_chat_timeout_returns_504(monkeypatch, client):
    monkeypatch.setattr(settings, "request_timeout_s", 0.05)

    def slow_answer(self, question, session_id):
        time.sleep(0.5)

    monkeypatch.setattr(RAGEngine, "answer", slow_answer)
    r = client.post("/chat", json={"question": "hi", "session_id": sid()})
    assert r.status_code == 504
