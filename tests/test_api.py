"""End-to-end API tests: upload -> chat -> clear -> reset, with session isolation."""

import uuid

import pytest

from app.rag import NO_DOCS_MESSAGE

RBI = "The Reserve Bank of India kept the repo rate unchanged at 6.50 percent in its policy review."
WEATHER = "Mumbai receives heavy monsoon rainfall between June and September every year."


def sid() -> str:
    return uuid.uuid4().hex


def upload(client, session_id, data, name="doc.pdf"):
    return client.post(
        "/upload",
        params={"session_id": session_id},
        files=[("files", (name, data, "application/pdf"))],
    )


def test_health_without_session(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["model_ready"] is True
    assert body["embed_model"] == "hash"
    assert body["chunks_indexed"] == 0


def test_upload_then_chat_returns_cited_answer(client, pdf_bytes, llm_calls):
    s = sid()
    r = upload(client, s, pdf_bytes([RBI, WEATHER]), "rbi.pdf")
    assert r.status_code == 200, r.text
    assert r.json()["pages"] == 2
    assert r.json()["chunks"] >= 2

    health = client.get("/health", params={"session_id": s}).json()
    assert health["docs_ingested"] == ["rbi.pdf"]

    r = client.post("/chat", json={"question": "What is the repo rate?", "session_id": s})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "6.50%" in body["answer"]
    assert len(body["citations"]) == 1
    assert body["citations"][0]["filename"] == "rbi.pdf"
    assert len(llm_calls) == 1
    assert "repo rate" in llm_calls[0][-1]["content"]


def test_chat_without_documents(client, llm_calls):
    r = client.post("/chat", json={"question": "anything?", "session_id": sid()})
    assert r.status_code == 200
    assert r.json()["answer"] == NO_DOCS_MESSAGE
    assert llm_calls == []


def test_empty_question_is_answered_without_llm(client, pdf_bytes, llm_calls):
    s = sid()
    upload(client, s, pdf_bytes([RBI]))
    r = client.post("/chat", json={"question": "   ", "session_id": s})
    assert r.status_code == 200
    assert r.json()["citations"] == []
    assert llm_calls == []


def test_sessions_cannot_see_each_others_documents(client, pdf_bytes, llm_calls):
    a, b = sid(), sid()
    upload(client, a, pdf_bytes([RBI]), "shared-name.pdf")
    upload(client, b, pdf_bytes([WEATHER]), "shared-name.pdf")

    # Same filename in two sessions must not overwrite each other.
    assert client.get("/health", params={"session_id": a}).json()["chunks_indexed"] == 1
    assert client.get("/health", params={"session_id": b}).json()["chunks_indexed"] == 1

    client.post("/chat", json={"question": "repo rate?", "session_id": b})
    context = llm_calls[-1][-1]["content"]
    assert "monsoon" in context
    assert "Reserve Bank" not in context


def test_reset_only_deletes_own_session(client, pdf_bytes):
    a, b = sid(), sid()
    upload(client, a, pdf_bytes([RBI]), "a.pdf")
    upload(client, b, pdf_bytes([WEATHER]), "b.pdf")

    r = client.post("/reset", params={"session_id": a})
    assert r.status_code == 200
    assert "Removed 1 chunks" in r.json()["message"]

    assert client.get("/health", params={"session_id": a}).json()["chunks_indexed"] == 0
    assert client.get("/health", params={"session_id": b}).json()["docs_ingested"] == ["b.pdf"]


def test_reset_requires_session_id(client, pdf_bytes):
    s = sid()
    upload(client, s, pdf_bytes([RBI]))
    assert client.post("/reset").status_code == 422
    assert client.post("/reset", params={"session_id": ""}).status_code == 422
    assert client.get("/health", params={"session_id": s}).json()["chunks_indexed"] == 1


def test_reupload_replaces_previous_chunks(client, pdf_bytes):
    s = sid()
    upload(client, s, pdf_bytes([RBI, WEATHER, RBI]), "doc.pdf")
    assert client.get("/health", params={"session_id": s}).json()["chunks_indexed"] == 3
    upload(client, s, pdf_bytes([RBI]), "doc.pdf")
    assert client.get("/health", params={"session_id": s}).json()["chunks_indexed"] == 1


def test_upload_invalidates_cached_answers(client, pdf_bytes, llm_calls):
    s = sid()
    upload(client, s, pdf_bytes([RBI]))
    q = {"question": "What is the repo rate?", "session_id": s}
    client.post("/chat", json=q)
    client.post("/chat", json=q)
    assert len(llm_calls) == 1  # second answer served from cache

    upload(client, s, pdf_bytes([WEATHER]), "more.pdf")
    client.post("/chat", json=q)
    assert len(llm_calls) == 2


def test_clear_drops_history(client, pdf_bytes, llm_calls):
    s = sid()
    upload(client, s, pdf_bytes([RBI]))
    client.post("/chat", json={"question": "first question", "session_id": s})
    client.post("/chat", json={"question": "second question", "session_id": s})
    assert any("Previous conversation" in m["content"] for m in llm_calls[-1])

    assert client.post("/clear", params={"session_id": s}).status_code == 200
    client.post("/chat", json={"question": "third question", "session_id": s})
    assert not any("Previous conversation" in m["content"] for m in llm_calls[-1])


@pytest.mark.parametrize(
    "name,data,detail",
    [
        ("notes.txt", b"hello", "is not a PDF"),
        ("fake.pdf", b"not really a pdf", "not a valid PDF"),
    ],
)
def test_upload_rejects_non_pdfs(client, name, data, detail):
    r = upload(client, sid(), data, name)
    assert r.status_code == 422
    assert detail in r.json()["detail"]


def test_upload_rejects_too_many_files(client, pdf_bytes):
    pdf = pdf_bytes([RBI])
    files = [("files", (f"{i}.pdf", pdf, "application/pdf")) for i in range(6)]
    r = client.post("/upload", params={"session_id": sid()}, files=files)
    assert r.status_code == 422


def test_upload_rejects_oversized_file(client, pdf_bytes, monkeypatch):
    monkeypatch.setattr("app.main.settings.max_upload_mb", 0)
    r = upload(client, sid(), pdf_bytes([RBI]))
    assert r.status_code == 422
    assert "exceeds" in r.json()["detail"]


@pytest.mark.parametrize("bad", ["", "../etc", "a b", "x" * 200])
def test_invalid_session_ids_rejected(client, bad):
    assert client.post("/chat", json={"question": "hi", "session_id": bad}).status_code == 422


def test_llm_failure_returns_friendly_message(client, pdf_bytes, monkeypatch):
    from app.rag import LLM_UNAVAILABLE_MESSAGE, RAGEngine

    def boom(self, messages):
        raise RuntimeError("429")

    monkeypatch.setattr(RAGEngine, "_call_llm", boom)
    s = sid()
    upload(client, s, pdf_bytes([RBI]))
    r = client.post("/chat", json={"question": "repo rate?", "session_id": s})
    assert r.status_code == 200
    assert r.json()["answer"] == LLM_UNAVAILABLE_MESSAGE
