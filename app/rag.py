import logging
import re
import threading
import time
from collections import OrderedDict
from typing import Any

from chromadb import Collection
from groq import Groq
from opentelemetry import trace
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import settings
from app.models import ChatResponse, Citation
from app.observability import METRICS, record_llm_usage

SYSTEM_PROMPT = (
    "You are DocChat, a precise document assistant. "
    "Answer the question using ONLY the provided context below. "
    "If the answer is NOT in the context, say EXACTLY: "
    '"I can\'t find this in the uploaded documents." '
    "Cite sources inline using [1], [2], etc. corresponding to each context chunk. "
    "Do NOT use any external knowledge or prior training data."
)


logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

NO_DOCS_MESSAGE = "No documents have been uploaded yet. Please upload a PDF first."
EMPTY_QUESTION_MESSAGE = "Please enter a question."
LLM_UNAVAILABLE_MESSAGE = (
    "The AI backend is temporarily unavailable (rate limit reached). "
    "Please try again later or check your GROQ_API_KEY quota."
)


class LRUCache:
    """Thread-safe LRU cache keyed by (session_id, question)."""

    def __init__(self, capacity: int = 100):
        self.cache: OrderedDict[tuple[str, str], Any] = OrderedDict()
        self.capacity = capacity
        self._lock = threading.Lock()

    def get(self, key: tuple[str, str]):
        with self._lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            return None

    def put(self, key: tuple[str, str], value) -> None:
        with self._lock:
            self.cache[key] = value
            self.cache.move_to_end(key)
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)

    def invalidate_session(self, session_id: str) -> None:
        with self._lock:
            for key in [k for k in self.cache if k[0] == session_id]:
                del self.cache[key]


class RateLimiter:
    """Spaces out LLM calls across all threads by at least ``min_interval`` seconds."""

    def __init__(self, min_interval: float = 2.0):
        self.min_interval = min_interval
        self.last_call = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            elapsed = time.monotonic() - self.last_call
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self.last_call = time.monotonic()


def build_context(chunks: list[dict]) -> str:
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk["metadata"]
        snippet = chunk["document"]
        lines.append(f"[{i}] ({meta['filename']}, page {meta['page_number']}): {snippet}")
    return "\n\n".join(lines)


def build_prompt(question: str, context: str, history: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if history:
        messages.append({
            "role": "system",
            "content": f"Previous conversation:\n{_format_history(history)}",
        })

    messages.append({"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"})
    return messages


def _format_history(history: list[dict]) -> str:
    lines = []
    for msg in history[-6:]:
        role = msg["role"].capitalize()
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def parse_citations(answer: str, chunks: list[dict]) -> tuple[str, list[Citation]]:
    citations = []
    refs = set(int(m) for m in re.findall(r"\[(\d+)\]", answer))

    for ref in refs:
        if 1 <= ref <= len(chunks):
            chunk = chunks[ref - 1]
            meta = chunk["metadata"]
            citations.append(Citation(
                chunk_id=meta["chunk_id"],
                filename=meta["filename"],
                page=meta["page_number"],
                snippet=chunk["document"][:200],
            ))

    return answer, citations


class RAGEngine:
    def __init__(self, collection: Collection, embedder: Any):
        self.collection = collection
        self.embedder = embedder
        self.client = Groq(api_key=settings.groq_api_key)
        self.sessions: dict[str, list[dict]] = {}
        self._sessions_lock = threading.Lock()
        self.cache = LRUCache(capacity=50)
        self.rate_limiter = RateLimiter(min_interval=2.0)

    def retrieve(self, query: str, session_id: str) -> list[dict]:
        """Return the top-k chunks for ``query``, only ever from ``session_id``'s documents."""
        if not session_id:
            raise ValueError("session_id is required")
        with tracer.start_as_current_span("rag.retrieve") as span:
            span.set_attribute("rag.top_k", settings.top_k)
            query_emb = self.embedder.encode(query).tolist()
            results = self.collection.query(
                query_embeddings=[query_emb],
                n_results=settings.top_k,
                where={"session_id": session_id},
            )
            span.set_attribute("rag.documents_retrieved", len(results["ids"][0]))
        ids = results["ids"][0]
        metadatas = (results["metadatas"] or [[]])[0]
        documents = (results["documents"] or [[]])[0]
        distances = (results["distances"] or [[]])[0]
        chunks = []
        for i in range(len(ids)):
            chunks.append({
                "id": ids[i],
                "metadata": metadatas[i],
                "document": documents[i],
                "distance": distances[i] if i < len(distances) else 0,
            })
        return chunks

    @retry(
        stop=stop_after_attempt(settings.max_retries),
        wait=wait_exponential(multiplier=2, min=2, max=8),
        reraise=True,
    )
    def _call_llm(self, messages: list[dict]) -> str:
        self.rate_limiter.wait()
        model = settings.llm_model
        with tracer.start_as_current_span("llm.groq") as span:
            span.set_attribute("gen_ai.system", "groq")
            span.set_attribute("gen_ai.request.model", model)
            start = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(
                    model=model,
                    messages=messages,  # type: ignore[arg-type]  # plain role/content dicts
                    temperature=0,
                    max_tokens=1024,
                )
            except Exception as exc:
                METRICS.llm_calls.labels("groq", model, "error").inc()
                span.record_exception(exc)
                span.set_status(trace.Status(trace.StatusCode.ERROR, str(exc)))
                raise
            finally:
                METRICS.llm_latency.labels("groq", model).observe(time.perf_counter() - start)
            METRICS.llm_calls.labels("groq", model, "success").inc()
            usage = resp.usage
            record_llm_usage(
                "groq",
                model,
                usage.prompt_tokens if usage else 0,
                usage.completion_tokens if usage else 0,
            )
            return resp.choices[0].message.content or ""

    def answer(self, question: str, session_id: str) -> ChatResponse:
        if not session_id:
            raise ValueError("session_id is required")
        question = question.strip()
        if not question:
            return ChatResponse(answer=EMPTY_QUESTION_MESSAGE, citations=[])

        cache_key = (session_id, question)
        cached = self.cache.get(cache_key)
        METRICS.cache_lookups.labels("hit" if cached is not None else "miss").inc()
        if cached is not None:
            return cached

        chunks = self.retrieve(question, session_id)
        if not chunks:
            return ChatResponse(answer=NO_DOCS_MESSAGE, citations=[])

        with self._sessions_lock:
            history = list(self.sessions.get(session_id, []))
        messages = build_prompt(question, build_context(chunks), history)

        try:
            answer_text = self._call_llm(messages)
        except Exception:
            logger.exception("LLM call failed for session %s", session_id)
            METRICS.llm_unavailable.inc()
            return ChatResponse(answer=LLM_UNAVAILABLE_MESSAGE, citations=[])

        answer_text, citations = parse_citations(answer_text, chunks)

        with self._sessions_lock:
            turns = self.sessions.setdefault(session_id, [])
            turns.append({"role": "user", "content": question})
            turns.append({"role": "assistant", "content": answer_text})
            self.sessions[session_id] = turns[-12:]

        response = ChatResponse(answer=answer_text, citations=citations)
        self.cache.put(cache_key, response)
        return response

    def clear_session(self, session_id: str) -> None:
        """Forget the conversation history (documents stay indexed)."""
        with self._sessions_lock:
            self.sessions.pop(session_id, None)
        self.cache.invalidate_session(session_id)

    def invalidate_cache(self, session_id: str) -> None:
        """Drop cached answers after this session's documents change."""
        self.cache.invalidate_session(session_id)

    def get_indexed_docs(self, session_id: str) -> list[str]:
        if not session_id:
            return []
        metas = self.collection.get(where={"session_id": session_id}, include=["metadatas"])["metadatas"] or []
        return sorted({str(m["filename"]) for m in metas if m})

    def get_chunk_count(self, session_id: str) -> int:
        if not session_id:
            return 0
        return len(self.collection.get(where={"session_id": session_id}, include=[])["ids"])

    def delete_session_documents(self, session_id: str) -> int:
        """Delete every chunk owned by ``session_id`` and its history. Returns the chunk count removed."""
        if not session_id:
            raise ValueError("session_id is required")
        ids = self.collection.get(where={"session_id": session_id}, include=[])["ids"]
        if ids:
            self.collection.delete(ids=ids)
        self.clear_session(session_id)
        return len(ids)
