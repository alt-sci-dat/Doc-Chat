"""DocChat HTTP API.

Endpoints are ``async``; the blocking work (PDF parsing, embedding, ChromaDB and
the Groq call) runs in the threadpool via ``run_in_threadpool`` under a
wall-clock timeout, so it never blocks the event loop.

Every endpoint except ``/health`` (without ``session_id``) needs an API key in
the ``X-API-Key`` header, and is rate limited per key.
"""

import asyncio
import logging
import os
import tempfile
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Security, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

import app.engine as engine
from app.config import settings
from app.ingest import ingest_pdf
from app.models import (
    SESSION_ID_PATTERN,
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    HealthResponse,
    StatusResponse,
    UploadResponse,
)
from app.rag import RAGEngine
from app.security import (
    API_KEY_HEADER,
    APIKeyAuth,
    BodySizeLimitMiddleware,
    EarlyAPIKeyMiddleware,
    build_rate_limiter,
    caller_id,
    retry_after_header,
)

logger = logging.getLogger(__name__)


class ConfigError(RuntimeError):
    """Raised at startup when the API would otherwise run in an unsafe configuration."""


auth = APIKeyAuth(settings.api_key_list)
limiter = build_rate_limiter(settings.rate_limit_per_minute, settings.redis_url)
# How long one readiness check may take before the replica is reported not ready.
READY_CHECK_TIMEOUT_S = 3.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not auth.enabled:
        if not settings.allow_anonymous:
            raise ConfigError(
                "No API keys configured. Set API_KEYS (comma-separated), or set "
                "ALLOW_ANONYMOUS=true for local development only."
            )
        logger.warning("ALLOW_ANONYMOUS=true: the API is open to unauthenticated callers")
    if settings.llm_provider == "fake":
        logger.warning("LLM_PROVIDER=fake: answers are synthetic. Use only for load tests.")
    await run_in_threadpool(engine.init)
    yield
    engine.cleanup()


app = FastAPI(title="DocChat", version="1.2.0", lifespan=lifespan)
# install_observability(app)  # reserved for the observability module
# Middleware added later wraps earlier ones, so CORS (added below) is outermost and
# its headers also reach the 401/413 responses these produce.
app.add_middleware(
    BodySizeLimitMiddleware,
    max_bytes=settings.max_request_bytes,
    path_limits={"/upload": settings.max_upload_request_bytes},
)
app.add_middleware(EarlyAPIKeyMiddleware, auth=auth, paths=["/upload"])

_origins = settings.cors_origin_list
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    # Browsers reject credentialed requests to a wildcard origin; only allow
    # credentials when explicit origins are configured.
    allow_credentials="*" not in _origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_api_key_header = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)


def authenticate(api_key: str | None = Security(_api_key_header)) -> str | None:
    """Rejects the request unless it carries a valid key (or anonymous mode is on)."""
    if auth.enabled:
        if not auth.check(api_key):
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid API key",
                headers={"WWW-Authenticate": API_KEY_HEADER},
            )
        return api_key
    if not settings.allow_anonymous:
        raise HTTPException(status_code=503, detail="API keys not configured")
    return None


def authorize(request: Request, api_key: str | None = Depends(authenticate)) -> str:
    """Authenticates, then charges one request to the caller's rate-limit bucket."""
    ident = caller_id(api_key, request.client.host if request.client else None)
    wait = limiter.acquire(ident)
    if wait > 0:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded",
            headers={"Retry-After": retry_after_header(wait)},
        )
    return ident


async def run_blocking(timeout_s: float, what: str, fn, *args):
    """Run blocking work in the threadpool, failing with 504 after ``timeout_s``.

    On timeout the thread finishes in the background; the Groq client's own
    timeout (LLM_TIMEOUT_S) bounds how long that can take.
    """
    try:
        return await asyncio.wait_for(run_in_threadpool(fn, *args), timeout=timeout_s)
    except TimeoutError:
        logger.warning("%s timed out after %.1fs", what, timeout_s)
        raise HTTPException(status_code=504, detail=f"Timed out while {what}") from None


def get_engine() -> RAGEngine:
    """Resolve the engine at request time (it is created in the lifespan hook)."""
    rag = engine.rag_engine
    if rag is None or not engine.model_ready.is_set():
        raise HTTPException(status_code=503, detail="Engine is still starting, retry shortly")
    return rag


SessionQuery = Query(..., pattern=SESSION_ID_PATTERN, description="Client session id")


def _session_stats(rag: RAGEngine | None, session_id: str | None) -> tuple[list[str], int]:
    if not rag or not session_id:
        return [], 0
    return rag.get_indexed_docs(session_id), rag.get_chunk_count(session_id)


@app.get("/health", response_model=HealthResponse)
async def health(
    session_id: str | None = Query(None, pattern=SESSION_ID_PATTERN),
    api_key: str | None = Security(_api_key_header),
):
    # Plain liveness is open for load-balancer probes; per-session details
    # (document names) need a valid key.
    if session_id:
        authenticate(api_key)
    docs, count = await run_in_threadpool(_session_stats, engine.rag_engine, session_id)
    return HealthResponse(
        status="ok",
        model_ready=engine.model_ready.is_set(),
        embed_model=settings.embed_model,
        chunks_indexed=count,
        docs_ingested=docs,
    )


def _redis_check() -> None:
    from app.state import redis_client

    if not redis_client(settings.redis_url).ping():
        raise RuntimeError("redis ping failed")


@app.get("/ready")
async def ready() -> JSONResponse:
    """Readiness: engine loaded and the vector store reachable, else 503.

    Redis/Valkey is a soft dependency: when it is down the replica stays ready
    (limits fall back to per-replica, history and cache degrade) and the check
    reads "degraded". Unauthenticated, for load balancers; details stay in the logs.
    """
    checks = {"vector_store": engine.check_vector_store}
    soft = set()
    if settings.redis_url:
        checks["redis"] = _redis_check
        soft.add("redis")
    results: dict[str, str] = {}
    if not engine.model_ready.is_set():
        results["engine"] = "starting"
    else:
        for name, check in checks.items():
            try:
                await asyncio.wait_for(run_in_threadpool(check), timeout=READY_CHECK_TIMEOUT_S)
                results[name] = "ok"
            except Exception as exc:  # noqa: BLE001 - any failure means not ready
                logger.warning("Readiness check %s failed: %s", name, exc)
                results[name] = "degraded" if name in soft else "failed"
    ok = all(v in ("ok", "degraded") for v in results.values())
    return JSONResponse(
        status_code=200 if ok else 503,
        content={"status": "ready" if ok else "not ready", "checks": results},
    )


@app.post("/upload", response_model=UploadResponse, responses={422: {"model": ErrorResponse}})
async def upload(
    files: list[UploadFile] = File(...),
    session_id: str = SessionQuery,
    _caller: str = Depends(authorize),
    rag: RAGEngine = Depends(get_engine),
):
    if not 1 <= len(files) <= settings.max_files_per_upload:
        raise HTTPException(
            status_code=422, detail=f"Upload between 1 and {settings.max_files_per_upload} PDFs"
        )

    max_bytes = settings.max_upload_mb * 1024 * 1024
    staged: list[tuple[str, str]] = []
    try:
        # Validate every file before ingesting any of them.
        for file in files:
            staged.append(await _stage_pdf(file, max_bytes))
    except BaseException:
        _remove_files(staged)
        raise
    # From here _ingest_all owns the temp files and deletes them, even if this
    # request times out while it is still running.
    results = await run_blocking(
        settings.upload_timeout_s, "processing the upload", _ingest_all, staged, session_id
    )

    rag.invalidate_cache(session_id)
    return UploadResponse(
        filename=", ".join(r["filename"] for r in results),
        pages=sum(r["pages"] for r in results),
        chunks=sum(r["chunks"] for r in results),
        time_taken=round(sum(r["time_taken"] for r in results), 2),
    )


async def _stage_pdf(file: UploadFile, max_bytes: int) -> tuple[str, str]:
    """Validate one uploaded PDF and write it to a temp file. Returns (filename, path)."""
    filename = os.path.basename(file.filename or "")
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail=f"{filename or 'file'} is not a PDF")
    contents = await file.read(max_bytes + 1)
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=422, detail=f"{filename} exceeds {settings.max_upload_mb}MB limit"
        )
    if not contents.startswith(b"%PDF"):
        raise HTTPException(status_code=422, detail=f"{filename} is not a valid PDF")

    def write() -> str:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(contents)
            return tmp.name

    return filename, await run_in_threadpool(write)


def _remove_files(staged: list[tuple[str, str]]) -> None:
    for _, tmp_path in staged:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass


def _ingest_all(staged: list[tuple[str, str]], session_id: str) -> list[dict]:
    results = []
    try:
        for filename, tmp_path in staged:
            try:
                results.append(
                    ingest_pdf(tmp_path, filename, engine.collection, engine.embedder, session_id)
                )
            except ValueError as e:
                raise HTTPException(status_code=422, detail=str(e)) from e
            except Exception as e:
                logger.exception("Failed to ingest %s", filename)
                raise HTTPException(status_code=422, detail=f"Could not read {filename}") from e
    finally:
        _remove_files(staged)
    return results


@app.post("/chat", response_model=ChatResponse, responses={422: {"model": ErrorResponse}})
async def chat(
    req: ChatRequest,
    _caller: str = Depends(authorize),
    rag: RAGEngine = Depends(get_engine),
):
    if len(req.question.strip()) > settings.max_question_chars:
        raise HTTPException(
            status_code=422, detail=f"question exceeds {settings.max_question_chars} characters"
        )
    return await run_blocking(
        settings.request_timeout_s, "generating an answer", rag.answer, req.question, req.session_id
    )


@app.post("/clear", response_model=StatusResponse)
async def clear(
    session_id: str = SessionQuery,
    _caller: str = Depends(authorize),
    rag: RAGEngine = Depends(get_engine),
):
    rag.clear_session(session_id)
    return StatusResponse(message=f"Conversation cleared for session {session_id}")


@app.post("/reset", response_model=StatusResponse)
async def reset(
    session_id: str = SessionQuery,
    _caller: str = Depends(authorize),
    rag: RAGEngine = Depends(get_engine),
):
    """Delete this session's documents and history. Other sessions are untouched."""
    removed = await run_blocking(
        settings.request_timeout_s, "deleting documents", rag.delete_session_documents, session_id
    )
    return StatusResponse(message=f"Removed {removed} chunks for session {session_id}")
