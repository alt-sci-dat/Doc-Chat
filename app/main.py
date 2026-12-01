"""DocChat HTTP API.

Endpoints are plain ``def`` functions: FastAPI runs them in its threadpool, so
PDF parsing, embedding and the Groq call never block the event loop.
"""

import logging
import os
import tempfile
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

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
from app.observability import METRICS, install_observability
from app.rag import RAGEngine

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.init()
    yield
    engine.cleanup()


app = FastAPI(title="DocChat", version="1.1.0", lifespan=lifespan)
install_observability(app)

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


def get_engine() -> RAGEngine:
    """Resolve the engine at request time (it is created in the lifespan hook)."""
    rag = engine.rag_engine
    if rag is None or not engine.model_ready.is_set():
        raise HTTPException(status_code=503, detail="Engine is still starting, retry shortly")
    return rag


SessionQuery = Query(..., pattern=SESSION_ID_PATTERN, description="Client session id")


@app.get("/health", response_model=HealthResponse)
def health(session_id: str | None = Query(None, pattern=SESSION_ID_PATTERN)):
    rag = engine.rag_engine
    docs = rag.get_indexed_docs(session_id) if rag and session_id else []
    count = rag.get_chunk_count(session_id) if rag and session_id else 0
    return HealthResponse(
        status="ok",
        model_ready=engine.model_ready.is_set(),
        embed_model=settings.embed_model,
        chunks_indexed=count,
        docs_ingested=docs,
    )


@app.post("/upload", response_model=UploadResponse, responses={422: {"model": ErrorResponse}})
def upload(
    files: list[UploadFile] = File(...),
    session_id: str = SessionQuery,
    rag: RAGEngine = Depends(get_engine),
):
    if not 1 <= len(files) <= settings.max_files_per_upload:
        raise HTTPException(
            status_code=422, detail=f"Upload between 1 and {settings.max_files_per_upload} PDFs"
        )

    max_bytes = settings.max_upload_mb * 1024 * 1024
    results = []
    for file in files:
        filename = os.path.basename(file.filename or "")
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=422, detail=f"{filename or 'file'} is not a PDF")

        contents = file.file.read(max_bytes + 1)
        if len(contents) > max_bytes:
            raise HTTPException(
                status_code=422, detail=f"{filename} exceeds {settings.max_upload_mb}MB limit"
            )
        if not contents.startswith(b"%PDF"):
            raise HTTPException(status_code=422, detail=f"{filename} is not a valid PDF")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(contents)
            tmp_path = tmp.name
        try:
            results.append(ingest_pdf(tmp_path, filename, rag.collection, rag.embedder, session_id))
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        except Exception as e:
            logger.exception("Failed to ingest %s", filename)
            raise HTTPException(status_code=422, detail=f"Could not read {filename}") from e
        finally:
            os.unlink(tmp_path)

    rag.invalidate_cache(session_id)
    METRICS.ingested_pages.inc(sum(r["pages"] for r in results))
    METRICS.ingested_chunks.inc(sum(r["chunks"] for r in results))
    logger.info(
        "Documents ingested",
        extra={"files": len(results), "pages": sum(r["pages"] for r in results), "chunks": sum(r["chunks"] for r in results)},
    )
    return UploadResponse(
        filename=", ".join(r["filename"] for r in results),
        pages=sum(r["pages"] for r in results),
        chunks=sum(r["chunks"] for r in results),
        time_taken=round(sum(r["time_taken"] for r in results), 2),
    )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, rag: RAGEngine = Depends(get_engine)):
    return rag.answer(req.question, req.session_id)


@app.post("/clear", response_model=StatusResponse)
def clear(session_id: str = SessionQuery, rag: RAGEngine = Depends(get_engine)):
    rag.clear_session(session_id)
    return StatusResponse(message=f"Conversation cleared for session {session_id}")


@app.post("/reset", response_model=StatusResponse)
def reset(session_id: str = SessionQuery, rag: RAGEngine = Depends(get_engine)):
    """Delete this session's documents and history. Other sessions are untouched."""
    removed = rag.delete_session_documents(session_id)
    return StatusResponse(message=f"Removed {removed} chunks for session {session_id}")
