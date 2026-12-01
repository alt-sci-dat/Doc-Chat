from pydantic import BaseModel, Field

# Session ids are opaque client-generated tokens (the UI uses UUID4). Restricting
# the alphabet keeps them safe to embed in chunk ids and log lines.
SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,128}$"


class UploadResponse(BaseModel):
    filename: str
    pages: int
    chunks: int
    time_taken: float


class ChatRequest(BaseModel):
    question: str = Field(..., max_length=4096)
    session_id: str = Field(..., pattern=SESSION_ID_PATTERN)


class Citation(BaseModel):
    chunk_id: str
    filename: str
    page: int
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]


class HealthResponse(BaseModel):
    status: str = "ok"
    model_ready: bool = False
    embed_model: str
    chunks_indexed: int
    docs_ingested: list[str]


class StatusResponse(BaseModel):
    status: str = "ok"
    message: str = ""


class ErrorResponse(BaseModel):
    detail: str
