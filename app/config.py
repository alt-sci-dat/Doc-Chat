from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    groq_api_key: str = ""
    chroma_path: str = "./chroma_db"
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 5
    max_retries: int = 3
    llm_model: str = "llama-3.3-70b-versatile"
    # Any sentence-transformers model name or local path. "hash" selects the
    # offline hashing embedder, which is only meant for tests and air-gapped dev.
    embed_model: str = "all-MiniLM-L6-v2"
    # Comma-separated list of allowed browser origins, or "*" for any.
    cors_origins: str = "*"
    max_upload_mb: int = 20
    max_files_per_upload: int = 5

    # --- API hardening (see README "Running in production") ---
    # Comma-separated keys accepted in the X-API-Key header. The API refuses to
    # start without keys unless ALLOW_ANONYMOUS=true (local development only).
    api_keys: str = ""
    allow_anonymous: bool = False
    # Token bucket per API key (per client IP when anonymous). 0 disables.
    rate_limit_per_minute: int = Field(30, ge=0)
    max_question_chars: int = Field(2000, gt=0, le=4096)
    # Body limit for JSON endpoints; /upload gets max_files * max_upload_mb + 1 MB.
    max_request_bytes: int = Field(16_384, gt=0)
    # Wall-clock budgets: one /chat (retrieval + LLM), and one /upload (parse + embed).
    request_timeout_s: float = Field(60.0, gt=0)
    upload_timeout_s: float = Field(300.0, gt=0)
    # Network timeout for a single Groq call (retries are handled by MAX_RETRIES).
    llm_timeout_s: float = Field(30.0, gt=0)

    # --- Production deployment (see docs/DEPLOYMENT.md) ---
    # With CHROMA_HOST set, documents live on a shared Chroma server instead of the
    # embedded store at CHROMA_PATH, so every replica (and the UI) sees the same data.
    chroma_host: str = ""
    chroma_port: int = Field(8000, gt=0)
    chroma_ssl: bool = False
    # Optional bearer token sent to the Chroma server (or an auth proxy in front of it).
    chroma_auth_token: str = ""
    # With REDIS_URL set (Redis or Valkey), rate limits, conversation history and the
    # answer cache are shared by all replicas. Without it they are per process.
    redis_url: str = ""
    # How long an idle session's history and cached answers are kept in Redis.
    session_ttl_s: int = Field(86_400, gt=0)
    # Minimum gap between LLM calls per process (Groq free-tier pacing). 0 disables.
    llm_min_interval_s: float = Field(2.0, ge=0)
    # "groq" for real traffic. "fake" returns a canned answer after FAKE_LLM_LATENCY_S;
    # it exists only for load tests.
    llm_provider: Literal["groq", "fake"] = "groq"
    fake_llm_latency_s: float = Field(0.0, ge=0)

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}

    @property
    def api_key_list(self) -> list[str]:
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]

    @property
    def max_upload_request_bytes(self) -> int:
        # Multipart framing adds a little per file; allow 1 MB of overhead.
        return self.max_files_per_upload * self.max_upload_mb * 1024 * 1024 + 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
