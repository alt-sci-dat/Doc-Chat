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

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
