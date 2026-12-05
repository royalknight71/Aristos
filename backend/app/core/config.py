from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE_PATH = BACKEND_ROOT / "data" / "aristos.db"


class Settings(BaseSettings):
    """Environment-based settings for the API process."""

    app_name: str = "Aristos API"
    qdrant_url: str = "http://localhost:6333"
    database_path: Path = DEFAULT_DATABASE_PATH

    upload_dir: Path = BACKEND_ROOT / "data" / "uploads"
    max_upload_bytes: int = 20 * 1024 * 1024
    pdf_max_pages: int = 300
    pdf_extraction_timeout_seconds: int = 60
    max_normalized_text_bytes: int = 1 * 1024 * 1024
    max_normalized_text_tokens: int = 100_000

    # Tokenization and chunking settings
    tokenizer_encoding: str = "cl100k_base"
    chunk_size_tokens: int = 700
    chunk_overlap_tokens: int = 100

    # Embedding and vector store settings (defaults can be overridden via env vars)
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    qdrant_collection: str = "aristos_chunks"
    openai_timeout_seconds: float = 30.0
    openai_max_retries: int = 2
    openai_embedding_batch_size: int = 64
    embedding_budget_seconds: float = 120.0

    @field_validator("tokenizer_encoding", mode="before", check_fields=False)
    @classmethod
    def set_default_tokenizer_encoding(cls, v: str | None) -> str:
        return v or "cl100k_base"

    @field_validator("embedding_model", mode="before", check_fields=False)
    @classmethod
    def set_default_embedding_model(cls, v: str | None) -> str:
        return v or "text-embedding-3-small"

    @field_validator("embedding_dim", mode="before", check_fields=False)
    @classmethod
    def set_default_embedding_dim(cls, v: int | str | None) -> int:
        if v is None or v == "":
            return 1536
        parsed = int(v)
        if parsed <= 0:
            raise ValueError("embedding_dim must be positive")
        return parsed

    @field_validator("qdrant_collection", mode="before", check_fields=False)
    @classmethod
    def set_default_collection(cls, v: str | None) -> str:
        return v or "aristos_chunks"

    @field_validator("chunk_size_tokens")
    @classmethod
    def validate_chunk_size_tokens(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("chunk_size_tokens must be positive")
        return v

    @field_validator("chunk_overlap_tokens")
    @classmethod
    def validate_chunk_overlap_tokens(cls, v: int, info) -> int:
        if v < 0:
            raise ValueError("chunk_overlap_tokens cannot be negative")
        chunk_size = info.data.get("chunk_size_tokens")
        if chunk_size is not None and v >= chunk_size:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens")
        return v

    @field_validator("max_normalized_text_tokens", "openai_embedding_batch_size")
    @classmethod
    def validate_positive_ints(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("Value must be positive")
        return v

    @field_validator("openai_timeout_seconds", "embedding_budget_seconds")
    @classmethod
    def validate_positive_floats(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Timeout and budget values must be positive")
        return v

    @field_validator("openai_max_retries")
    @classmethod
    def validate_non_negative_retries(cls, v: int) -> int:
        if v < 0:
            raise ValueError("openai_max_retries cannot be negative")
        return v

    model_config = SettingsConfigDict(
        env_prefix="ARISTOS_",
        case_sensitive=False,
    )

    @field_validator("database_path", mode="before")
    @classmethod
    def resolve_database_path(cls, value: str | Path) -> Path:
        path = Path(value)
        if not path.is_absolute():
            return BACKEND_ROOT / path
        return path

    @field_validator("upload_dir", mode="before")
    @classmethod
    def resolve_upload_dir(cls, value: str | Path) -> Path:
        path = Path(value)
        if not path.is_absolute():
            return BACKEND_ROOT / path
        return path


@lru_cache
def get_settings() -> Settings:
    return Settings()
