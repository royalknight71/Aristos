from functools import lru_cache
from pathlib import Path

from pydantic import field_validator, model_validator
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
    embedding_provider: str = "gemini"
    embedding_model: str = "gemini-embedding-2"
    embedding_dim: int = 1536
    qdrant_collection: str = "aristos_chunks_gemini_v2"
    gemini_timeout_seconds: float = 30.0
    gemini_max_retries: int = 2
    gemini_embedding_batch_size: int = 16
    embedding_budget_seconds: float = 120.0

    # Retrieval settings
    retrieval_default_top_k: int = 5
    retrieval_min_top_k: int = 1
    retrieval_max_top_k: int = 10
    retrieval_max_question_length: int = 2000

    @field_validator("tokenizer_encoding", mode="before", check_fields=False)
    @classmethod
    def set_default_tokenizer_encoding(cls, v: str | None) -> str:
        return v or "cl100k_base"

    @field_validator("embedding_provider", mode="before", check_fields=False)
    @classmethod
    def set_default_embedding_provider(cls, v: str | None) -> str:
        return v or "gemini"

    @field_validator("embedding_model", mode="before", check_fields=False)
    @classmethod
    def set_default_embedding_model(cls, v: str | None) -> str:
        return v or "gemini-embedding-2"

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
        return v or "aristos_chunks_gemini_v2"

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

    @field_validator(
        "max_normalized_text_tokens",
        "gemini_embedding_batch_size",
        "retrieval_default_top_k",
        "retrieval_min_top_k",
        "retrieval_max_top_k",
        "retrieval_max_question_length",
    )
    @classmethod
    def validate_positive_ints(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("Value must be positive")
        return v

    @model_validator(mode="after")
    def validate_retrieval_top_k_bounds(self) -> Settings:
        if self.retrieval_min_top_k > self.retrieval_max_top_k:
            raise ValueError("retrieval_min_top_k cannot exceed retrieval_max_top_k")
        if not (self.retrieval_min_top_k <= self.retrieval_default_top_k <= self.retrieval_max_top_k):
            raise ValueError(
                "retrieval_default_top_k must lie within [retrieval_min_top_k, retrieval_max_top_k]"
            )
        return self

    @field_validator("gemini_timeout_seconds", "embedding_budget_seconds")
    @classmethod
    def validate_positive_floats(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Timeout and budget values must be positive")
        return v

    @field_validator("gemini_max_retries")
    @classmethod
    def validate_non_negative_retries(cls, v: int) -> int:
        if v < 0:
            raise ValueError("gemini_max_retries cannot be negative")
        return v

    @property
    def embedding_identity(self) -> str:
        """Versioned provider/model/dimension identity for vector and SQLite isolation."""
        return f"{self.embedding_provider}:{self.embedding_model}:{self.embedding_dim}"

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
