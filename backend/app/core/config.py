import math
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE_PATH = BACKEND_ROOT / "data" / "aristos.db"
VALID_GENERATION_THINKING_LEVELS = frozenset({"minimal", "low", "medium", "high"})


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

    # Grounded generation settings (Day 5)
    generation_model: str = "gemini-3.5-flash-lite"
    generation_max_context_tokens: int = 6000
    generation_max_output_tokens: int = 1600
    generation_timeout_seconds: float = 30.0
    generation_budget_seconds: float = 60.0
    generation_max_retries: int = 1
    generation_temperature: float = 0.1
    generation_thinking_level: str = "low"

    # Explicit Agent Mode settings (Phase 3B; disabled by default)
    agent_mode: bool = False
    agent_approval_default_ttl_seconds: int = 300
    agent_approval_max_ttl_seconds: int = 3600
    agent_approval_max_uses_limit: int = 10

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

    @field_validator("generation_model", mode="before", check_fields=False)
    @classmethod
    def set_default_generation_model(cls, v: str | None) -> str:
        if isinstance(v, str):
            cleaned = v.strip()
            return cleaned or "gemini-3.5-flash-lite"
        return v or "gemini-3.5-flash-lite"

    @field_validator("generation_thinking_level", mode="before", check_fields=False)
    @classmethod
    def validate_generation_thinking_level(cls, v: str | None) -> str:
        if v is None:
            return "low"
        if not isinstance(v, str):
            raise TypeError("generation_thinking_level must be a string")
        cleaned = v.strip().lower()
        if not cleaned:
            return "low"
        if cleaned not in VALID_GENERATION_THINKING_LEVELS:
            raise ValueError(
                "generation_thinking_level must be one of: minimal, low, medium, high"
            )
        return cleaned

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
        "generation_max_context_tokens",
        "generation_max_output_tokens",
        "agent_approval_default_ttl_seconds",
        "agent_approval_max_ttl_seconds",
        "agent_approval_max_uses_limit",
    )
    @classmethod
    def validate_positive_ints(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("Value must be positive")
        return v

    @model_validator(mode="after")
    def validate_approval_ttl_bounds(self) -> Settings:
        if self.agent_approval_default_ttl_seconds > self.agent_approval_max_ttl_seconds:
            raise ValueError(
                "agent_approval_default_ttl_seconds cannot exceed agent_approval_max_ttl_seconds"
            )
        return self

    @model_validator(mode="after")
    def validate_retrieval_top_k_bounds(self) -> Settings:
        if self.retrieval_min_top_k > self.retrieval_max_top_k:
            raise ValueError("retrieval_min_top_k cannot exceed retrieval_max_top_k")
        if not (self.retrieval_min_top_k <= self.retrieval_default_top_k <= self.retrieval_max_top_k):
            raise ValueError(
                "retrieval_default_top_k must lie within [retrieval_min_top_k, retrieval_max_top_k]"
            )
        return self

    @field_validator(
        "gemini_timeout_seconds",
        "embedding_budget_seconds",
        "generation_timeout_seconds",
        "generation_budget_seconds",
    )
    @classmethod
    def validate_positive_floats(cls, v: float) -> float:
        if not math.isfinite(v) or v <= 0:
            raise ValueError("Timeout and budget values must be positive finite numbers")
        return v

    @field_validator("generation_temperature")
    @classmethod
    def validate_generation_temperature(cls, v: float) -> float:
        if not math.isfinite(v) or not (0.0 <= v <= 2.0):
            raise ValueError("generation_temperature must be between 0.0 and 2.0")
        return v

    @field_validator("gemini_max_retries", "generation_max_retries")
    @classmethod
    def validate_non_negative_retries(cls, v: int) -> int:
        if v < 0:
            raise ValueError("Retry counts cannot be negative")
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
