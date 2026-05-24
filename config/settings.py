"""Application configuration using Pydantic BaseSettings.

Loads all settings from environment variables or .env file.
"""

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for SmartDocs AI.

    All values can be overridden via environment variables or .env file.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
    )

    # AWS / Bedrock
    BEDROCK_API_KEY: str = Field(..., description="AWS Bedrock API key")
    AWS_REGION: str = Field(default="us-east-1", description="AWS region")
    AWS_ACCESS_KEY_ID: str | None = Field(default=None, description="AWS access key ID")
    AWS_SECRET_ACCESS_KEY: str | None = Field(default=None, description="AWS secret access key")

    # Models
    LLM_MODEL_ID: str = Field(
        default="anthropic.claude-3-5-sonnet-20241022-v2:0",
        description="Primary LLM model ID on Bedrock",
    )
    FALLBACK_MODEL_ID: str = Field(
        default="amazon.titan-text-express-v1",
        description="Fallback LLM model ID",
    )
    EMBEDDING_MODEL_ID: str = Field(
        default="amazon.titan-embed-text-v2:0",
        description="Embedding model ID on Bedrock",
    )

    # ChromaDB
    CHROMA_PERSIST_DIR: str = Field(
        default="./chroma_db",
        description="Directory for ChromaDB persistent storage",
    )

    # Chunking
    CHUNK_SIZE: int = Field(
        default=512,
        ge=64,
        le=2048,
        description="Token size per chunk",
    )
    CHUNK_OVERLAP: int = Field(
        default=50,
        ge=0,
        description="Overlap between consecutive chunks",
    )

    # Retrieval
    TOP_K_RESULTS: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Number of chunks to retrieve per query",
    )

    # Generation
    LLM_TEMPERATURE: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="LLM sampling temperature",
    )
    MAX_TOKENS: int = Field(
        default=1024,
        ge=64,
        le=4096,
        description="Maximum tokens in LLM response",
    )

    # Logging
    LOG_LEVEL: str = Field(default="INFO", description="Python log level")

    # API Server
    API_HOST: str = Field(default="0.0.0.0", description="FastAPI host")
    API_PORT: int = Field(default=8000, ge=1024, le=65535, description="FastAPI port")

    @field_validator("LLM_TEMPERATURE")
    @classmethod
    def temperature_must_be_low_for_factual_qa(cls, v: float) -> float:
        """Enforce max temperature of 0.3 for factual Q&A accuracy."""
        if v > 0.3:
            raise ValueError(
                f"LLM_TEMPERATURE must be ≤ 0.3 for factual Q&A (got {v})"
            )
        return v

    @field_validator("CHUNK_OVERLAP")
    @classmethod
    def overlap_must_be_less_than_chunk_size(cls, v: int, info) -> int:
        """Ensure chunk overlap is always less than chunk size."""
        chunk_size = info.data.get("CHUNK_SIZE", 512)
        if v >= chunk_size:
            raise ValueError(
                f"CHUNK_OVERLAP ({v}) must be less than CHUNK_SIZE ({chunk_size})"
            )
        return v

    @field_validator("LOG_LEVEL")
    @classmethod
    def log_level_must_be_valid(cls, v: str) -> str:
        """Validate log level is a recognised Python logging level."""
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid:
            raise ValueError(f"LOG_LEVEL must be one of {valid}")
        return upper


# Singleton instance — import this everywhere
settings = Settings()
