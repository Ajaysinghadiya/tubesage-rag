"""Application settings loaded from environment / .env."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_embedding_model: str = Field(
        default="text-embedding-3-small", alias="OPENAI_EMBEDDING_MODEL"
    )
    openai_chat_model: str = Field(default="gpt-4o-mini", alias="OPENAI_CHAT_MODEL")
    openai_base_url: str | None = Field(default=None, alias="OPENAI_BASE_URL")

    database_url: str = Field(
        default="postgresql://tubesage:tubesage@localhost:5432/tubesage",
        alias="DATABASE_URL",
    )

    chunk_strategy: str = Field(default="fixed", alias="CHUNK_STRATEGY")
    retrieval_mode: str = Field(default="hybrid", alias="RETRIEVAL_MODE")
    enable_rerank: bool = Field(default=True, alias="ENABLE_RERANK")
    top_k: int = Field(default=8, alias="TOP_K")
    rerank_top_k: int = Field(default=5, alias="RERANK_TOP_K")
    max_cost_usd_per_query: float = Field(default=0.05, alias="MAX_COST_USD_PER_QUERY")
    confidence_refuse_threshold: float = Field(default=0.35, alias="CONFIDENCE_REFUSE_THRESHOLD")

    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        alias="RERANKER_MODEL",
    )

    embedding_dims: int = 1536
    fixed_chunk_tokens: int = 500
    fixed_chunk_overlap_tokens: int = 75
    semantic_window_sentences: int = 6
    semantic_overlap_sentences: int = 1

    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    api_url: str = Field(default="http://localhost:8000", alias="API_URL")

    # Rough USD costs for ops metrics (OpenAI list prices, approximate)
    cost_per_1k_embed_tokens: float = 0.00002
    cost_per_1k_input_tokens: float = 0.00015
    cost_per_1k_output_tokens: float = 0.0006


@lru_cache
def get_settings() -> Settings:
    return Settings()
