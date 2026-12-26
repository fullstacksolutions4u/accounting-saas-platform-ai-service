"""Settings, read from the environment (and `.env` in development)."""

import re
from functools import lru_cache
from typing import Literal

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["ollama", "openai"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", env_ignore_empty=True, extra="ignore")

    app_env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"

    # Shared secret the InstaAccounting API sends in X-Service-Token. Required in production.
    service_token: SecretStr | None = None

    # Models. "openai" uses the OpenAI API; "ollama" runs an open-source model on your own server.
    # Each feature can use its own provider; ASSISTANT_PROVIDER and CATEGORIZE_PROVIDER fall back to LLM_PROVIDER.
    llm_provider: Provider = "openai"
    assistant_provider: Provider | None = None
    categorize_provider: Provider | None = None
    embedding_provider: Provider = "openai"
    temperature: float = 0.1

    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "qwen2.5:3b"
    ollama_embedding_model: str = "nomic-embed-text"

    openai_api_key: SecretStr | None = None
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # Vector database. With QDRANT_URL set it uses that server; otherwise an embedded store in QDRANT_PATH
    # (":memory:" keeps it in memory, for tests).
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_path: str = "./data/qdrant"
    qdrant_collection: str = "quickfinance_docs"

    # Retrieval
    chunk_size: int = 1000
    chunk_overlap: int = 150
    retrieval_k: int = 4
    min_relevance: float = 0.3  # cosine similarity below this does not count as a match
    max_query_rewrites: int = 1
    history_messages: int = 12  # earlier messages of a conversation sent to the model

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        if self.app_env == "production" and not self.service_token:
            raise ValueError("SERVICE_TOKEN is required in production")
        if "openai" in self.providers_in_use and not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when a provider is 'openai'")
        return self

    @property
    def assistant(self) -> Provider:
        return self.assistant_provider or self.llm_provider

    @property
    def categorizer(self) -> Provider:
        return self.categorize_provider or self.llm_provider

    @property
    def providers_in_use(self) -> set[Provider]:
        return {self.assistant, self.categorizer, self.embedding_provider}

    def chat_model_for(self, provider: Provider) -> str:
        return self.ollama_chat_model if provider == "ollama" else self.openai_chat_model

    @property
    def embedding_model(self) -> str:
        return self.ollama_embedding_model if self.embedding_provider == "ollama" else self.openai_embedding_model

    @property
    def collection_name(self) -> str:
        """One collection per embedding model: vectors from different models cannot be mixed."""
        model = re.sub(r"[^a-z0-9]+", "_", f"{self.embedding_provider}_{self.embedding_model}".lower()).strip("_")
        return f"{self.qdrant_collection}__{model}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
