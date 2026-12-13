"""Test app with fake models and an in-memory vector store: no Ollama, OpenAI or Docker needed."""

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import BaseMessage
from pydantic import Field
from qdrant_client import QdrantClient

from app.config import Settings
from app.main import create_app
from app.services import Services

TOKEN = "test-token"
COMPANY = "11111111-1111-4111-8111-111111111111"
OTHER_COMPANY = "22222222-2222-4222-8222-222222222222"


class RecordingChat(FakeListChatModel):
    """Replies with `responses` in turn and records the messages each call received."""

    calls: list[list[BaseMessage]] = Field(default_factory=list)

    def _call(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> str:
        self.calls.append(messages)
        return super()._call(messages, *args, **kwargs)


def make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "_env_file": None,
        "app_env": "test",
        "service_token": TOKEN,
        "llm_provider": "ollama",
        "embedding_provider": "ollama",
        "qdrant_url": None,
        "qdrant_path": ":memory:",
        "min_relevance": 0.5,
    }
    return Settings(**{**base, **overrides})


@pytest.fixture
def make_client() -> Iterator:
    clients: list[TestClient] = []

    def build(
        responses: list[str] | None = None, llm: Any = None, categorize_llm: Any = None, **overrides: Any
    ) -> tuple[TestClient, Any]:
        settings = make_settings(**overrides)
        model = llm or RecordingChat(responses=responses or ["ok"])
        services = Services(
            settings=settings,
            assistant_llm=model,
            categorize_llm=categorize_llm or model,
            embeddings=DeterministicFakeEmbedding(size=64),
            client=QdrantClient(location=":memory:"),
        )
        client = TestClient(create_app(settings, services), headers={"X-Service-Token": TOKEN, "X-Company-Id": COMPANY})
        client.__enter__()
        clients.append(client)
        return client, model

    yield build
    for c in clients:
        c.__exit__(None, None, None)
