"""Wires models, the vector store and the assistant graph together, once per process."""

import threading
from dataclasses import dataclass, field

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from qdrant_client import QdrantClient

from app.assistant import build_assistant
from app.config import Provider, Settings
from app.llm import chat_model, embedding_model
from app.store import DocumentStore, qdrant_client


@dataclass
class Services:
    settings: Settings
    assistant_llm: BaseChatModel
    categorize_llm: BaseChatModel
    embeddings: Embeddings
    client: QdrantClient
    # Conversation memory. In-process: conversations are lost on restart and not shared between replicas.
    checkpointer: BaseCheckpointSaver = field(default_factory=InMemorySaver)
    _store: DocumentStore | None = field(default=None, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def __post_init__(self) -> None:
        s = self.settings
        self.assistant = build_assistant(
            self.assistant_llm,
            self.store,
            k=s.retrieval_k,
            min_relevance=s.min_relevance,
            max_rewrites=s.max_query_rewrites,
            history=s.history_messages,
            checkpointer=self.checkpointer,
        )

    def store(self) -> DocumentStore:
        """Opened on first use: creating the collection needs the embedding model to be reachable."""
        if self._store is None:
            with self._lock:
                if self._store is None:
                    s = self.settings
                    self._store = DocumentStore(
                        self.client,
                        self.embeddings,
                        s.collection_name,
                        s.chunk_size,
                        s.chunk_overlap,
                        server=bool(s.qdrant_url),
                    )
        return self._store


def build_services(settings: Settings) -> Services:
    models: dict[str, BaseChatModel] = {}  # one client per provider, shared by the features that use it

    def model(provider: Provider) -> BaseChatModel:
        if provider not in models:
            models[provider] = chat_model(settings, provider)
        return models[provider]

    return Services(
        settings=settings,
        assistant_llm=model(settings.assistant),
        categorize_llm=model(settings.categorizer),
        embeddings=embedding_model(settings),
        client=qdrant_client(settings),
    )
