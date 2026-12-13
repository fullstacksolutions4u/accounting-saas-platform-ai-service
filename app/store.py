"""Document index in Qdrant. Every chunk carries its company id, and every query filters on it."""

import uuid
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from app.config import Settings

# Payload keys as langchain-qdrant stores them: the metadata dict sits under "metadata".
COMPANY = "metadata.company_id"
SOURCE_TYPE = "metadata.source_type"
SOURCE_ID = "metadata.source_id"

_ID_NAMESPACE = uuid.UUID("5d0c3f5e-6b1a-4f43-9a55-0f2b6f0d9e11")


@dataclass
class Hit:
    document: Document
    score: float


def qdrant_client(settings: Settings) -> QdrantClient:
    if settings.qdrant_url:
        key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
        return QdrantClient(url=settings.qdrant_url, api_key=key)
    if settings.qdrant_path == ":memory:":
        return QdrantClient(location=":memory:")
    return QdrantClient(path=settings.qdrant_path)


def _match(key: str, value: str) -> qm.FieldCondition:
    return qm.FieldCondition(key=key, match=qm.MatchValue(value=value))


class DocumentStore:
    def __init__(
        self,
        client: QdrantClient,
        embeddings: Embeddings,
        collection: str,
        chunk_size: int,
        chunk_overlap: int,
        server: bool = False,
    ):
        self.client = client
        self.server = server
        self.collection = collection
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self._ensure_collection(embeddings)
        self.vectors = QdrantVectorStore(client=client, collection_name=collection, embedding=embeddings)

    def _ensure_collection(self, embeddings: Embeddings) -> None:
        if self.client.collection_exists(self.collection):
            return
        size = len(embeddings.embed_query("dimension probe"))
        self.client.create_collection(
            self.collection, vectors_config=qm.VectorParams(size=size, distance=qm.Distance.COSINE)
        )
        if not self.server:  # the embedded store has no payload indexes
            return
        # On a server, indexes keep the company filter fast as the collection grows.
        for key in (COMPANY, SOURCE_TYPE, SOURCE_ID):
            self.client.create_payload_index(self.collection, key, qm.PayloadSchemaType.KEYWORD)

    def _source_filter(self, company_id: str, source_type: str, source_id: str) -> qm.Filter:
        return qm.Filter(
            must=[_match(COMPANY, company_id), _match(SOURCE_TYPE, source_type), _match(SOURCE_ID, source_id)]
        )

    def index(
        self,
        company_id: str,
        source_type: str,
        source_id: str,
        text: str,
        title: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> int:
        """Replaces the chunks of one source (an invoice, a bill, a note...) with chunks of `text`."""
        self.delete(company_id, source_type, source_id)
        chunks = self.splitter.split_text(text)
        if not chunks:
            return 0
        meta = {**(extra or {}), "company_id": company_id, "source_type": source_type, "source_id": source_id}
        if title:
            meta["title"] = title
        ids = [
            str(uuid.uuid5(_ID_NAMESPACE, f"{company_id}:{source_type}:{source_id}:{i}")) for i in range(len(chunks))
        ]
        self.vectors.add_texts(chunks, metadatas=[{**meta, "chunk": i} for i in range(len(chunks))], ids=ids)
        return len(chunks)

    def delete(self, company_id: str, source_type: str, source_id: str) -> None:
        self.client.delete(
            self.collection,
            points_selector=qm.FilterSelector(filter=self._source_filter(company_id, source_type, source_id)),
        )

    def count(self, company_id: str) -> int:
        f = qm.Filter(must=[_match(COMPANY, company_id)])
        return self.client.count(self.collection, count_filter=f, exact=True).count

    def search(
        self,
        company_id: str,
        query: str,
        k: int,
        source_types: list[str] | None = None,
        min_score: float = 0.0,
    ) -> list[Hit]:
        must: list[qm.Condition] = [_match(COMPANY, company_id)]
        if source_types:
            must.append(qm.FieldCondition(key=SOURCE_TYPE, match=qm.MatchAny(any=source_types)))
        found = self.vectors.similarity_search_with_score(query, k=k, filter=qm.Filter(must=must))
        return [Hit(doc, float(score)) for doc, score in found if score >= min_score]
