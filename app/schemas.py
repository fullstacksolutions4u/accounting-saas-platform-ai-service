"""Request and response bodies."""

import datetime as dt
from typing import Any

from pydantic import BaseModel, Field


class IndexIn(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)
    title: str | None = Field(default=None, max_length=300)
    metadata: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class IndexOut(BaseModel):
    source_type: str
    source_id: str
    chunks: int


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=50)
    source_types: list[str] | None = None


class SearchHit(BaseModel):
    source_type: str
    source_id: str
    title: str | None
    text: str
    score: float


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: str = Field(default="default", pattern=r"^[A-Za-z0-9_-]{1,64}$")
    company_name: str | None = Field(default=None, max_length=200)


class Source(BaseModel):
    source_type: str
    source_id: str
    title: str | None
    score: float


class ChatOut(BaseModel):
    conversation_id: str
    answer: str
    sources: list[Source]
    search_query: str


class TransactionIn(BaseModel):
    id: str
    description: str = Field(max_length=500)
    amount: float
    date: dt.date | None = None


class AccountIn(BaseModel):
    id: str
    code: str | None = None
    name: str
    type: str


class CategorizeIn(BaseModel):
    transactions: list[TransactionIn] = Field(min_length=1, max_length=100)
    accounts: list[AccountIn] = Field(min_length=1, max_length=1000)


class Suggestion(BaseModel):
    transaction_id: str
    account_id: str | None
    confidence: float = Field(ge=0, le=1)
    reason: str


class Suggestions(BaseModel):
    suggestions: list[Suggestion]


class CategorizeOut(BaseModel):
    suggestions: list[Suggestion]


def source_of(metadata: dict[str, Any], score: float) -> Source:
    return Source(
        source_type=str(metadata.get("source_type")),
        source_id=str(metadata.get("source_id")),
        title=metadata.get("title"),
        score=round(score, 4),
    )
