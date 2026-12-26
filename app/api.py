"""HTTP routes. Called by the InstaAccounting API (not by browsers): it sends the shared service token and the
company the request is for, and this service only ever reads or writes that company's documents."""

import hmac
import json
from collections.abc import AsyncIterator
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Path, Request, Response, status
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage

from app.assistant import message_text
from app.categorize import categorize
from app.schemas import (
    CategorizeIn,
    CategorizeOut,
    ChatIn,
    ChatOut,
    IndexIn,
    IndexOut,
    SearchHit,
    SearchIn,
    source_of,
)
from app.services import Services


def get_services(request: Request) -> Services:
    return request.app.state.services


def require_service(request: Request, x_service_token: Annotated[str | None, Header()] = None) -> None:
    expected = get_services(request).settings.service_token
    if expected is None:  # development only: Settings refuses to start production without a token
        return
    if not x_service_token or not hmac.compare_digest(x_service_token, expected.get_secret_value()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing service token")


Svc = Annotated[Services, Depends(get_services)]
CompanyId = Annotated[UUID, Header(alias="X-Company-Id", description="Company the request is for")]
SourceTypePath = Annotated[str, Path(pattern=r"^[a-z][a-z0-9_-]{0,39}$", examples=["invoice"])]
SourceIdPath = Annotated[str, Path(pattern=r"^[A-Za-z0-9_.:-]{1,100}$")]

router = APIRouter(prefix="/v1", dependencies=[Depends(require_service)])


@router.put("/documents/{source_type}/{source_id}", response_model=IndexOut, tags=["documents"])
def index_document(source_type: SourceTypePath, source_id: SourceIdPath, body: IndexIn, company: CompanyId, svc: Svc):
    """Adds or replaces one document (an invoice, a bill, a note...) in the company's search index."""
    chunks = svc.store().index(str(company), source_type, source_id, body.text, body.title, body.metadata)
    return IndexOut(source_type=source_type, source_id=source_id, chunks=chunks)


@router.delete("/documents/{source_type}/{source_id}", status_code=204, tags=["documents"])
def delete_document(source_type: SourceTypePath, source_id: SourceIdPath, company: CompanyId, svc: Svc):
    svc.store().delete(str(company), source_type, source_id)
    return Response(status_code=204)


@router.post("/search", response_model=list[SearchHit], tags=["documents"])
def search(body: SearchIn, company: CompanyId, svc: Svc):
    hits = svc.store().search(str(company), body.query, body.k, body.source_types)
    return [
        SearchHit(
            source_type=str(h.document.metadata.get("source_type")),
            source_id=str(h.document.metadata.get("source_id")),
            title=h.document.metadata.get("title"),
            text=h.document.page_content,
            score=round(h.score, 4),
        )
        for h in hits
    ]


def _run(body: ChatIn, company: UUID) -> tuple[dict[str, Any], dict[str, Any]]:
    inputs = {"messages": [HumanMessage(body.message)], "company_id": str(company), "company_name": body.company_name}
    # the company is part of the thread id, so one company can never continue another's conversation
    config = {"configurable": {"thread_id": f"{company}:{body.conversation_id}"}}
    return inputs, config


@router.post("/chat", response_model=ChatOut, tags=["assistant"])
async def chat(body: ChatIn, company: CompanyId, svc: Svc):
    inputs, config = _run(body, company)
    state = await svc.assistant.ainvoke(inputs, config)
    return ChatOut(
        conversation_id=body.conversation_id,
        answer=message_text(state["messages"][-1].content),
        sources=[source_of(h["metadata"], h["score"]) for h in state.get("hits", [])],
        search_query=state.get("query", body.message),
    )


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/chat/stream", tags=["assistant"])
async def chat_stream(body: ChatIn, company: CompanyId, svc: Svc):
    """Server-sent events: `token` while the answer is written, then `done` with the sources (or `error`)."""
    inputs, config = _run(body, company)

    async def events() -> AsyncIterator[str]:
        last: dict[str, Any] = {}
        try:
            async for mode, chunk in svc.assistant.astream(inputs, config, stream_mode=["messages", "values"]):
                if mode == "values":
                    last = chunk
                    continue
                message, meta = chunk
                text = message_text(message.content)
                if meta.get("langgraph_node") == "generate" and text:
                    yield _sse("token", {"text": text})
        except Exception as exc:  # the response has started, so report the failure in the stream
            yield _sse("error", {"message": f"The assistant failed: {type(exc).__name__}"})
            return
        sources = [source_of(h["metadata"], h["score"]).model_dump() for h in last.get("hits", [])]
        yield _sse(
            "done", {"conversation_id": body.conversation_id, "sources": sources, "search_query": last.get("query")}
        )

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@router.post("/categorize", response_model=CategorizeOut, tags=["assistant"])
async def categorize_transactions(body: CategorizeIn, company: CompanyId, svc: Svc):
    """Suggests an account for each bank transaction. Unknown account ids from the model are dropped."""
    return CategorizeOut(suggestions=await categorize(svc.categorize_llm, body.transactions, body.accounts))
