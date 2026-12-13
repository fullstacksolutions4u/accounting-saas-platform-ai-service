"""The chat assistant as a LangGraph graph: retrieve company documents, retry with a rewritten query, answer.

START -> prepare -> retrieve --(matches, or nothing indexed, or retried enough)--> generate -> END
                       ^                 \\--(no matches)--> rewrite --/
"""

import asyncio
from collections.abc import Callable
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from app.store import DocumentStore

SYSTEM_PROMPT = """You are the QuickFinance accounting assistant for {company}, an Indian business.
Help with the company's books: invoices, bills, customers, vendors, GST, payroll and accounting practice.
Use the context below when it is relevant and cite it as [1], [2]. If the context does not answer the
question, say so plainly; never invent figures, dates or document numbers. Keep answers short and practical.

Context:
{context}"""

REWRITE_PROMPT = """Rewrite the user's question as a short search query for an index of accounting documents
(invoices, bills, customers, vendors, journal entries, notes). Reply with the query only."""


class AssistantState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    company_id: str
    company_name: str
    query: str
    hits: list[dict[str, Any]]
    indexed: bool
    rewrites: int


def message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return " ".join(part.get("text", "") for part in content if isinstance(part, dict))


def format_context(hits: list[dict[str, Any]]) -> str:
    if not hits:
        return "No matching company documents."
    lines = []
    for i, h in enumerate(hits, 1):
        meta = h["metadata"]
        label = meta.get("title") or f"{meta.get('source_type')} {meta.get('source_id')}"
        lines.append(f"[{i}] ({label}) {h['content']}")
    return "\n\n".join(lines)


def build_assistant(
    llm: BaseChatModel,
    store: Callable[[], DocumentStore],
    *,
    k: int,
    min_relevance: float,
    max_rewrites: int,
    history: int,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """`store` is a getter, so the vector store is only opened when a question needs it."""

    async def prepare(state: AssistantState) -> dict[str, Any]:
        question = next(m for m in reversed(state["messages"]) if isinstance(m, HumanMessage))
        indexed = await asyncio.to_thread(lambda: store().count(state["company_id"]) > 0)
        return {"query": message_text(question.content), "hits": [], "rewrites": 0, "indexed": indexed}

    async def retrieve(state: AssistantState) -> dict[str, Any]:
        if not state["indexed"]:
            return {"hits": []}
        found = await asyncio.to_thread(
            lambda: store().search(state["company_id"], state["query"], k, min_score=min_relevance)
        )
        return {
            "hits": [
                {"content": h.document.page_content, "metadata": h.document.metadata, "score": h.score} for h in found
            ]
        }

    def after_retrieve(state: AssistantState) -> str:
        if state["hits"] or not state["indexed"] or state["rewrites"] >= max_rewrites:
            return "generate"
        return "rewrite"

    async def rewrite(state: AssistantState) -> dict[str, Any]:
        reply = await llm.ainvoke([SystemMessage(REWRITE_PROMPT), HumanMessage(state["query"])])
        query = message_text(reply.content).strip().strip('"') or state["query"]
        return {"query": query, "rewrites": state["rewrites"] + 1}

    async def generate(state: AssistantState) -> dict[str, Any]:
        system = SystemMessage(
            SYSTEM_PROMPT.format(
                company=state.get("company_name") or "this company", context=format_context(state["hits"])
            )
        )
        reply = await llm.ainvoke([system, *state["messages"][-history:]])
        return {"messages": [reply]}

    graph = StateGraph(AssistantState)
    graph.add_node("prepare", prepare)
    graph.add_node("retrieve", retrieve)
    graph.add_node("rewrite", rewrite)
    graph.add_node("generate", generate)
    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "retrieve")
    graph.add_conditional_edges("retrieve", after_retrieve, {"generate": "generate", "rewrite": "rewrite"})
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", END)
    return graph.compile(checkpointer=checkpointer)
