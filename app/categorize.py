"""Suggest a ledger account for bank transactions, from the company's own chart of accounts."""

import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import Runnable

from app.schemas import AccountIn, Suggestion, Suggestions, TransactionIn

SYSTEM_PROMPT = """You categorise bank transactions for an Indian business's books.
For each transaction pick the single best account from the list, by its id. Money out (negative amount) is
usually an expense, asset or liability payment; money in (positive) is usually revenue or a receipt.
If no account fits, use null. Give a confidence from 0 to 1 and a reason of a few words.
Reply as JSON:
{"suggestions": [{"transaction_id": "...", "account_id": "..." or null, "confidence": 0.9, "reason": "..."}]}"""


def _structured(llm: BaseChatModel) -> Runnable:
    """Native structured output where the model supports it, otherwise parse its JSON reply."""
    try:
        return llm.with_structured_output(Suggestions)
    except NotImplementedError:
        return llm | PydanticOutputParser(pydantic_object=Suggestions)


async def categorize(
    llm: BaseChatModel, transactions: list[TransactionIn], accounts: list[AccountIn]
) -> list[Suggestion]:
    payload = {
        "accounts": [a.model_dump() for a in accounts],
        "transactions": [t.model_dump(mode="json") for t in transactions],
    }
    result = await _structured(llm).ainvoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(json.dumps(payload))])
    picks = {s.transaction_id: s for s in result.suggestions}
    valid = {a.id for a in accounts}

    out = []
    for t in transactions:
        s = picks.get(t.id)
        if s is None or s.account_id is None or s.account_id not in valid:
            # the model may skip a row or invent an id: never pass either on
            out.append(Suggestion(transaction_id=t.id, account_id=None, confidence=0, reason="No confident match"))
        else:
            out.append(s)
    return out
