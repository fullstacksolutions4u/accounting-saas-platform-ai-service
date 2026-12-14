import json
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from app.config import Settings
from tests.conftest import OTHER_COMPANY, RecordingChat, make_settings

INVOICE = "Invoice INV-0007 to Acme Corp for website design, total Rs 11,800 including GST, due 5 Jan 2027."
RENT = "Bill BILL-0003 from Sharma Estates for office rent of Rs 45,000 for December 2026."


def index(client, source_type, source_id, text, title=None, company=None):
    headers = {"X-Company-Id": company} if company else {}
    r = client.put(f"/v1/documents/{source_type}/{source_id}", json={"text": text, "title": title}, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()


# ---- health and auth ---------------------------------------------------------------------------------------


def test_health_needs_no_token(make_client):
    client, _ = make_client()
    r = client.get("/health", headers={"X-Service-Token": ""})
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert client.get("/health/ready").json() == {"status": "ready"}


@pytest.mark.parametrize("token", [None, "wrong"])
def test_v1_routes_need_the_service_token(make_client, token):
    client, _ = make_client()
    headers = {"X-Service-Token": token} if token else {"X-Service-Token": ""}
    r = client.post("/v1/search", json={"query": "rent"}, headers=headers)
    assert r.status_code == 401


def test_v1_routes_need_a_company(make_client):
    client, _ = make_client()
    r = client.post("/v1/search", json={"query": "rent"}, headers={"X-Company-Id": "not-a-uuid"})
    assert r.status_code == 422


def test_production_requires_a_service_token():
    with pytest.raises(ValueError, match="SERVICE_TOKEN"):
        make_settings(app_env="production", service_token=None)


def test_openai_provider_requires_a_key():
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        make_settings(llm_provider="openai", openai_api_key=None)


def test_each_embedding_model_gets_its_own_collection():
    a = make_settings(embedding_provider="ollama", ollama_embedding_model="nomic-embed-text")
    b = make_settings(
        embedding_provider="openai", openai_api_key="sk-test", openai_embedding_model="text-embedding-3-small"
    )
    assert a.collection_name == "quickfinance_docs__ollama_nomic_embed_text"
    assert b.collection_name == "quickfinance_docs__openai_text_embedding_3_small"
    assert isinstance(a, Settings)


# ---- documents and search ----------------------------------------------------------------------------------


def test_search_finds_only_the_companys_own_documents(make_client):
    client, _ = make_client()
    assert index(client, "invoice", "inv-7", INVOICE, "INV-0007")["chunks"] == 1

    hits = client.post("/v1/search", json={"query": INVOICE}).json()
    assert [h["source_id"] for h in hits][:1] == ["inv-7"]
    assert hits[0]["title"] == "INV-0007" and hits[0]["score"] > 0.99

    other = client.post("/v1/search", json={"query": INVOICE}, headers={"X-Company-Id": OTHER_COMPANY}).json()
    assert other == []


def test_reindexing_replaces_and_delete_removes(make_client):
    client, _ = make_client()
    index(client, "invoice", "inv-7", INVOICE)
    index(client, "invoice", "inv-7", RENT)  # same source: replaces the old text

    hits = client.post("/v1/search", json={"query": RENT, "k": 10}).json()
    assert [h["text"] for h in hits] == [RENT]

    assert client.delete("/v1/documents/invoice/inv-7").status_code == 204
    assert client.post("/v1/search", json={"query": RENT}).json() == []


def test_deleting_does_not_touch_another_companys_document(make_client):
    client, _ = make_client()
    index(client, "invoice", "inv-7", INVOICE)
    index(client, "invoice", "inv-7", INVOICE, company=OTHER_COMPANY)
    client.delete("/v1/documents/invoice/inv-7")
    other = client.post("/v1/search", json={"query": INVOICE}, headers={"X-Company-Id": OTHER_COMPANY}).json()
    assert len(other) == 1


def test_long_documents_are_split_into_chunks(make_client):
    client, _ = make_client(chunk_size=200, chunk_overlap=20)
    text = " ".join(f"Line {i}: payment received from customer number {i}." for i in range(40))
    assert index(client, "note", "statement", text)["chunks"] > 5


# ---- assistant ---------------------------------------------------------------------------------------------


def test_chat_answers_from_company_documents(make_client):
    client, llm = make_client(["Acme owes Rs 11,800, due 5 Jan 2027 [1]."])
    index(client, "invoice", "inv-7", INVOICE, "INV-0007")

    r = client.post("/v1/chat", json={"message": INVOICE, "company_name": "FSS Pvt Ltd"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == "Acme owes Rs 11,800, due 5 Jan 2027 [1]."
    assert [s["source_id"] for s in body["sources"]] == ["inv-7"]

    system = llm.calls[-1][0]
    assert isinstance(system, SystemMessage)
    assert "FSS Pvt Ltd" in system.content and "[1] (INV-0007)" in system.content


def test_chat_rewrites_the_query_once_when_nothing_matches(make_client):
    client, llm = make_client(["office rent bill", "I could not find that in your documents."])
    index(client, "bill", "bill-3", RENT)

    body = client.post("/v1/chat", json={"message": "how much do we pay for the premises?"}).json()
    assert body["search_query"] == "office rent bill"
    assert body["answer"] == "I could not find that in your documents."
    assert body["sources"] == []
    assert len(llm.calls) == 2  # one rewrite, one answer


def test_chat_without_any_documents_answers_directly(make_client):
    client, llm = make_client(["GST on services is usually 18%."])
    body = client.post("/v1/chat", json={"message": "What is the GST rate on consulting?"}).json()
    assert body["answer"] == "GST on services is usually 18%."
    assert len(llm.calls) == 1
    assert "No matching company documents." in llm.calls[0][0].content


def test_conversations_are_remembered_per_company(make_client):
    client, llm = make_client(["First answer", "Second answer", "Other company answer"])
    client.post("/v1/chat", json={"message": "First question", "conversation_id": "c1"})
    client.post("/v1/chat", json={"message": "Second question", "conversation_id": "c1"})
    history = [m.content for m in llm.calls[1] if not isinstance(m, SystemMessage)]
    assert history == ["First question", "First answer", "Second question"]

    client.post("/v1/chat", json={"message": "Hello", "conversation_id": "c1"}, headers={"X-Company-Id": OTHER_COMPANY})
    other = [m for m in llm.calls[2] if isinstance(m, HumanMessage)]
    assert [m.content for m in other] == ["Hello"]


def test_chat_stream_sends_tokens_then_sources(make_client):
    client, _ = make_client(["Streamed answer [1]"])
    index(client, "invoice", "inv-7", INVOICE)
    with client.stream("POST", "/v1/chat/stream", json={"message": INVOICE}) as r:
        assert r.status_code == 200
        raw = "".join(r.iter_text())
    events = [
        (block.split("\n")[0].removeprefix("event: "), json.loads(block.split("\n")[1].removeprefix("data: ")))
        for block in raw.strip().split("\n\n")
    ]
    assert "".join(d["text"] for e, d in events if e == "token") == "Streamed answer [1]"
    assert events[-1][0] == "done"
    assert [s["source_id"] for s in events[-1][1]["sources"]] == ["inv-7"]


def test_unreachable_model_is_a_503(make_client):
    class Down(RecordingChat):
        def _call(self, *args, **kwargs):
            raise ConnectionError("Failed to connect to Ollama")

    client, _ = make_client(llm=Down(responses=["x"]))
    r = client.post("/v1/chat", json={"message": "hello"})
    assert r.status_code == 503
    assert r.json()["code"] == "provider_unavailable"


# ---- categorisation ----------------------------------------------------------------------------------------

ACCOUNTS = [
    {"id": "acc-rent", "code": "5002", "name": "Office Rent", "type": "expense"},
    {"id": "acc-sales", "code": "4001", "name": "Sales", "type": "revenue"},
]
TRANSACTIONS = [
    {"id": "t1", "description": "NEFT SHARMA ESTATES RENT DEC", "amount": -45000, "date": "2026-12-01"},
    {"id": "t2", "description": "UPI ACME CORP", "amount": 11800},
    {"id": "t3", "description": "ATM WDL", "amount": -2000},
]


def test_categorize_keeps_only_real_accounts(make_client):
    reply = {
        "suggestions": [
            {"transaction_id": "t1", "account_id": "acc-rent", "confidence": 0.93, "reason": "Monthly office rent"},
            {"transaction_id": "t2", "account_id": "acc-made-up", "confidence": 0.8, "reason": "Customer receipt"},
        ]
    }
    client, _ = make_client([json.dumps(reply)])
    r = client.post("/v1/categorize", json={"transactions": TRANSACTIONS, "accounts": ACCOUNTS})
    assert r.status_code == 200, r.text
    got = {s["transaction_id"]: s for s in r.json()["suggestions"]}
    assert got["t1"]["account_id"] == "acc-rent" and got["t1"]["confidence"] == 0.93
    assert got["t2"]["account_id"] is None  # invented id dropped
    assert got["t3"]["account_id"] is None  # skipped by the model


def test_categorize_unreadable_answer_is_a_502(make_client):
    client, _ = make_client(["sorry, I cannot help with that"])
    r = client.post("/v1/categorize", json={"transactions": TRANSACTIONS, "accounts": ACCOUNTS})
    assert r.status_code == 502
    assert r.json()["code"] == "unreadable_answer"


# ---- providers per feature ---------------------------------------------------------------------------------


def test_each_feature_can_use_its_own_provider():
    s = make_settings(
        llm_provider="ollama",
        assistant_provider="openai",
        openai_api_key="sk-test",
        embedding_provider="ollama",
    )
    assert (s.assistant, s.categorizer, s.embedding_provider) == ("openai", "ollama", "ollama")
    assert s.chat_model_for(s.assistant) == "gpt-4o-mini"
    assert s.chat_model_for(s.categorizer) == "qwen2.5:3b"


def test_openai_key_is_required_only_when_a_feature_uses_openai():
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        make_settings(categorize_provider="openai", openai_api_key=None)
    assert make_settings(llm_provider="ollama", embedding_provider="ollama").openai_api_key is None


def test_openai_is_the_default_for_every_feature():
    s = Settings(_env_file=None, openai_api_key="sk-test")
    assert (s.assistant, s.categorizer, s.embedding_provider) == ("openai", "openai", "openai")


def test_empty_variables_count_as_unset(monkeypatch):
    monkeypatch.setenv("ASSISTANT_PROVIDER", "")
    monkeypatch.setenv("QDRANT_URL", "")
    s = make_settings(llm_provider="ollama")
    assert s.assistant == "ollama"
    assert s.qdrant_url is None


def test_env_example_loads_once_a_key_is_set(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    s = Settings(_env_file=Path(__file__).parent.parent / ".env.example")
    assert s.providers_in_use == {"openai"}
    assert s.qdrant_url is None


def test_health_lists_the_model_of_each_feature(make_client):
    client, _ = make_client(assistant_provider="openai", openai_api_key="sk-test")
    body = client.get("/health").json()
    assert body["assistant"] == "openai:gpt-4o-mini"
    assert body["categorize"] == "ollama:qwen2.5:3b"
    assert body["embeddings"] == "ollama:nomic-embed-text"


def test_assistant_and_categorize_use_their_own_models(make_client):
    reply = {"suggestions": [{"transaction_id": "t1", "account_id": "acc-rent", "confidence": 0.9, "reason": "Rent"}]}
    assistant = RecordingChat(responses=["assistant answer"])
    categorizer = RecordingChat(responses=[json.dumps(reply)])
    client, _ = make_client(llm=assistant, categorize_llm=categorizer)

    assert client.post("/v1/chat", json={"message": "hi"}).json()["answer"] == "assistant answer"
    r = client.post("/v1/categorize", json={"transactions": TRANSACTIONS[:1], "accounts": ACCOUNTS})
    assert r.json()["suggestions"][0]["account_id"] == "acc-rent"
    assert len(assistant.calls) == 1 and len(categorizer.calls) == 1
