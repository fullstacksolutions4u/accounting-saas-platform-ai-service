# QuickFinance AI service

A Python service for QuickFinance's AI features: an accounting assistant that answers from a company's own documents, semantic document search, and bank-transaction categorisation.

- **FastAPI** for the HTTP API.
- **LangChain** for models, embeddings, text splitting and the vector store.
- **LangGraph** for the assistant, as a small graph with conversation memory.
- **Open-source models through Ollama** by default (Qwen 2.5 3B for chat, `nomic-embed-text` for embeddings). Set one variable to use the **OpenAI API** instead.
- **Qdrant** as the vector database: a server in Docker, or an embedded store in a local folder when no server is configured.

It's an internal service. The QuickFinance API calls it; browsers never do.

## Endpoints

Every `/v1` route needs two headers:
- `X-Service-Token`: the shared secret.
- `X-Company-Id`: the company UUID.

The service only reads and writes that company's data.

| Method | Path | What it does |
|---|---|---|
| `PUT` | `/v1/documents/{source_type}/{source_id}` | Adds or replaces one document (an invoice, a bill, a note) in the company's index. Body: `{text, title?, metadata?}` |
| `DELETE` | `/v1/documents/{source_type}/{source_id}` | Removes it |
| `POST` | `/v1/search` | Semantic search. Body: `{query, k?, source_types?}` |
| `POST` | `/v1/chat` | Asks the assistant. Body: `{message, conversation_id?, company_name?}`. Returns the answer, its sources and the search query it used |
| `POST` | `/v1/chat/stream` | The same, as server-sent events: `token` events as the answer is written, then `done` with the sources (or `error`) |
| `POST` | `/v1/categorize` | Suggests an account for each bank transaction, from the accounts you send. Body: `{transactions, accounts}` |
| `GET` | `/health` | Liveness. No token needed |
| `GET` | `/health/ready` | 503 until the vector store opens and the embedding model answers |

Interactive API docs are at `/docs`, except in production.

### How the assistant works

```mermaid
flowchart LR
    S([question]) --> P[prepare]
    P --> R[retrieve<br/>company's documents]
    R -- matches, or nothing indexed,<br/>or already retried --> G[generate<br/>answer with sources]
    R -- no matches --> W[rewrite<br/>search query]
    W --> R
    G --> E([answer])
```

- Conversations are kept per `conversation_id`. The thread key includes the company, so one company can never continue another company's conversation.
- The model only sees the last `HISTORY_MESSAGES` messages.
- Matches below `MIN_RELEVANCE` (cosine similarity) are ignored.
- The prompt tells the model to cite sources as `[1]`, `[2]` and never to invent figures.

### Categorisation safeguards

The model chooses from the account list you send. If it suggests an id that isn't in that list, or skips a transaction, the service returns `account_id: null` for that transaction, so an invented account never reaches the books.

## Run it locally

You need Python 3.12.

```bash
cd ai-service
py -3.12 -m venv .venv                 # Windows; on macOS/Linux: python3.12 -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"     # macOS/Linux: .venv/bin/python ...
cp .env.example .env
.venv/Scripts/python -m uvicorn app.main:app --reload --port 8100
```

Without a Qdrant server, the vectors go to `./data/qdrant`.

You also need a model:
- **Open source:** install [Ollama](https://ollama.com), then run `ollama pull qwen2.5:3b` and `ollama pull nomic-embed-text`.
- **OpenAI:** set `LLM_PROVIDER=openai`, `EMBEDDING_PROVIDER=openai` and `OPENAI_API_KEY` in `.env`.
- **Both:** choose per feature, for example `ASSISTANT_PROVIDER=openai` with categorisation and embeddings left on Ollama. `/health` shows which model each feature uses.

If the model can't be reached, the service still starts. `/health/ready` returns 503, and AI calls return `503 provider_unavailable`.

## Run it with Docker

```bash
cd ai-service
docker compose up -d --build
```

This starts:
- the service on port 8100
- Qdrant on port 6333
- Ollama on port 11434

The first start downloads the models in `OLLAMA_PULL_MODELS` (about 2.3 GB for both defaults) into a volume; follow it with `docker compose logs -f ollama-pull`. Change the host ports with `AI_PORT`, `QDRANT_PORT` and `OLLAMA_PORT`. The ports are bound to `127.0.0.1`, so only programs on the same machine can reach them, such as the QuickFinance API. Docker would otherwise expose them past the server's firewall.

## CI/CD

Two GitHub Actions workflows live in `.github/workflows/`:

- **`ci.yml`** runs on every branch and pull request:
  - `ruff check` and `ruff format --check`
  - the tests
  - a Docker build that starts the image and checks `/health`
- **`deploy.yml`** runs on every push to `main`, or by hand from the Actions tab:
  1. It runs CI first and stops if CI fails.
  2. It opens SSH on the EC2 security group for the runner's IP only, as the backend's deploy does.
  3. It sends the code over SSH, so the server needs no GitHub access.
  4. It runs `docker compose up -d --build` in `~/ai-service/current` and waits for `/health/ready`.
  5. It closes SSH again.

The server's settings stay in `~/ai-service/.env` and are copied into each release. Models and vectors live in Docker volumes and survive deploys.

**Deploying is off until you switch it on**, so pushes before the server is ready only run the tests.

### One-time setup

1. **On the EC2 server:**
   - Install Docker Engine and the Compose plugin.
   - Add the SSH user to the `docker` group: `sudo usermod -aG docker $USER`, then log in again.
   - Create the settings file:
     ```bash
     mkdir -p ~/ai-service
     nano ~/ai-service/.env    # start from .env.example
     ```
     Set at least:
     - `APP_ENV=production`
     - `SERVICE_TOKEN`: a long random value; the QuickFinance API will send the same value.
     - The providers, and `OPENAI_API_KEY` if any feature uses OpenAI.
     - `OLLAMA_PULL_MODELS`: only the models your features use.
2. **In this repository's Settings → Secrets and variables → Actions:**
   - Add the same secrets the backend repository uses: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `EC2_SG_ID`, `EC2_SSH_KEY`, `EC2_KNOWN_HOSTS`, `EC2_USER` and `EC2_HOST`. Organisation-level secrets work too.
   - Add a **variable** `AI_DEPLOY_ENABLED` with the value `true`.
3. **Deploy:** push to `main`, or run **Deploy AI service** from the Actions tab.

**Server size:**
- Only embeddings on Ollama: about 1 GB of memory for the AI stack.
- The chat model on Ollama too (`qwen2.5:3b`): about 4 GB.
- On the AWS free plan, the second case needs an `m7i-flex.large` (8 GB).

## Configuration

All settings are environment variables. `.env.example` lists them with their defaults. The main ones:

| Variable | Default | Notes |
|---|---|---|
| `SERVICE_TOKEN` | not set | Required when `APP_ENV=production`. Without it, in development, any caller is accepted |
| `LLM_PROVIDER` | `ollama` | `ollama` or `openai`. The default for the chat features below |
| `ASSISTANT_PROVIDER` / `CATEGORIZE_PROVIDER` | same as `LLM_PROVIDER` | Gives each feature its own provider, e.g. the assistant on OpenAI and categorisation on Ollama |
| `EMBEDDING_PROVIDER` | `ollama` | Model for document indexing and search |
| `OLLAMA_PULL_MODELS` | `qwen2.5:3b nomic-embed-text` | Models `docker compose` downloads on first start. List only the ones your features use |
| `OLLAMA_CHAT_MODEL` | `qwen2.5:3b` | Any Ollama chat model, e.g. `llama3.1:8b` for better answers on a stronger machine |
| `OPENAI_API_KEY` | not set | Required if any feature uses `openai` |
| `QDRANT_URL` | not set | Use a Qdrant server; otherwise the embedded store in `QDRANT_PATH` |
| `QDRANT_COLLECTION` | `quickfinance_docs` | Each embedding model gets its own collection (`<name>__<provider>_<model>`), because vectors from different models can't be mixed. Changing the embedding model starts an empty index, so re-index the documents |

## Tests

```bash
.venv/Scripts/python -m pytest
.venv/Scripts/ruff check app tests && .venv/Scripts/ruff format --check app tests
```

The tests use fake models and an in-memory Qdrant, so they need no Ollama, OpenAI key or Docker. They cover:
- the service token
- company isolation (search, delete and conversations)
- re-indexing
- the rewrite loop
- streaming
- categorisation safeguards
- the 503 and 502 error responses

## Dependencies

- `pyproject.toml` has the version ranges.
- `requirements.lock` has the exact versions the service was tested with, and the Docker image installs from it.
- After changing dependencies, regenerate the lock with `pip freeze --exclude-editable > requirements.lock`, then put back the Windows-only markers on `colorama` and `pywin32`.

## Not done yet

- **The QuickFinance API doesn't call this service yet.** Its assistant, categorisation and search still call OpenAI directly (`backend/src/services/ai/*`). The next step is to send those calls here, and to index documents when invoices, bills and contacts are saved.
- **Conversation memory is kept in memory.** It's lost on restart and not shared between replicas. For production, use LangGraph's Postgres checkpointer.
- **No rate limiting.** The service trusts its caller, the QuickFinance API, to limit requests.
