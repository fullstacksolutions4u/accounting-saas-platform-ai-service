# InstaAccounting AI service

A Python service for InstaAccounting's AI features: an accounting assistant that answers from a company's own documents, semantic document search, and bank-transaction categorisation.

- **FastAPI** for the HTTP API.
- **LangChain** for models, embeddings, text splitting and the vector store.
- **LangGraph** for the assistant, as a small graph with conversation memory.
- **The OpenAI API** by default (`gpt-4o-mini` for chat, `text-embedding-3-small` for embeddings). Any feature can use an **open-source model through Ollama** instead (Qwen 2.5 3B for chat, `nomic-embed-text` for embeddings), on a server with enough memory.
- **Qdrant** as the vector database: an embedded store in a local folder by default, or a Qdrant server.

It's an internal service. The InstaAccounting API calls it when `AI_SERVICE_URL` is set; browsers never do.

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
.venv/Scripts/python -m uvicorn --factory app.main:create_app --reload --port 8100
```

Set `OPENAI_API_KEY` in `.env` first: with OpenAI as the provider, the service won't start without it. Without a Qdrant server, the vectors go to `./data/qdrant`.

To try open-source models instead, install [Ollama](https://ollama.com), run `ollama pull qwen2.5:3b` and `ollama pull nomic-embed-text`, and set the providers to `ollama`. Each feature can use its own provider, for example `ASSISTANT_PROVIDER=openai` with categorisation on Ollama. `/health` shows which model each feature uses.

If the model can't be reached, the service still starts. `/health/ready` returns 503, and AI calls return `503 provider_unavailable`.

## Run it with Docker

```bash
cd ai-service
docker compose up -d --build
```

By default this starts only the service, on port 8100, using about 0.2 GB of memory. The vectors go to an embedded Qdrant store in the `ai-data` volume, and the models are called through the OpenAI API.

Two add-ons can be switched on with `COMPOSE_PROFILES` in `.env` (comma-separated):

| Profile | Starts | Also set |
|---|---|---|
| `qdrant` | a Qdrant server on port 6333 | `QDRANT_URL=http://qdrant:6333` |
| `ollama` | Ollama on port 11434, and downloads `OLLAMA_PULL_MODELS` on first start (about 2.3 GB for both defaults; follow it with `docker compose logs -f ollama-pull`) | a provider set to `ollama` |

Change the host ports with `AI_PORT`, `QDRANT_PORT` and `OLLAMA_PORT`. The ports are bound to `127.0.0.1`, so only programs on the same machine can reach them, such as the InstaAccounting API. Docker would otherwise expose them past the server's firewall.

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
  4. It runs `docker compose up -d --build` in `~/ai-service/current` and waits for `/health/ready`. On the first deploy, that check creates the vector collection, which needs a working OpenAI key.
  5. It closes SSH again.

The server's settings stay in `~/ai-service/.env` and are copied into each release. The vectors (and Ollama's models, if used) live in Docker volumes and survive deploys.

**Deploying is off until you switch it on**, so pushes before the server is ready only run the tests.

### One-time setup

1. **On the EC2 server** (Ubuntu 24.04):
   - If Docker isn't installed yet, install Docker Engine and the Compose plugin (Compose 2.24 or later), then add the SSH user to the `docker` group and log in again:
     ```bash
     curl -fsSL https://get.docker.com | sudo sh
     sudo usermod -aG docker $USER
     ```
   - On a 1 GB server, add a 2 GB swap file. Building the image and running the InstaAccounting API alongside can otherwise run out of memory:
     ```bash
     sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile
     sudo mkswap /swapfile && sudo swapon /swapfile
     echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
     ```
   - Create the settings file:
     ```bash
     mkdir -p ~/ai-service
     nano ~/ai-service/.env    # start from .env.example
     chmod 600 ~/ai-service/.env
     ```
     Set at least:
     - `APP_ENV=production`
     - `SERVICE_TOKEN`: a long random value; the InstaAccounting API will send the same value.
     - `OPENAI_API_KEY`.
2. **In this repository's Settings → Secrets and variables → Actions:**
   - Add the same secrets the backend repository uses: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `EC2_SG_ID`, `EC2_SSH_KEY`, `EC2_KNOWN_HOSTS`, `EC2_USER` and `EC2_HOST`. Organisation-level secrets work too.
   - Add a **variable** `AI_DEPLOY_ENABLED` with the value `true`.
3. **Deploy:** push to `main`, or run **Deploy AI service** from the Actions tab.

**Server size:**
- All features on OpenAI (the default): about 0.2 GB of memory, so it fits a 1 GB `t3.micro` next to the InstaAccounting API, with the swap file above.
- Embeddings on Ollama: about 1 GB more.
- A chat model on Ollama too (`qwen2.5:3b`): about 4 GB. On the AWS free plan, that needs an `m7i-flex.large` (8 GB).

On a `t3` instance with **unlimited** CPU credits, AWS charges for CPU use above the baseline (10% per vCPU on a `t3.micro`) once the earned credits run out. The service itself is idle most of the time, since OpenAI does the model work. Most of its CPU use comes from building the image on each deploy; unchanged dependencies are reused from Docker's cache.

## Configuration

All settings are environment variables. `.env.example` lists them with their defaults; an empty value counts as not set. The main ones:

| Variable | Default | Notes |
|---|---|---|
| `SERVICE_TOKEN` | not set | Required when `APP_ENV=production`. Without it, in development, any caller is accepted |
| `LLM_PROVIDER` | `openai` | `openai` or `ollama`. The default for the chat features below |
| `ASSISTANT_PROVIDER` / `CATEGORIZE_PROVIDER` | same as `LLM_PROVIDER` | Gives each feature its own provider, e.g. the assistant on OpenAI and categorisation on Ollama |
| `EMBEDDING_PROVIDER` | `openai` | Model for document indexing and search |
| `COMPOSE_PROFILES` | empty | Docker Compose add-ons: `qdrant`, `ollama`, or both |
| `RESTART_POLICY` | `no` | Docker restart policy. The deploy always uses `unless-stopped`, so the service comes back after a reboot |
| `OLLAMA_PULL_MODELS` | `qwen2.5:3b nomic-embed-text` | Models the `ollama` profile downloads on first start. List only the ones your features use |
| `OLLAMA_CHAT_MODEL` | `qwen2.5:3b` | Any Ollama chat model, e.g. `llama3.1:8b` for better answers on a stronger machine |
| `OPENAI_API_KEY` | not set | Required if any feature uses `openai`, which by default is all of them |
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

## How the InstaAccounting API uses it

Set `AI_SERVICE_URL` and `AI_SERVICE_TOKEN` (this service's `SERVICE_TOKEN`) in the API's environment. The API then:
- **Keeps the index in sync** through `PUT` and `DELETE /v1/documents/...`: invoices, bills, quotations, customers, vendors, posted journal entries and attachments. It syncs a few seconds after each write, before a search if anything changed, and hourly.
- **Searches** through `POST /v1/search`: the AI search page, global search and the chat's `search_documents` tool. If this service fails, it falls back to its own keyword search.
- **Categorises bank transactions** through `POST /v1/categorize`, in batches of 100. Anything this service can't place goes through the API's own path (OpenAI, then rules).

`/v1/chat` isn't used yet: the API's assistant, receipt scanning, invoice drafting and narratives still call OpenAI directly. The API's `README.md` ("AI service") has the details.

## Not done yet

- **The API's assistant doesn't use `/v1/chat` yet.** Moving it here would let it answer from the indexed documents.
- **Conversation memory is kept in memory.** It's lost on restart and not shared between replicas. For production, use LangGraph's Postgres checkpointer.
- **No rate limiting.** The service trusts its caller, the InstaAccounting API, to limit requests.
