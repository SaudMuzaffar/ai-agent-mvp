# AI Agent MVP

A small, production-style FastAPI backend that puts an AI agent behind an HTTP API. You send it a message, it calls a language model (MiniMax, via the OpenAI-compatible API), runs a tool if needed, logs the whole run to Postgres, and returns a structured response. There is also an admin endpoint that lets you read back any run for debugging.

This project is intentionally small. It is meant to demonstrate a clean, real-world stack: **FastAPI + async SQLAlchemy 2.0 + asyncpg + Postgres 16 + Docker + tool-using LLM orchestration with retry**. Everything runs with one command.

---

## Architecture

```mermaid
flowchart LR
    User[User / HTTP client] -->|POST /api/v1/chat| API[FastAPI app]
    API --> Agent[Agent orchestrator]
    Agent -->|chat_completion + retry| Provider[MiniMaxProvider<br/>OpenAI SDK -> MiniMax]
    Provider --> LLM[(MiniMax LLM)]
    Agent -->|invoke| Tools[Tools<br/>get_current_time, calculate]
    Agent -->|write run| DB[(Postgres 16<br/>agent_runs)]
    User -->|GET /api/v1/admin/runs| API
    API -->|read runs| DB
```

**What happens on one request:**

1. The user posts a message to `/api/v1/chat`.
2. The agent loads the last few turns for that `conversation_id` from Postgres (if there is one).
3. It builds a `system + history + user` message array and calls the LLM with tool definitions.
4. If the LLM returns a tool call, the agent executes the tool, feeds the result back, and asks the LLM once more.
5. The full run (status, duration, tokens, tool calls, response) is written to `agent_runs`.
6. The user gets a structured JSON response, and admin endpoints can read it back anytime.

---

## What's inside

| File | Purpose |
| --- | --- |
| `docker-compose.yml` | Brings up Postgres and the API together, with a healthcheck on the DB. |
| `Dockerfile` | Builds the Python 3.11 image that runs `uvicorn`. |
| `init.sql` | Creates the `uuid-ossp` extension and the `agent_runs` table on first DB start. |
| `requirements.txt` | Pinned Python dependencies — no floating versions. |
| `.env.example` | Template for the real `.env`. Copy it and fill in your MiniMax key. |
| `src/main.py` | FastAPI app object, lifespan, `/health`, and router wiring. |
| `src/config.py` | Typed settings from environment variables (pydantic-settings). |
| `src/database.py` | Async SQLAlchemy engine, session factory, and the `get_db` dependency. |
| `src/models.py` | ORM model for the `agent_runs` table. |
| `src/schemas.py` | Request and response Pydantic models for the HTTP layer. |
| `src/llm_provider.py` | `MiniMaxProvider`: the OpenAI SDK pointed at MiniMax, plus `<think>` stripping. |
| `src/tools.py` | The two tools the agent can call: `get_current_time` and `calculate`. |
| `src/agent.py` | The agent loop: load history, call LLM with tenacity retry, run tools, persist. |
| `src/routers/chat.py` | `POST /api/v1/chat` endpoint. |
| `src/routers/admin.py` | `GET /api/v1/admin/runs` and `GET /api/v1/admin/runs/{run_id}`. |
| `src/logging_setup.py` | Structured JSON logging via structlog. |
| `tests/` | Pytest async tests with the LLM mocked. |

---

## Prerequisites

1. **Docker Desktop** — install from <https://www.docker.com/products/docker-desktop>.
2. **A MiniMax API key** — sign in at <https://platform.minimax.io>, go to the API Keys section, and create one.

That's all. You do not need to install Python, Postgres, or anything else on your machine; everything runs in containers.

---

## Five-minute quickstart

1. **Clone this repo** (or unzip it) and `cd` into it:

   ```bash
   cd ai-agent-mvp
   ```

2. **Create your `.env`** by copying the example and pasting your MiniMax key into it:

   ```bash
   cp .env.example .env
   # then open .env in your editor and set MINIMAX_API_KEY=sk-...
   ```

3. **Start everything** with one command:

   ```bash
   docker compose up --build
   ```

   The first run downloads images and installs Python packages; subsequent runs are fast.

4. **Open the Swagger UI** at <http://localhost:8000/docs>. You will see `/api/v1/chat`, the two admin endpoints, and `/health`.

5. **Send a test chat request.** Click `POST /api/v1/chat`, hit *Try it out*, paste this body, and click *Execute*:

   ```json
   {
     "message": "What time is it in Tokyo?",
     "conversation_id": null
   }
   ```

   You should get back a JSON response containing `response`, `run_id`, `conversation_id`, `model`, `duration_ms`, and (in this case) a `tool_calls` entry showing the `get_current_time` call.

6. **Inspect the logged run.** Open `GET /api/v1/admin/runs` in Swagger and execute it. You will see the run you just made.

---

## How to test it works

### Option A — Swagger UI

Open <http://localhost:8000/docs>. The interactive UI lets you fire requests against `/api/v1/chat` and the admin endpoints. *(screenshot placeholder: swagger UI showing /api/v1/chat)*

### Option B — curl

```bash
# basic chat
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is 17 * 23?", "conversation_id": null}'
```

Expected (abbreviated):

```json
{
  "run_id": "5f...",
  "conversation_id": "9a...",
  "response": "17 * 23 is 391.",
  "model": "MiniMax-M2.5",
  "duration_ms": 1234,
  "tool_calls": [
    {"name": "calculate", "args": {"expression": "17 * 23"}, "result": "391"}
  ]
}
```

```bash
# list recent runs
curl http://localhost:8000/api/v1/admin/runs?limit=5

# fetch one run by id
curl http://localhost:8000/api/v1/admin/runs/<run_id>

# health
curl http://localhost:8000/health
```

---

## How to read the logs

Logs are structured JSON, one event per line. To follow the API container:

```bash
docker compose logs -f api
```

What to watch for:

- `agent.request_received` — a request arrived.
- `agent.llm_call_started` — the LLM call is about to fire.
- `agent.tool_call` — the agent is running a tool.
- `agent.llm_call_followup` — the second LLM call after a tool round.
- `agent.request_completed` — final status and `duration_ms`.
- `agent.failed` or `agent.retry_exhausted` — something went wrong; the `run_id` field lets you fetch the full record from the admin endpoint.

API keys are never logged.

---

## How to inspect the database

The DB container exposes Postgres only on `127.0.0.1:5432`. To open a psql shell against it:

```bash
docker compose exec db psql -U postgres -d agentdb
```

A useful starter query:

```sql
SELECT id, status, duration_ms, user_input, created_at
FROM agent_runs
ORDER BY created_at DESC
LIMIT 5;
```

---

## Running the tests

The tests mock the LLM, so they do not need a working MiniMax key. They do need the `db` container running.

```bash
docker compose exec api pytest -v
```

The test suite creates a separate `agentdb_test` database inside the same Postgres container and truncates between tests; your real `agent_runs` table is left alone.

---

## Troubleshooting

**"Port 8000 already in use"**
Something else on your machine is on port 8000. Stop it, or change the host-side port in `docker-compose.yml` (e.g. `"8001:8000"`) and use that port instead.

**"Port 5432 already in use"**
You have a local Postgres running. Either stop it (`brew services stop postgresql` / `sudo systemctl stop postgresql`) or change the host-side port in `docker-compose.yml` (e.g. `"127.0.0.1:5433:5432"`).

**"MiniMax API key error" / "401 Unauthorized from MiniMax"**
Your `MINIMAX_API_KEY` in `.env` is missing, wrong, or expired. Get a fresh key from <https://platform.minimax.io> and update `.env`. After editing `.env`, restart with `docker-compose up --build`.

**"MiniMax returned 400: temperature out of range"**
MiniMax requires `(0.0, 1.0]`. The app already clamps invalid values, but if you set `LLM_TEMPERATURE=0` you will hit this — change it to a small positive value like `0.1` and restart.

**"Docker daemon not running"**
Open Docker Desktop and wait until the status icon says "Docker Desktop is running" (or `systemctl start docker` on Linux). Then re-run `docker-compose up --build`.

**"Container exits immediately"**
Run `docker-compose logs api` to see the actual error. The most common cause is a missing `MINIMAX_API_KEY` paired with an old container image — make sure `.env` exists in the project root before you start.

**"Tests fail with connection refused"**
The `db` container is not running. Start the stack first (`docker-compose up -d`), then run `docker-compose exec api pytest -v`.

---

## What's intentionally NOT included

These were left out on purpose to keep the MVP focused. They are good follow-ons for later phases:

- **Authentication.** No API key, no JWT, no rate limiting on the chat endpoint. Add an auth middleware if you put this on the internet.
- **Multi-agent orchestration / planning loops.** The agent runs at most one tool round-trip per request.
- **Streaming responses.** All responses are returned as one JSON object.
- **Message queues** (Redis, Celery, RabbitMQ, etc.). The chat endpoint is fully synchronous from the client's point of view.
- **Frontend / HTML admin page.** The admin endpoints return JSON. Build a UI on top if you want one.
- **Deployment scripts / CI / monitoring.** No Terraform, no GitHub Actions, no Prometheus. The repo only covers local dev.
- **Database migrations** (Alembic). The schema is small and lives in `init.sql`; that's enough for an MVP.

---

## Tech choices and why

**FastAPI** — async-native, built on Starlette and Pydantic, gives you OpenAPI/Swagger for free. It is the right framework when the workload is I/O-bound (LLM calls, DB reads), which describes most agent backends.

**Async SQLAlchemy 2.0 with asyncpg** — the new `select()` style and async sessions let the API serve many concurrent requests without blocking, which matters when each request spends seconds waiting on an LLM. asyncpg is the fastest Postgres driver for asyncio.

**Postgres for logging instead of a log file** — every agent run is queryable. A hiring client can ask "what failed yesterday" or "which conversation hit the retry-exhausted path" and answer it with one SQL query. JSONB columns hold the tool calls and token usage cheaply without rigid schemas.

**tenacity for retry** — exponential backoff, retry policies, and per-exception-type rules are exactly what a flaky upstream API needs. Three attempts with `1s, 2s, 4s` waits, retrying only on transient errors (`APITimeoutError`, `RateLimitError`, `APIConnectionError`, `InternalServerError`), never on `BadRequestError` / `AuthenticationError`. Build-it-yourself retry loops always end up wrong.

**Docker + docker-compose** — anyone can run this stack with one command on any machine. The Postgres healthcheck guarantees the API only starts when the database is actually ready, which prevents the classic "first request after `up` crashes" problem.

**The OpenAI SDK pointed at MiniMax** — MiniMax exposes an OpenAI-compatible chat completions endpoint, so the same Python client works with no rewriting. This buys real portability: the day you want to point this at OpenAI proper, an Anthropic-compatible gateway, vLLM, or a local Ollama install, you change `base_url` + `api_key` + the model name and ship. The `MiniMaxProvider` class is a one-method facade so a future second provider is a copy-paste, not a refactor — no plugin system needed today.

---

## API reference

### `POST /api/v1/chat`

Request:
```json
{ "message": "string, required", "conversation_id": "uuid or null" }
```

Response 200:
```json
{
  "run_id": "uuid",
  "conversation_id": "uuid",
  "response": "string",
  "model": "MiniMax-M2.5",
  "duration_ms": 1432,
  "tool_calls": [
    {"name": "get_current_time", "args": {"timezone": "Asia/Tokyo"}, "result": "..."}
  ]
}
```

Response 500: `{"detail": {"detail": "error message", "run_id": "uuid"}}` — the `run_id` is always logged so you can fetch the failure from the admin endpoint.

### `GET /api/v1/admin/runs`

Query params: `limit` (1–100, default 20), `status`, `conversation_id`. Returns runs newest-first.

### `GET /api/v1/admin/runs/{run_id}`

Returns one run, or 404 if no such id.

### `GET /health`

Returns `{"status": "ok", "database": "connected"}` (200) or `{"status": "degraded", "database": "disconnected"}` (503).
