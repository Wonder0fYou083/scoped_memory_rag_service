# Scoped Memory RAG

English | [简体中文](README.zh-CN.md)

A deployable long-term memory service for conversational and voice agents.
DeepSeek extracts durable facts after a session; trusted metadata applies user,
game, and teammate scope; Qwen embedding/reranking retrieves safe context for a
future agent turn.

## Architecture

### Write path

1. The voice backend submits a trusted `ConversationSession` and its events.
2. `deepseek-v4-flash` emits semantic fields only; it cannot supply trusted IDs.
3. The service validates evidence and resolves IDs from session metadata.
4. Confidence/importance policy discards weak or transient facts.
5. Deterministic aliases canonicalize slots and values.
6. `text-embedding-v4` embeds accepted memories.
7. SQLite slot-upsert stores identity
   `(user_id, scope, slot, game_id, teammate_id)` while preserving the original
   `memory_id` and `created_at` on updates.

### Read path

1. Hard filters enforce token-bound user identity, expiration, game, and teammate
   compatibility.
2. Cosine similarity selects Semantic Top-N candidates.
3. `qwen3-rerank` rescores only those eligible candidates.
4. The final score combines semantic relevance, scope specificity, importance,
   confidence, and exponentially decayed recency:

   `S = 0.50·semantic + 0.15·scope + 0.15·importance + 0.10·confidence + 0.10·recency`

5. Results below `min_score` are rejected. Final Top-K is returned as untrusted
   JSON memory data suitable for an agent system/developer prompt.

## Fastest deployment

Copy the environment template and configure secrets:

```bash
cp .env.example .env
openssl rand -hex 32  # use one output for SCOPED_MEMORY_API_KEY
openssl rand -hex 32  # use a different output for SCOPED_MEMORY_JWT_SECRET
```

Required production values:

```dotenv
DEEPSEEK_API_KEY=...
DASHSCOPE_API_KEY=...
SCOPED_MEMORY_API_KEY=<master-backend-key>
SCOPED_MEMORY_JWT_SECRET=<different-64-character-secret>
SCOPED_MEMORY_AUTH_REQUIRED=true
```

Run with Docker:

```bash
docker compose up --build -d
curl http://localhost:8080/health/ready
```

The database is stored in the `scoped-memory-data` Docker volume. Put a TLS
reverse proxy or private service mesh in front of port 8080 in production.

Local installation is also supported:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
scoped-memory-api serve
```

The CLI automatically loads the project `.env`. OpenAPI is available at `/docs`.

## Voice-agent connection flow

The master key stays only in your trusted voice backend. For each end user, mint
a short-lived access token:

```bash
curl http://localhost:8080/v1/auth/token \
  -H "Authorization: Bearer $SCOPED_MEMORY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"user_id":105,"ttl_seconds":900}'
```

Use the returned `access_token` for that user's calls. The token `sub` claim is
the authoritative user ID; clients cannot retrieve another user's memories by
changing JSON fields.

At session end:

```bash
curl http://localhost:8080/v1/sessions/finalize \
  -H "Authorization: Bearer $USER_ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "session": {
      "session_id": "call-123",
      "started_at": "2026-07-27T10:00:00+00:00",
      "game_id": "cod",
      "participants": [
        {"speaker_ref":"bill","user_id":250,"display_name":"Bill"}
      ]
    },
    "events": [
      {
        "event_id":"event-1",
        "session_id":"call-123",
        "speaker":"user",
        "content":"I prefer playing sniper with Bill.",
        "created_at":"2026-07-27T10:01:00+00:00"
      }
    ]
  }'
```

Before an agent turn:

```bash
curl http://localhost:8080/v1/memories/retrieve \
  -H "Authorization: Bearer $USER_ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "text":"Which role should I suggest?",
    "game_id":"cod",
    "teammate_ids":[250],
    "semantic_top_n":20,
    "top_k":5,
    "min_score":0.35
  }'
```

Inject the returned `context` string into the voice agent's protected prompt. An
empty context means the memory service abstained.

## API surface

| Method | Path | Scope/purpose |
|---|---|---|
| `POST` | `/v1/auth/token` | Master key; issue a user token |
| `POST` | `/v1/sessions/finalize` | `memory:write`; extract/upsert |
| `POST` | `/v1/memories/retrieve` | `memory:read`; retrieve context |
| `GET` | `/v1/memories` | `memory:read`; list memories |
| `GET` | `/v1/memories/export` | `memory:read`; user data export |
| `PATCH` | `/v1/memories/{id}` | `memory:write`; correct/expire memory |
| `DELETE` | `/v1/memories/{id}` | `memory:delete`; delete one |
| `DELETE` | `/v1/memories` | `memory:delete`; confirmed delete-all |
| `POST` | `/v1/memories/reindex` | `memory:write`; persist new embeddings |
| `GET` | `/health/live` | Process liveness |
| `GET` | `/health/ready` | Database readiness |
| `GET` | `/metrics` | Master key; Prometheus text metrics |

To mint a token with deletion permission, request scopes explicitly:

```json
{"user_id":105,"scopes":["memory:read","memory:write","memory:delete"]}
```

Delete-all requires the body
`{"confirmation":"DELETE ALL MEMORIES"}`.

## Operations

Create a transactionally consistent backup without stopping the API:

```bash
scoped-memory-api backup --output backups/memory-$(date +%F).sqlite3
```

Issue a token locally for diagnostics:

```bash
scoped-memory-api issue-token --user-id 105 --scope memory:read
```

SQLite schema changes use `PRAGMA user_version`; the service refuses to open a
database newer than the version supported by its code. Request logs are JSON and
include request IDs, status, and latency. `/metrics` exposes request counters,
latency totals, and reranker fallback counts. Rate limiting defaults to 600
requests per minute per authenticated principal.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DEEPSEEK_MODEL` | `deepseek-v4-flash` | Extraction model |
| `DASHSCOPE_EMBEDDING_MODEL` | `text-embedding-v4` | Dense embedding model |
| `DASHSCOPE_RERANK_MODEL` | `qwen3-rerank` | Qwen text reranker |
| `DASHSCOPE_BASE_URL` | Beijing shared URL | Embedding/rerank API base |
| `SCOPED_MEMORY_API_KEY` | required | Master backend key |
| `SCOPED_MEMORY_JWT_SECRET` | required | HS256 signing key, 32+ characters |
| `SCOPED_MEMORY_JWT_ISSUER` | `scoped-memory-rag` | Required token issuer |
| `SCOPED_MEMORY_JWT_AUDIENCE` | `voice-agent` | Required token audience |
| `SCOPED_MEMORY_REQUESTS_PER_MINUTE` | `600` | Per-principal rate limit |
| `SCOPED_MEMORY_DATABASE` | `data/scoped_memory.sqlite3` | SQLite path |
| `SCOPED_MEMORY_HALF_LIFE_DAYS` | `30` | Recency half-life |
| `SCOPED_MEMORY_ALLOW_RERANK_FALLBACK` | `true` | Use cosine if Qwen rerank fails |
| `SCOPED_MEMORY_OFFLINE` | `false` | Local retrieval providers for development |

## Validation

```bash
pytest -q
python benchmark/run_benchmark.py --users 100
python benchmark/run_eval.py --live
```

Tests cover persistence, migrations/backups, token binding and expiry, rate
limits, lifecycle/export/delete, reindexing, prompt injection, forged IDs,
ambiguous teammates, provider corruption, abstention, and end-to-end HTTP use.

The deterministic 900-memory baseline is recorded in
`benchmark/results/offline_latest.json`. The multilingual/adversarial dataset is
`benchmark/data/eval_cases.json`; use `--live` to measure actual Qwen quality and
network latency.

The checked live Qwen evaluation in `benchmark/results/live_eval_latest.json`
achieved Recall@1/3 of 1.0, abstention accuracy of 1.0, zero forbidden hits, and
318 ms p95 retrieval latency across the 13 multilingual/adversarial queries.

SQLite is intended for a single API replica. For horizontal scaling, implement
the existing `MemoryRepository` protocol with PostgreSQL/pgvector and use a
shared rate limiter such as Redis; extraction and retrieval orchestration do not
need to change.
