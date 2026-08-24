# Scoped Memory RAG

English | [简体中文](README.zh-CN.md)

A deployable long-term memory service for conversational and voice agents.
DeepSeek extracts durable facts after a session; trusted metadata applies user,
game, and teammate scope. Retrieval can run in the existing Qwen vector mode,
a vector-free keyed mode, or shadow mode while the keyed path is evaluated.

```mermaid
flowchart LR
    A["Chat / voice agent"] --> B["Python SDK or REST API"]
    B --> C["Memory service"]
    C --> D["Extraction"]
    C --> E["Scope resolution"]
    C --> F["Deduplication / update"]
    C --> G["Retrieval / ranking"]
    C --> H["Lifecycle management"]
    D --> I["PostgreSQL + pgvector"]
    E --> I
    F --> I
    G --> I
    H --> I
```

See [Architecture](docs/ARCHITECTURE.md), [Design decisions](docs/DESIGN_DECISIONS.md),
and the [evaluation methodology](docs/EVALUATION.md) for the detailed reasoning.

![End-to-end demo](docs/demo.gif)

## Architecture

### Write path

1. The voice backend submits a trusted `ConversationSession` and its events.
2. `deepseek-v4-flash` emits semantic fields only; it cannot supply trusted IDs.
3. The service validates evidence and resolves IDs from session metadata.
4. Confidence/importance policy discards weak or transient facts.
5. Deterministic aliases canonicalize slots and values.
6. `text-embedding-v4` embeds accepted memories while vector rollback remains
   enabled. Keyed reads do not consume those embeddings.
7. PostgreSQL performs a transactional slot-upsert using identity
   `(user_id, scope, slot, game_id, teammate_id)` while preserving the original
   `memory_id` and `created_at` on updates. SQLite remains available for local
   development.

### Read path

`SCOPED_MEMORY_RETRIEVAL_MODE` selects `vector`, `shadow`, or `keyed`.
`shadow` is the rollout default: the vector result remains authoritative and a
sample of calls runs keyed retrieval concurrently for latency/agreement metrics.

The keyed hot path is:

1. Normalize the query and run deterministic slot/scope rules, followed by a
   local ONNX classifier only when rules and indexes do not resolve the query.
2. Look up personal memory by exact logical key
   `(user_id, scope, slot, game_id, teammate_id)`. More specific compatible
   scope wins: teammate-game, teammate-global, user-game, then user-global.
3. Query precomputed normalized-key indexes for game knowledge and slang.
4. On an unresolved personal query, return at most five already eligible
   memories. A high-confidence classifier result may store a per-user
   query-hash-to-slot alias; a read never creates or changes durable memory.
5. Format prompt context without embedding, cosine scanning, or remote reranking.

Named teammate routing uses trusted session participants. A display name or
`speaker_ref` found in the query narrows teammate keys; user, game, teammate,
expiry, and token-bound identity checks remain hard filters.

The vector rollback path is:

1. Hard filters enforce token-bound user identity, expiration, game, and teammate
   compatibility.
2. Cosine similarity selects Semantic Top-N candidates.
3. `qwen3-rerank` rescores only those eligible candidates.
4. The final score combines semantic relevance, scope specificity, importance,
   confidence, and exponentially decayed recency:

   `S = 0.65·semantic + 0.05·scope + 0.15·importance + 0.10·confidence + 0.05·recency`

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
POSTGRES_PASSWORD=<strong-database-password>
```

Run with Docker:

```bash
docker compose up --build -d
curl http://localhost:8080/health/ready
```

PostgreSQL and pgvector start in the same Compose project; data is stored in the
`scoped-memory-postgres` volume. Put a TLS
reverse proxy or private service mesh in front of port 8080 in production.

Local installation is also supported:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
scoped-memory-api serve
```

Install `.[dev,router]` instead when loading the ONNX classifier locally.

The CLI automatically loads the project `.env`. OpenAPI is available at `/docs`.

### Python SDK

```python
from scoped_memory import MemoryClient

async with MemoryClient(
    base_url="https://memory.example.com",
    api_key=user_access_token,
) as client:
    context = await client.retrieve(
        user_id=105,  # omit when the token is bound to user 105
        game_id=10,
        teammate_ids=[250],
        query="How should I coordinate with Bill?",
    )
```

`MemoryClient` includes explicit timeouts, bounded exponential retries for
transient failures, managed-session helpers, and privacy deletion. Complete chat
and voice integrations are in [`examples/chat_agent.py`](examples/chat_agent.py)
and [`examples/voice_agent.py`](examples/voice_agent.py).

## Connect a voice agent

This service owns the complete **memory lifecycle**: it persists the live
conversation, derives retrieval scope from the session, returns prompt-ready
context, and extracts durable memory when the call ends. Your existing voice
backend continues to own audio, speech-to-text, its conversational model, and
text-to-speech.

The runtime loop is:

```text
call starts -> create memory session
user speaks -> send turn -> receive prompt_messages -> call your agent model
agent replies -> record reply
call ends -> finalize session -> DeepSeek extracts/upserts durable memories
```

The master key stays only in your trusted backend. Mint a short-lived token for
the authenticated end user:

```bash
curl http://localhost:8080/v1/auth/token \
  -H "Authorization: Bearer $SCOPED_MEMORY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"user_id":105,"ttl_seconds":900}'
```

Use the returned `access_token` for every call below. Its `sub` claim is the
authoritative user ID.

### 1. Start the call

```bash
curl http://localhost:8080/v1/agent/sessions \
  -H "Authorization: Bearer $USER_ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id":"call-123",
    "game_id":"cod",
    "participants":[
      {"speaker_ref":"bill","user_id":250,"display_name":"Bill"}
    ]
  }'
```

`session_id` and timestamps may be omitted; the server will generate them.

### 2. Send recognized speech and retrieve memory in one request

```bash
curl http://localhost:8080/v1/agent/sessions/call-123/turn \
  -H "Authorization: Bearer $USER_ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "event_id":"stt-event-1",
    "speaker":"user",
    "content":"Which role should I play?"
  }'
```

Prepend the returned `prompt_messages` array to the messages sent to your agent
model. It is empty when retrieval abstains. The endpoint records the inbound
event and automatically uses the session's authenticated user, game, and
teammates for hard filtering.

### 3. Record the agent's generated reply

```bash
curl http://localhost:8080/v1/agent/sessions/call-123/events \
  -H "Authorization: Bearer $USER_ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "event_id":"agent-event-1",
    "speaker":"agent",
    "content":"You usually prefer the sniper role."
  }'
```

Repeat steps 2 and 3 for each turn. Use stable event IDs when retrying; identical
retries are idempotent, while reuse with different content is rejected.

### 4. End the call

```bash
curl http://localhost:8080/v1/agent/sessions/call-123/finalize \
  -H "Authorization: Bearer $USER_ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{}'
```

Finalization is idempotent. DeepSeek sees the server-stored transcript, while
trusted IDs still come only from the authenticated session. The older bulk
`/v1/sessions/finalize` and direct `/v1/memories/retrieve` endpoints remain
available for backends that already manage their own transcript.

## API surface

| Method | Path | Scope/purpose |
|---|---|---|
| `POST` | `/v1/auth/token` | Master key; issue a user token |
| `POST` | `/v1/agent/sessions` | `memory:write`; create a managed call |
| `GET` | `/v1/agent/sessions/{id}` | `memory:read`; inspect call status |
| `POST` | `/v1/agent/sessions/{id}/turn` | read + write; record input and retrieve context |
| `POST` | `/v1/agent/sessions/{id}/events` | `memory:write`; record agent/teammate output |
| `POST` | `/v1/agent/sessions/{id}/finalize` | `memory:write`; extract once at call end |
| `POST` | `/v1/sessions/finalize` | `memory:write`; extract/upsert |
| `POST` | `/v1/memories/retrieve` | `memory:read`; retrieve context |
| `GET` | `/v1/memories` | `memory:read`; list memories |
| `GET` | `/v1/memories/export` | `memory:read`; user data export |
| `PATCH` | `/v1/memories/{id}` | `memory:write`; correct/expire memory |
| `DELETE` | `/v1/memories/{id}` | `memory:delete`; delete one |
| `DELETE` | `/v1/memories` | `memory:delete`; confirmed delete-all |
| `DELETE` | `/v1/user-data` | `memory:delete`; delete memories, sessions, and transcripts |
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
Deleting all user data requires
`{"confirmation":"DELETE ALL USER DATA"}`.

## Operations

For PostgreSQL, use your managed-database snapshot facility or `pg_dump`. The
following CLI command is the SQLite development-backend backup:

```bash
scoped-memory-api backup --output backups/memory-$(date +%F).sqlite3
```

Issue a token locally for diagnostics:

```bash
scoped-memory-api issue-token --user-id 105 --scope memory:read
```

PostgreSQL migrations are packaged SQL files tracked in `schema_migrations`;
SQLite schema changes use `PRAGMA user_version`. Request logs are JSON and
include request IDs, status, and latency. `/metrics` exposes request counters,
retrieval mode/route/stage latency totals, and reranker fallback counts. Rate
limiting defaults to 600 requests per minute per authenticated principal.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DEEPSEEK_MODEL` | `deepseek-v4-flash` | Extraction model |
| `DASHSCOPE_EMBEDDING_MODEL` | `text-embedding-v4` | Dense embedding model |
| `DASHSCOPE_RERANK_MODEL` | `qwen3-rerank` | Qwen text reranker |
| `DASHSCOPE_BASE_URL` | `.../compatible-mode/v1` | Embedding API base |
| `DASHSCOPE_RERANK_BASE_URL` | `.../compatible-api/v1` | `qwen3-rerank` API base; set a workspace URL when required by your account |
| `SCOPED_MEMORY_API_KEY` | required | Master backend key |
| `SCOPED_MEMORY_JWT_SECRET` | required | HS256 signing key, 32+ characters |
| `SCOPED_MEMORY_JWT_ISSUER` | `scoped-memory-rag` | Required token issuer |
| `SCOPED_MEMORY_JWT_AUDIENCE` | `voice-agent` | Required token audience |
| `SCOPED_MEMORY_REQUESTS_PER_MINUTE` | `600` | Per-principal rate limit |
| `SCOPED_MEMORY_DATABASE` | `data/scoped_memory.sqlite3` | SQLite path |
| `SCOPED_MEMORY_DATABASE_URL` | unset | PostgreSQL URL; takes precedence over SQLite |
| `POSTGRES_PASSWORD` | `change-me` | Compose-only PostgreSQL password; change in production |
| `SCOPED_MEMORY_HALF_LIFE_DAYS` | `30` | Recency half-life |
| `SCOPED_MEMORY_ALLOW_RERANK_FALLBACK` | `true` | Use cosine if Qwen rerank fails |
| `SCOPED_MEMORY_OFFLINE` | `false` | Local retrieval providers for development |
| `SCOPED_MEMORY_RETRIEVAL_MODE` | `shadow` | `vector`, `shadow`, or vector-free `keyed` |
| `SCOPED_MEMORY_ROUTER_MODEL_PATH` | unset | Pinned local ONNX router directory; required by `keyed` mode |
| `SCOPED_MEMORY_ROUTER_CONFIDENCE` | `0.85` | Minimum classifier confidence and alias-learning threshold |
| `SCOPED_MEMORY_ROUTER_TIMEOUT_MS` | `100` | Hard classifier deadline before safe fallback |
| `SCOPED_MEMORY_KEYED_FALLBACK_CAP` | `5` | Maximum eligible personal memories on a route miss |
| `SCOPED_MEMORY_SHADOW_SAMPLE_RATE` | `0.10` | Fraction of shadow requests compared with keyed retrieval |

### Install the local router

The model is a pinned external deployment asset rather than a repository binary.
Its archive must contain `manifest.json`, `model.onnx`, and `tokenizer.json`; the
manifest contract is shown in
[`docs/router-manifest.example.json`](docs/router-manifest.example.json). Install
and verify it explicitly:

```bash
python scripts/install_router_model.py \
  --url https://artifacts.example.com/scoped-memory-router.zip \
  --sha256 <archive-sha256> \
  --output /opt/scoped-memory/router
export SCOPED_MEMORY_ROUTER_MODEL_PATH=/opt/scoped-memory/router
```

For Docker, provide `ROUTER_MODEL_URL` and `ROUTER_ARCHIVE_SHA256` as Compose
build arguments and set `SCOPED_MEMORY_ROUTER_MODEL_PATH` to
`/opt/scoped-memory/router`. Both the archive checksum and the model checksum in
its manifest are verified before the service loads the classifier.

## Validation

```bash
pytest -q
python benchmark/run_keyed_benchmark.py
python benchmark/run_keyed_corpus_benchmark.py
python benchmark/run_benchmark.py --users 100
python benchmark/run_eval.py --live
python benchmark/run_scientific_eval.py
# Optional paid/provider runs:
python benchmark/run_scientific_eval.py --live-extraction
python benchmark/run_scientific_eval.py --live-retrieval
```

Tests cover persistence, migrations/backups, token binding and expiry, rate
limits, lifecycle/export/delete, reindexing, prompt injection, forged IDs,
ambiguous teammates, provider corruption, abstention, and end-to-end HTTP use.

The deterministic 900-memory baseline is recorded in
`benchmark/results/offline_latest.json`. The multilingual/adversarial dataset is
`benchmark/data/eval_cases.json`; use `--live` to measure actual Qwen quality and
network latency.

The keyed personal benchmark covers 100 scoped queries and must report Recall@1
of 1.0, zero forbidden-scope hits, and warm p95 below 100 ms. The corpus benchmark
uses a read-only backup into a temporary database and checks every stored title
and slang term. On the current local runs, personal p95 was 0.41 ms; the 388
knowledge and 1,024 slang queries achieved Recall@1 of 1.0 and 0.995 with 14.4 ms
p95. The corpus sweep validates exact/index keys, not paraphrase generalization.
These are local snapshots, not a production SLA; validate p95 and shadow quality
on deployment traffic before switching from `shadow` to `keyed`.

The checked live Qwen evaluation in `benchmark/results/live_eval_latest.json`
achieved Recall@1/3 of 1.0, abstention accuracy of 1.0, zero forbidden hits, and
318 ms p95 retrieval latency across the 13 multilingual/adversarial queries.

The 120-case scientific run is recorded in
`benchmark/results/scientific_live_latest.json`. Across 100 durable and 20
transient synthetic sessions, measured extraction precision and recall were
1.0, scope and slot accuracy were 1.0, extraction p95 was 1.473 s, and 67,730
tokens cost an estimated $0.004424 at the recorded 2026-07-28 prices. The
100-query live-provider run used `text-embedding-v4` plus `qwen3-rerank` with
zero reranker failures: reranking improved Recall@1 from 0.78 to 0.90, Recall@5
was 1.0, forbidden-scope hits were zero, and final retrieval p95 was 559 ms.
These are synthetic benchmark results, not production-SLA claims; exact metric
definitions and limitations are in [docs/EVALUATION.md](docs/EVALUATION.md).

Before publishing, complete [PUBLISHING_CHECKLIST.md](PUBLISHING_CHECKLIST.md).
The repository cannot determine company ownership or grant publication rights.
For requirement-by-requirement evidence, see the
[completion audit](docs/COMPLETION_AUDIT.md). For an interview-ready narrative
and infrastructure learning sequence, see
[Recruiting presentation](docs/RECRUITING.md),
[中文学习指南](docs/LEARNING_GUIDE.zh-CN.md), and the
[核心函数逐行导读](docs/CORE_WALKTHROUGH.zh-CN.md).
