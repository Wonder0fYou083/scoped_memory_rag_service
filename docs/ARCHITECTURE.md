# Architecture

## Boundaries

The API layer authenticates and validates transport data. `SessionMemoryService`
owns extraction policy and write orchestration. `RetrievalModeService` selects
the vector, shadow, or keyed read path. Repository implementations own
transactions and persistence, but never decide what an LLM claim means.

PostgreSQL is the production backend. SQLite is deliberately retained because it
makes local development and policy tests deterministic and dependency-light.

## Tables and foreign keys

### `schema_migrations`

| Column | Meaning |
|---|---|
| `version` | Applied migration number; primary key |
| `applied_at` | Database timestamp of application |

### `memories`

`memory_id` is the immutable UUID primary key. The logical identity is the
unique tuple `(user_id, scope, slot, game_id, teammate_id)`. Empty game and
teammate dimensions are stored as `''` and `0`, avoiding PostgreSQL/SQLite NULL
uniqueness semantics. `embedding` is a fixed-dimension pgvector value with an
HNSW cosine index. `expires_at` is nullable; a memory is active only while
`expires_at IS NULL OR expires_at > now`.

There is intentionally no foreign key from `source_event_ids` to conversation
events. Memories can be imported by the bulk endpoint and can outlive a retained
transcript. Evidence IDs are JSON provenance, not relational ownership.

### Keyed retrieval tables

`memory_route_aliases` maps `(user_id, normalized_query_hash, slot)` after a
high-confidence local classifier decision. It contains neither query text nor
memory content and is deleted with user data. Alias writes improve routing only;
the read path never creates a durable memory.

`game_knowledge_keys` and `game_slang_keys` map normalized title, term, tag,
taxonomy, map, and Chinese n-gram keys to public corpus rows. Priority records
the source strength, so exact titles and slang terms outrank taxonomy matches.
SQLite schema version 7 and PostgreSQL migration `005_keyed_retrieval.sql`
create and backfill these indexes.

### `conversation_sessions`

The composite primary key `(owner_user_id, session_id)` prevents one user's
session identifier from colliding with another user's identifier. Participants
are immutable trusted metadata stored as JSON. Finalization statistics and the
resulting memory IDs make retries observable and idempotent.

### `conversation_events`

The primary key `(owner_user_id, event_id)` makes stable event IDs idempotent.
The composite foreign key `(owner_user_id, session_id)` references the session
and uses `ON DELETE CASCADE`; deleting a user session therefore deletes its raw
transcript. Reusing an event ID with different content is rejected before SQL
insertion.

## Important SQL paths

- Slot upsert: `INSERT ... ON CONFLICT (user_id, scope, slot, game_id,
  teammate_id) DO UPDATE`. This preserves `memory_id` and `created_at` while
  changing the current fact and embedding.
- Vector retrieval: the `WHERE` clause first fixes `user_id`, expiry, game, and
  teammate compatibility. Only then does `ORDER BY embedding <=> query_vector`
  select candidates. `<=>` is pgvector cosine distance, so lower is better.
- Atomic finalization: the session row is locked with `FOR UPDATE`; the current
  ordered event IDs must equal the extraction snapshot; memory upserts and the
  transition to `finalized` commit in one transaction.
- Privacy deletion: memories and sessions are deleted in one transaction;
  session-event foreign keys cascade transcript deletion and route aliases are
  deleted in the same operation.
- Exact keyed retrieval: one parameterized lookup targets concrete
  `(user_id, scope, slot, game_id, teammate_id)` tuples and rechecks expiry.
- Public keyed retrieval: normalized query keys join the per-game key tables;
  source priority, number of matched keys, importance, confidence, and stable ID
  produce deterministic ordering.

The executable SQL is in
`src/scoped_memory/storage/postgres.py`; schema DDL is in
`src/scoped_memory/migrations/postgres/001_initial.sql` and
`src/scoped_memory/migrations/postgres/005_keyed_retrieval.sql`.

## Keyed routing and rollout

Rules recognize the stable personal slots first. If rules, learned aliases, and
public indexes all miss, a checksum-pinned local ONNX classifier can emit only
manifest-approved slot, public-key, and scope labels. It cannot emit user,
game, or teammate identifiers. Classification has a 100 ms default deadline;
timeout or failure falls back to at most five memories after the same hard scope
filter used by vector retrieval.

For exact personal matches, the most-specific compatible scope wins within each
slot: teammate-game, teammate-global, user-game, user-global. Trusted participant
metadata narrows named-teammate queries. Expired, wrong-user, wrong-game, and
unlisted-teammate memories cannot become candidates.

Rollout modes are:

- `vector`: existing embedding, cosine, and Qwen rerank behavior.
- `shadow`: return the vector result; on a configured sample, run keyed retrieval
  concurrently and expose sample, agreement, and keyed-latency stages.
- `keyed`: keyed result is authoritative and no embedding or reranking provider
  is called on the retrieval hot path. The local router asset is mandatory.

The service exports retrieval-mode, route-source, and per-stage latency counters.
Keep vector mode available for one rollback release and switch only after shadow
quality meets the target corpus thresholds.

## Retrieval math

Cosine similarity is

```text
cos(a,b) = (a · b) / (||a|| ||b||)
```

The Python fallback clamps it to `[-1,1]` and maps it into `[0,1]` with
`(cos + 1) / 2`. pgvector returns cosine distance `d = 1 - cos`; SQL therefore
uses `(2 - d) / 2` to obtain the same normalized score.

Recency uses exponential half-life decay:

```text
recency(age) = exp(-ln(2) × age_days / half_life_days)
```

With a 30-day half-life, the score is 1.0 now, 0.5 after 30 days, 0.25 after 60
days, and never becomes negative.

The final score is:

```text
0.65 semantic + 0.05 scope + 0.15 importance + 0.10 confidence + 0.05 recency
```

Scope is a hard authorization filter first and only a small ranking feature
afterward. The scientific ablation showed that the previous 0.15 scope weight
could over-promote a specific but semantically wrong teammate memory.

## Async and exception flow

FastAPI endpoints await extraction, embedding, and reranking providers. The
repositories are synchronous because their transactions are short and explicit;
`asyncio.to_thread` keeps those calls off the event loop. Provider `APIError`
becomes HTTP 502, authentication failures become 401/403, input/domain
`ValueError` becomes 422, and a changed event snapshot during finalization
becomes 409. Unhandled exceptions still propagate through FastAPI and are logged
by request middleware.

Reranking is the one deliberately degradable provider: when configured, failure
falls back to cosine scores and increments a metric. Extraction does not silently
degrade because inventing or losing durable facts is a write-side correctness
problem.
