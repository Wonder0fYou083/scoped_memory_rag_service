# Design decisions

## Trusted scope does not come from the model

DeepSeek may emit semantic fields only. User IDs, game IDs, teammate IDs, and
session ownership are resolved from authenticated session metadata. Unknown
evidence IDs fail extraction; teammate ambiguity drops only the unsafe candidate.

## Hard filters precede approximate relevance

Tenant and scope checks are authorization constraints, not ranking preferences.
PostgreSQL includes them in the vector SQL `WHERE` clause, preventing forbidden
rows from reaching HNSW candidate selection or the external reranker.

## A slot is current state, not an append-only diary

The logical key is `(user, scope, slot, game, teammate)`. Repeating the key
updates the fact while retaining stable identity and creation time. Evidence and
`updated_at` describe the latest accepted version. An audit-history table can be
added later without changing current retrieval semantics.

## Finalization separates expensive work from the transaction

Calling an LLM while holding a database lock would harm throughput and make
failures difficult to recover. The service extracts, validates, canonicalizes,
and embeds first. It then opens a short transaction, verifies the event snapshot,
upserts all memories, and marks the session finalized atomically.

## PostgreSQL is production; SQLite is development

PostgreSQL supplies row locks, multi-process concurrency, server-side vector
search, and operational tooling. SQLite supplies a fast zero-service developer
loop. Both implement the same repository contract, and policy tests use the
in-memory repository where persistence behavior is irrelevant.

## SDK retries require stable IDs

The SDK retries transient 429/502/503/504 and transport failures. Session,
event, turn, and finalize operations are safe only because callers provide stable
session/event IDs and the server rejects conflicting reuse. A generated event ID
must not be used when the caller intends to retry after an unknown outcome.

## Current limitations

- The rate limiter is process-local; multiple replicas require Redis or gateway
  enforcement.
- The master key is deployment-wide. Production agents should exchange it for
  short-lived, user-bound JWTs rather than distribute the master credential.
- HNSW dimensions are fixed at first migration and must match the configured
  embedding model.
- Provider extraction is synchronous from the caller's perspective. High-volume
  deployments may move finalization behind a durable job queue.
- Synthetic benchmarks validate controlled behavior, not real-user usefulness
  or a production SLA.
