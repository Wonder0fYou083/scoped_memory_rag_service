# Recruiting presentation

## One-sentence pitch

A standalone multi-tenant memory infrastructure service that extracts durable
facts from agent sessions, binds them to trusted user/game/teammate scopes, and
retrieves them through PostgreSQL/pgvector plus reranking without cross-scope
leakage.

## Evidence-backed résumé bullet

> Built a standalone multi-tenant long-term memory service for conversational
> agents using Python, FastAPI, PostgreSQL, and pgvector, with scoped extraction,
> transactional slot deduplication, time-aware retrieval, and reranking; achieved
> 1.0 Recall@5 with zero forbidden-scope hits across 100 synthetic retrieval
> scenarios and 1.0 ms local PostgreSQL/pgvector p95 candidate-retrieval latency
> excluding external model-network latency.

Do not shorten the latency caveat. The 100-query live embedding + Qwen rerank
run measured 559 ms p95 and zero reranker failures; reranking improved Recall@1
from 0.78 to 0.90. The 120-case extraction run measured 1.473 s p95, 67,730
tokens, and an estimated $0.004424 at the recorded prices. Keep dataset sizes
beside metrics.

## Interview walkthrough

1. Start with the threat model: model output is untrusted and tenant scope is a
   hard filter.
2. Explain the slot key and why conflict updates preserve identity.
3. Show the PostgreSQL vector query and the event/session foreign key.
4. Explain why model work happens outside the finalization transaction.
5. Show the four-stage ablation, especially vector-only leakage versus hard scope.
6. End with limitations: synthetic data, process-local limiting, and the need for
   a job queue/shared limiter at higher scale.

Complete `PUBLISHING_CHECKLIST.md` before linking the repository from a résumé.
