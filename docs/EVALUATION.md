# Evaluation methodology

## Datasets

`benchmark/scientific_cases.py` deterministically generates 120 conversations:
25 examples for each of the four scopes (100 durable facts) and 20 transient
conversations that should produce no memory. Each durable case contains expected
scope, slot, canonical value, and a retrieval query.

`benchmark/data/eval_cases.json` is a smaller multilingual and adversarial
retrieval set. `benchmark/run_benchmark.py` is a 900-memory deterministic scale
smoke test.

## Extraction metrics

- Precision: expected canonical values found / all predicted memories.
- Recall: expected canonical values found / all expected memories.
- Scope accuracy: correct scopes among semantically matched values.
- Slot accuracy: exact canonical slots among semantically matched values.
- Latency: wall-clock time per provider extraction, including a schema-repair
  retry when needed.
- Tokens: provider-reported prompt and completion usage, accumulated across
  retries.
- Cost: calculated only when explicit cache-hit input, cache-miss input, and
  output prices per million tokens are passed. The result records the pricing
  source and effective date; the benchmark never guesses model prices.

The checked 2026-07-28 run processed all 120 cases: extraction precision and
recall 1.0, scope accuracy 1.0, slot accuracy 1.0, p50 1.271 s, p95 1.473 s,
and 67,730 tokens. Of 58,705 prompt tokens, 46,080 were cache hits and 12,625
were cache misses; 9,025 were output tokens. Using the recorded DeepSeek prices,
the estimated total was $0.004424, or $0.00003686 per session. These synthetic
sentences are intentionally clear, so the numbers are a regression baseline
rather than an estimate of production quality.

## Retrieval ablation

The same 100 expected memories are evaluated as:

1. Vector similarity only, deliberately without scope protection.
2. Vector similarity after hard user/game/teammate filtering.
3. Vector + hard scope + importance + time decay.
4. The final pipeline with reranking.

The saved result shows why scope filtering is a security boundary: the unsafe
vector-only baseline produced a 0.96 forbidden-hit rate, while every scoped
variant produced zero. Final Recall@1 and Recall@5 were both 1.0. Offline timing
excludes network providers and PostgreSQL I/O and must not be presented as a
production latency claim.

The checked live-provider run in
`benchmark/results/scientific_retrieval_live_latest.json` used
`text-embedding-v4` and `qwen3-rerank` for all 100 queries, with zero reranker
failures. Scope + importance + decay achieved Recall@1 0.78 and Recall@5 1.0;
reranking improved Recall@1 to 0.90 while preserving Recall@5 1.0 and zero
forbidden hits. End-to-end final retrieval p95 was 559 ms. With concurrency 10,
the run sustained 25.85 requests/s and measured 544 ms request p95. This path
uses an in-memory repository to isolate model latency; PostgreSQL is measured
separately below.

## Keyed retrieval gates

`benchmark/run_keyed_benchmark.py` evaluates 100 personal-memory queries against
all four scopes. Its release gates are Recall@1 1.0, zero forbidden-scope hits,
and warm p95 below 100 ms.

`benchmark/run_keyed_corpus_benchmark.py` opens the source SQLite database
read-only, backs it up to a temporary database, applies the current migration and
key-index code there, and queries every stored knowledge title and slang term.
The gates are knowledge Recall@1 at least 0.85, slang Recall@1 at least 0.95, and
warm p95 below 100 ms. This is a self-key index test, not evidence that unseen
paraphrases route correctly; production promotion still requires shadow traffic.

On the 2026-08-24 local corpus snapshot, 388 knowledge and 1,024 slang queries
achieved Recall@1 of 1.0 and 0.995 respectively, with 14.4 ms p95. The 100-query
personal benchmark achieved Recall@1 1.0, zero forbidden hits, and 0.41 ms p95.

## Reproducing

```bash
python benchmark/run_scientific_eval.py \
  --output benchmark/results/scientific_offline_latest.json

python benchmark/run_scientific_eval.py \
  --live-extraction \
  --cache-hit-price-per-million PRICE \
  --cache-miss-price-per-million PRICE \
  --output-price-per-million PRICE \
  --pricing-source URL \
  --pricing-as-of YYYY-MM-DD \
  --output benchmark/results/scientific_live_latest.json

python benchmark/run_scientific_eval.py \
  --live-retrieval \
  --output benchmark/results/scientific_retrieval_live_latest.json
```

Always re-check provider pricing before publishing a new run; the saved result
preserves the exact source URL and date used for its calculation.

PostgreSQL integration runs when `SCOPED_MEMORY_TEST_POSTGRES_URL` is set. CI
starts a real pgvector service and executes the same test.

`benchmark/run_postgres_benchmark.py` measures the database path separately from
external model latency. The checked local run over 100 memories/queries achieved
Recall@1/5 of 1.0, zero forbidden hits, 0.999 ms sequential p95, and 89.2 ms p95
when 100 requests were launched concurrently (about 1,011 requests/s). It used
real PostgreSQL/pgvector I/O but local deterministic embedding/reranking.
