CREATE TABLE IF NOT EXISTS toxic_phrases (
    phrase_id TEXT PRIMARY KEY,
    phrase TEXT NOT NULL UNIQUE,
    intensity DOUBLE PRECISION NOT NULL CHECK (intensity BETWEEN 0 AND 1),
    tags JSONB NOT NULL DEFAULT '[]'::jsonb,
    source_url TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    embedding vector({{VECTOR_DIMENSIONS}}),
    embedding_model TEXT
);

CREATE INDEX IF NOT EXISTS idx_toxic_phrases_embedding_hnsw
    ON toxic_phrases USING hnsw (embedding vector_cosine_ops);
