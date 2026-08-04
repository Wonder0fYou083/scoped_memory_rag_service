CREATE TABLE IF NOT EXISTS game_slang (
    game_id TEXT NOT NULL,
    slang_id TEXT NOT NULL,
    term TEXT NOT NULL,
    meaning TEXT NOT NULL,
    category TEXT NOT NULL,
    category_label TEXT NOT NULL,
    chinese_name TEXT NOT NULL DEFAULT '',
    map_name TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT 'dataset',
    tags JSONB NOT NULL DEFAULT '[]'::jsonb,
    confidence DOUBLE PRECISION NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    importance DOUBLE PRECISION NOT NULL CHECK (importance BETWEEN 0 AND 1),
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    embedding vector({{VECTOR_DIMENSIONS}}),
    embedding_model TEXT,
    PRIMARY KEY (game_id, slang_id),
    UNIQUE (game_id, category, term)
);

CREATE INDEX IF NOT EXISTS idx_game_slang_game_category
    ON game_slang (game_id, category, term);
CREATE INDEX IF NOT EXISTS idx_game_slang_embedding_hnsw
    ON game_slang USING hnsw (embedding vector_cosine_ops);
