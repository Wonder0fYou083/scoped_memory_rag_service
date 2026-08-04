CREATE TABLE IF NOT EXISTS game_knowledge (
    game_id TEXT NOT NULL,
    knowledge_id TEXT NOT NULL,
    category TEXT NOT NULL,
    subcategory TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    source TEXT NOT NULL,
    source_url TEXT NOT NULL,
    author TEXT NOT NULL DEFAULT '',
    publish_date TEXT NOT NULL DEFAULT '',
    tags JSONB NOT NULL DEFAULT '[]'::jsonb,
    classification_confidence DOUBLE PRECISION NOT NULL
        CHECK (classification_confidence BETWEEN 0 AND 1),
    importance DOUBLE PRECISION NOT NULL DEFAULT 0.7
        CHECK (importance BETWEEN 0 AND 1),
    classification_reason TEXT NOT NULL DEFAULT '',
    stats JSONB NOT NULL DEFAULT '{}'::jsonb,
    seed_keyword TEXT NOT NULL DEFAULT '',
    genre_hint TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    embedding vector({{VECTOR_DIMENSIONS}}),
    embedding_model TEXT,
    PRIMARY KEY (game_id, knowledge_id),
    UNIQUE (game_id, source_url)
);

CREATE INDEX IF NOT EXISTS idx_game_knowledge_game_category
    ON game_knowledge (game_id, category, subcategory);
CREATE INDEX IF NOT EXISTS idx_game_knowledge_embedding_hnsw
    ON game_knowledge USING hnsw (embedding vector_cosine_ops);
