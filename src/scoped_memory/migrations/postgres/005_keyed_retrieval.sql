CREATE TABLE IF NOT EXISTS memory_route_aliases (
    user_id BIGINT NOT NULL CHECK (user_id > 0),
    query_hash TEXT NOT NULL,
    slot TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (user_id, query_hash, slot)
);

CREATE INDEX IF NOT EXISTS idx_memory_route_alias_lookup
    ON memory_route_aliases (user_id, query_hash, confidence DESC);

CREATE TABLE IF NOT EXISTS game_knowledge_keys (
    game_id TEXT NOT NULL,
    normalized_key TEXT NOT NULL,
    knowledge_id TEXT NOT NULL,
    source TEXT NOT NULL,
    priority INTEGER NOT NULL,
    PRIMARY KEY (game_id, normalized_key, knowledge_id, source),
    FOREIGN KEY (game_id, knowledge_id)
        REFERENCES game_knowledge (game_id, knowledge_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_game_knowledge_key_lookup
    ON game_knowledge_keys (game_id, normalized_key, priority DESC);

CREATE TABLE IF NOT EXISTS game_slang_keys (
    game_id TEXT NOT NULL,
    normalized_key TEXT NOT NULL,
    slang_id TEXT NOT NULL,
    source TEXT NOT NULL,
    priority INTEGER NOT NULL,
    PRIMARY KEY (game_id, normalized_key, slang_id, source),
    FOREIGN KEY (game_id, slang_id)
        REFERENCES game_slang (game_id, slang_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_game_slang_key_lookup
    ON game_slang_keys (game_id, normalized_key, priority DESC);
