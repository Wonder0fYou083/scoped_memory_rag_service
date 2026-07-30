CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS memories (
    memory_id UUID PRIMARY KEY,
    user_id BIGINT NOT NULL CHECK (user_id > 0),
    scope TEXT NOT NULL CHECK (
        scope IN ('user_global', 'user_game', 'teammate_global', 'teammate_game')
    ),
    slot TEXT NOT NULL,
    game_id TEXT NOT NULL DEFAULT '',
    teammate_id BIGINT NOT NULL DEFAULT 0,
    value TEXT NOT NULL,
    content TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    importance DOUBLE PRECISION NOT NULL CHECK (importance BETWEEN 0 AND 1),
    source_event_ids JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    expires_at TIMESTAMPTZ,
    embedding vector({{VECTOR_DIMENSIONS}}),
    embedding_model TEXT,
    UNIQUE (user_id, scope, slot, game_id, teammate_id)
);

CREATE INDEX IF NOT EXISTS idx_memories_user_updated
    ON memories (user_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_memories_active
    ON memories (user_id, expires_at);
CREATE INDEX IF NOT EXISTS idx_memories_embedding_hnsw
    ON memories USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS conversation_sessions (
    owner_user_id BIGINT NOT NULL CHECK (owner_user_id > 0),
    session_id TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL,
    game_id TEXT,
    participants JSONB NOT NULL DEFAULT '[]'::jsonb,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'finalized')),
    created_at TIMESTAMPTZ NOT NULL,
    finalized_at TIMESTAMPTZ,
    extracted_count INTEGER,
    selected_count INTEGER,
    memory_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    PRIMARY KEY (owner_user_id, session_id)
);

CREATE TABLE IF NOT EXISTS conversation_events (
    owner_user_id BIGINT NOT NULL CHECK (owner_user_id > 0),
    event_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    speaker TEXT NOT NULL CHECK (speaker IN ('user', 'teammate', 'agent', 'system')),
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    speaker_ref TEXT,
    PRIMARY KEY (owner_user_id, event_id),
    FOREIGN KEY (owner_user_id, session_id)
        REFERENCES conversation_sessions (owner_user_id, session_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_conversation_events_session
    ON conversation_events (owner_user_id, session_id, created_at, event_id);
