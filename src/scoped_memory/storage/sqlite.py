from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime
from pathlib import Path
from threading import RLock
from uuid import uuid4

from scoped_memory.models import (
    ConversationEvent,
    ConversationSession,
    FinalizationCommit,
    ManagedConversationSession,
    MemoryCandidate,
    MemoryKey,
    MemoryScope,
    PreparedMemory,
    SessionParticipant,
    SessionStatus,
    SpeakerType,
    StoredGameKnowledge,
    StoredGameSlang,
    StoredToxicPhrase,
    StoredMemory,
)
from scoped_memory.retrieval.keying import knowledge_index_keys, slang_index_keys
from scoped_memory.storage.base import (
    IndexedGameKnowledgeMatch,
    IndexedGameSlangMatch,
)


def _serialize_datetime(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


class SQLiteMemoryRepository:
    """Durable slot-upsert repository using only the Python standard library."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._lock = RLock()
        self._migrate()

    def _migrate(self) -> None:
        with self._connection:
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA foreign_keys=ON")
            version = int(
                self._connection.execute("PRAGMA user_version").fetchone()[0]
            )
            if version > 7:
                raise RuntimeError(
                    f"database schema version {version} is newer than supported version 7"
                )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL CHECK (user_id > 0),
                    scope TEXT NOT NULL,
                    slot TEXT NOT NULL,
                    game_id TEXT NOT NULL DEFAULT '',
                    teammate_id INTEGER NOT NULL DEFAULT 0,
                    value TEXT NOT NULL,
                    content TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    importance REAL NOT NULL,
                    source_event_ids TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    expires_at TEXT,
                    embedding TEXT NOT NULL DEFAULT '[]',
                    embedding_model TEXT,
                    UNIQUE(user_id, scope, slot, game_id, teammate_id)
                )
                """
            )
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_user ON memories(user_id)"
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_sessions (
                    owner_user_id INTEGER NOT NULL CHECK (owner_user_id > 0),
                    session_id TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    game_id TEXT,
                    participants TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL,
                    finalized_at TEXT,
                    extracted_count INTEGER,
                    selected_count INTEGER,
                    memory_ids TEXT NOT NULL DEFAULT '[]',
                    PRIMARY KEY(owner_user_id, session_id)
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_events (
                    owner_user_id INTEGER NOT NULL CHECK (owner_user_id > 0),
                    event_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    speaker TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    speaker_ref TEXT,
                    PRIMARY KEY(owner_user_id, event_id),
                    FOREIGN KEY(owner_user_id, session_id)
                        REFERENCES conversation_sessions(owner_user_id, session_id)
                        ON DELETE CASCADE
                )
                """
            )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversation_events_session
                ON conversation_events(owner_user_id, session_id, created_at)
                """
            )
            self._connection.execute(
                """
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
                    tags TEXT NOT NULL DEFAULT '[]',
                    classification_confidence REAL NOT NULL
                        CHECK (classification_confidence >= 0
                            AND classification_confidence <= 1),
                    importance REAL NOT NULL DEFAULT 0.7
                        CHECK (importance >= 0 AND importance <= 1),
                    classification_reason TEXT NOT NULL DEFAULT '',
                    stats TEXT NOT NULL DEFAULT '{}',
                    seed_keyword TEXT NOT NULL DEFAULT '',
                    genre_hint TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    embedding TEXT NOT NULL DEFAULT '[]',
                    embedding_model TEXT,
                    PRIMARY KEY(game_id, knowledge_id),
                    UNIQUE(game_id, source_url)
                )
                """
            )
            if version == 3:
                self._connection.execute(
                    """
                    ALTER TABLE game_knowledge
                    ADD COLUMN importance REAL NOT NULL DEFAULT 0.7
                        CHECK (importance >= 0 AND importance <= 1)
                    """
                )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_game_knowledge_game_category
                ON game_knowledge(game_id, category, subcategory)
                """
            )
            self._connection.execute(
                """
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
                    tags TEXT NOT NULL DEFAULT '[]',
                    confidence REAL NOT NULL
                        CHECK (confidence >= 0 AND confidence <= 1),
                    importance REAL NOT NULL
                        CHECK (importance >= 0 AND importance <= 1),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    embedding TEXT NOT NULL DEFAULT '[]',
                    embedding_model TEXT,
                    PRIMARY KEY(game_id, slang_id),
                    UNIQUE(game_id, category, term)
                )
                """
            )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_game_slang_game_category
                ON game_slang(game_id, category, term)
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS toxic_phrases (
                    phrase_id TEXT PRIMARY KEY,
                    phrase TEXT NOT NULL,
                    intensity REAL NOT NULL
                        CHECK (intensity >= 0 AND intensity <= 1),
                    tags TEXT NOT NULL DEFAULT '[]',
                    source_url TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    embedding TEXT NOT NULL DEFAULT '[]',
                    embedding_model TEXT,
                    UNIQUE(phrase)
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_route_aliases (
                    user_id INTEGER NOT NULL CHECK (user_id > 0),
                    query_hash TEXT NOT NULL,
                    slot TEXT NOT NULL,
                    confidence REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY(user_id, query_hash, slot)
                )
                """
            )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_memory_route_alias_lookup
                ON memory_route_aliases(user_id, query_hash, confidence DESC)
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS game_knowledge_keys (
                    game_id TEXT NOT NULL,
                    normalized_key TEXT NOT NULL,
                    knowledge_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    priority INTEGER NOT NULL,
                    PRIMARY KEY(game_id, normalized_key, knowledge_id, source),
                    FOREIGN KEY(game_id, knowledge_id)
                        REFERENCES game_knowledge(game_id, knowledge_id)
                        ON DELETE CASCADE
                )
                """
            )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_game_knowledge_key_lookup
                ON game_knowledge_keys(game_id, normalized_key, priority DESC)
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS game_slang_keys (
                    game_id TEXT NOT NULL,
                    normalized_key TEXT NOT NULL,
                    slang_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    priority INTEGER NOT NULL,
                    PRIMARY KEY(game_id, normalized_key, slang_id, source),
                    FOREIGN KEY(game_id, slang_id)
                        REFERENCES game_slang(game_id, slang_id)
                        ON DELETE CASCADE
                )
                """
            )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_game_slang_key_lookup
                ON game_slang_keys(game_id, normalized_key, priority DESC)
                """
            )
            knowledge_rows = self._connection.execute(
                "SELECT count(*) FROM game_knowledge"
            ).fetchone()[0]
            knowledge_key_rows = self._connection.execute(
                "SELECT count(*) FROM game_knowledge_keys"
            ).fetchone()[0]
            slang_rows = self._connection.execute(
                "SELECT count(*) FROM game_slang"
            ).fetchone()[0]
            slang_key_rows = self._connection.execute(
                "SELECT count(*) FROM game_slang_keys"
            ).fetchone()[0]
            if (
                version < 7
                or (knowledge_rows and not knowledge_key_rows)
                or (slang_rows and not slang_key_rows)
            ):
                self._rebuild_key_indexes_locked()
            self._connection.execute("PRAGMA user_version=7")

    def upsert(
        self,
        candidate: MemoryCandidate,
        *,
        now: datetime,
        expires_at: datetime | None = None,
        embedding: tuple[float, ...] = (),
        embedding_model: str | None = None,
    ) -> StoredMemory:
        if any(not math.isfinite(value) for value in embedding):
            raise ValueError("embedding values must be finite")
        if expires_at is not None and expires_at < now:
            raise ValueError("expires_at cannot be before now")
        with self._lock, self._connection:
            return self._upsert_locked(
                candidate,
                now=now,
                expires_at=expires_at,
                embedding=embedding,
                embedding_model=embedding_model,
            )

    def _upsert_locked(
        self,
        candidate: MemoryCandidate,
        *,
        now: datetime,
        expires_at: datetime | None,
        embedding: tuple[float, ...],
        embedding_model: str | None,
    ) -> StoredMemory:
        key = candidate.to_key()
        game_id = key.game_id or ""
        teammate_id = key.teammate_id or 0
        existing = self._connection.execute(
            """
            SELECT memory_id, created_at FROM memories
            WHERE user_id=? AND scope=? AND slot=? AND game_id=? AND teammate_id=?
            """,
            (key.user_id, key.scope.value, key.slot, game_id, teammate_id),
        ).fetchone()
        memory_id = existing["memory_id"] if existing else str(uuid4())
        created_at = datetime.fromisoformat(existing["created_at"]) if existing else now
        self._connection.execute(
            """
            INSERT INTO memories (
                memory_id, user_id, scope, slot, game_id, teammate_id,
                value, content, confidence, importance, source_event_ids,
                created_at, updated_at, expires_at, embedding, embedding_model
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, scope, slot, game_id, teammate_id) DO UPDATE SET
                value=excluded.value,
                content=excluded.content,
                confidence=excluded.confidence,
                importance=excluded.importance,
                source_event_ids=excluded.source_event_ids,
                updated_at=excluded.updated_at,
                expires_at=excluded.expires_at,
                embedding=excluded.embedding,
                embedding_model=excluded.embedding_model
            """,
            (
                memory_id,
                key.user_id,
                key.scope.value,
                key.slot,
                game_id,
                teammate_id,
                candidate.value,
                candidate.content,
                candidate.confidence,
                candidate.importance,
                json.dumps(candidate.source_event_ids),
                _serialize_datetime(created_at),
                _serialize_datetime(now),
                _serialize_datetime(expires_at),
                json.dumps(embedding),
                embedding_model,
            ),
        )
        row = self._connection.execute(
            """
            SELECT * FROM memories
            WHERE user_id=? AND scope=? AND slot=? AND game_id=? AND teammate_id=?
            """,
            (key.user_id, key.scope.value, key.slot, game_id, teammate_id),
        ).fetchone()
        if row is None:  # pragma: no cover - defensive database invariant
            raise RuntimeError("upserted memory could not be read back")
        return self._from_row(row)

    def get(self, key: MemoryKey) -> StoredMemory | None:
        with self._lock:
            row = self._connection.execute(
                """
                SELECT * FROM memories
                WHERE user_id=? AND scope=? AND slot=? AND game_id=? AND teammate_id=?
                """,
                (
                    key.user_id,
                    key.scope.value,
                    key.slot,
                    key.game_id or "",
                    key.teammate_id or 0,
                ),
            ).fetchone()
        return self._from_row(row) if row is not None else None

    def get_active_by_keys(
        self, *, keys: tuple[MemoryKey, ...], at: datetime
    ) -> list[StoredMemory]:
        if not keys:
            return []
        user_ids = {key.user_id for key in keys}
        if len(user_ids) != 1:
            raise ValueError("all memory keys must belong to one user")
        conditions = " OR ".join(
            "(scope=? AND slot=? AND game_id=? AND teammate_id=?)" for _ in keys
        )
        parameters: list[object] = [next(iter(user_ids)), _serialize_datetime(at)]
        for key in keys:
            parameters.extend(
                (key.scope.value, key.slot, key.game_id or "", key.teammate_id or 0)
            )
        with self._lock:
            rows = self._connection.execute(
                f"""SELECT * FROM memories
                WHERE user_id=? AND (expires_at IS NULL OR expires_at > ?)
                  AND ({conditions})""",
                parameters,
            ).fetchall()
        memories = [self._from_row(row) for row in rows]
        by_key = {memory.key: memory for memory in memories}
        return [by_key[key] for key in keys if key in by_key]

    def get_slot_aliases(
        self, *, user_id: int, query_hash: str
    ) -> tuple[str, ...]:
        with self._lock:
            rows = self._connection.execute(
                """SELECT slot FROM memory_route_aliases
                WHERE user_id=? AND query_hash=?
                ORDER BY confidence DESC, slot""",
                (user_id, query_hash),
            ).fetchall()
        return tuple(row["slot"] for row in rows)

    def upsert_slot_alias(
        self,
        *,
        user_id: int,
        query_hash: str,
        slot: str,
        confidence: float,
        now: datetime,
    ) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                """INSERT INTO memory_route_aliases (
                    user_id, query_hash, slot, confidence, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, query_hash, slot) DO UPDATE SET
                    confidence=max(memory_route_aliases.confidence, excluded.confidence),
                    updated_at=excluded.updated_at""",
                (
                    user_id,
                    query_hash,
                    slot,
                    confidence,
                    _serialize_datetime(now),
                    _serialize_datetime(now),
                ),
            )

    def list_active(self, *, user_id: int, at: datetime) -> list[StoredMemory]:
        if user_id <= 0:
            raise ValueError("user_id must be positive")
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM memories WHERE user_id=? ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
        return [
            memory
            for row in rows
            for memory in [self._from_row(row)]
            if not memory.is_expired(at)
        ]

    def list_all(self, *, user_id: int) -> list[StoredMemory]:
        if user_id <= 0:
            raise ValueError("user_id must be positive")
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM memories WHERE user_id=? ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
        return [self._from_row(row) for row in rows]

    def list_game_knowledge(self, *, game_id: str) -> list[StoredGameKnowledge]:
        if not game_id.strip():
            raise ValueError("game_id cannot be empty")
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM game_knowledge
                WHERE game_id=? ORDER BY updated_at DESC, knowledge_id
                """,
                (game_id,),
            ).fetchall()
        return [self._game_knowledge_from_row(row) for row in rows]

    def search_game_knowledge_keys(
        self, *, game_id: str, keys: tuple[str, ...], limit: int
    ) -> list[IndexedGameKnowledgeMatch]:
        if not keys or limit <= 0:
            return []
        placeholders = ",".join("?" for _ in keys)
        with self._lock:
            rows = self._connection.execute(
                f"""WITH raw_matches AS (
                    SELECT knowledge_id, priority, source,
                           count(*) OVER (PARTITION BY knowledge_id) AS key_count,
                           row_number() OVER (
                               PARTITION BY knowledge_id
                               ORDER BY priority DESC, source
                           ) AS key_rank
                    FROM game_knowledge_keys
                    WHERE game_id=? AND normalized_key IN ({placeholders})
                ), best_matches AS (
                    SELECT knowledge_id, priority, source, key_count
                    FROM raw_matches WHERE key_rank=1
                )
                SELECT knowledge.*, best.priority AS key_priority,
                       best.source AS key_source, best.key_count AS key_count
                FROM best_matches AS best
                JOIN game_knowledge AS knowledge
                  ON knowledge.game_id=?
                 AND knowledge.knowledge_id=best.knowledge_id
                ORDER BY best.priority DESC, best.key_count DESC,
                         knowledge.importance DESC,
                         knowledge.classification_confidence DESC,
                         knowledge.knowledge_id
                LIMIT ?""",
                (game_id, *keys, game_id, limit),
            ).fetchall()
        return [
            IndexedGameKnowledgeMatch(
                self._game_knowledge_from_row(row), row["key_priority"],
                row["key_count"], row["key_source"],
            )
            for row in rows
        ]

    def list_game_slang(self, *, game_id: str) -> list[StoredGameSlang]:
        if not game_id.strip():
            raise ValueError("game_id cannot be empty")
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM game_slang
                WHERE game_id=? ORDER BY updated_at DESC, slang_id
                """,
                (game_id,),
            ).fetchall()
        return [self._game_slang_from_row(row) for row in rows]

    def search_game_slang_keys(
        self, *, game_id: str, keys: tuple[str, ...], limit: int
    ) -> list[IndexedGameSlangMatch]:
        if not keys or limit <= 0:
            return []
        placeholders = ",".join("?" for _ in keys)
        with self._lock:
            rows = self._connection.execute(
                f"""WITH raw_matches AS (
                    SELECT slang_id, priority, source,
                           count(*) OVER (PARTITION BY slang_id) AS key_count,
                           row_number() OVER (
                               PARTITION BY slang_id
                               ORDER BY priority DESC, source
                           ) AS key_rank
                    FROM game_slang_keys
                    WHERE game_id=? AND normalized_key IN ({placeholders})
                ), best_matches AS (
                    SELECT slang_id, priority, source, key_count
                    FROM raw_matches WHERE key_rank=1
                )
                SELECT slang.*, best.priority AS key_priority,
                       best.source AS key_source, best.key_count AS key_count
                FROM best_matches AS best
                JOIN game_slang AS slang
                  ON slang.game_id=? AND slang.slang_id=best.slang_id
                ORDER BY best.priority DESC, best.key_count DESC,
                         slang.importance DESC, slang.confidence DESC,
                         slang.slang_id
                LIMIT ?""",
                (game_id, *keys, game_id, limit),
            ).fetchall()
        return [
            IndexedGameSlangMatch(
                self._game_slang_from_row(row), row["key_priority"],
                row["key_count"], row["key_source"],
            )
            for row in rows
        ]

    def rebuild_key_indexes(self) -> tuple[int, int]:
        with self._lock, self._connection:
            return self._rebuild_key_indexes_locked()

    def _rebuild_key_indexes_locked(self) -> tuple[int, int]:
        self._connection.execute("DELETE FROM game_knowledge_keys")
        self._connection.execute("DELETE FROM game_slang_keys")
        knowledge_count = 0
        for row in self._connection.execute("SELECT * FROM game_knowledge").fetchall():
            knowledge = self._game_knowledge_from_row(row)
            for key in knowledge_index_keys(knowledge):
                self._connection.execute(
                    """INSERT OR IGNORE INTO game_knowledge_keys
                    (game_id, normalized_key, knowledge_id, source, priority)
                    VALUES (?, ?, ?, ?, ?)""",
                    (knowledge.game_id, key.value, knowledge.knowledge_id, key.source, key.priority),
                )
                knowledge_count += 1
        slang_count = 0
        for row in self._connection.execute("SELECT * FROM game_slang").fetchall():
            slang = self._game_slang_from_row(row)
            for key in slang_index_keys(slang):
                self._connection.execute(
                    """INSERT OR IGNORE INTO game_slang_keys
                    (game_id, normalized_key, slang_id, source, priority)
                    VALUES (?, ?, ?, ?, ?)""",
                    (slang.game_id, key.value, slang.slang_id, key.source, key.priority),
                )
                slang_count += 1
        return knowledge_count, slang_count

    def list_toxic_phrases(self) -> list[StoredToxicPhrase]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM toxic_phrases ORDER BY intensity DESC, phrase_id"
            ).fetchall()
        return [self._toxic_phrase_from_row(row) for row in rows]

    def get_by_id(self, *, user_id: int, memory_id: str) -> StoredMemory | None:
        if not memory_id.strip():
            raise ValueError("memory_id cannot be empty")
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM memories WHERE user_id=? AND memory_id=?",
                (user_id, memory_id),
            ).fetchone()
        return self._from_row(row) if row is not None else None

    def delete(self, *, user_id: int, memory_id: str) -> bool:
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "DELETE FROM memories WHERE user_id=? AND memory_id=?",
                (user_id, memory_id),
            )
        return cursor.rowcount > 0

    def delete_user(self, *, user_id: int) -> int:
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "DELETE FROM memories WHERE user_id=?", (user_id,)
            )
            self._connection.execute(
                "DELETE FROM memory_route_aliases WHERE user_id=?", (user_id,)
            )
        return cursor.rowcount

    def update_embedding(
        self,
        *,
        user_id: int,
        memory_id: str,
        embedding: tuple[float, ...],
        embedding_model: str,
    ) -> StoredMemory | None:
        if any(not math.isfinite(value) for value in embedding):
            raise ValueError("embedding values must be finite")
        if not embedding_model.strip():
            raise ValueError("embedding_model cannot be empty")
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """
                UPDATE memories SET embedding=?, embedding_model=?
                WHERE user_id=? AND memory_id=?
                """,
                (json.dumps(embedding), embedding_model, user_id, memory_id),
            )
        if cursor.rowcount == 0:
            return None
        return self.get_by_id(user_id=user_id, memory_id=memory_id)

    def create_session(
        self, session: ConversationSession, *, created_at: datetime
    ) -> ManagedConversationSession:
        participants = json.dumps(
            [
                {
                    "speaker_ref": item.speaker_ref,
                    "user_id": item.user_id,
                    "display_name": item.display_name,
                }
                for item in session.participants
            ],
            ensure_ascii=False,
        )
        with self._lock, self._connection:
            existing = self._connection.execute(
                """
                SELECT * FROM conversation_sessions
                WHERE owner_user_id=? AND session_id=?
                """,
                (session.owner_user_id, session.session_id),
            ).fetchone()
            if existing is not None:
                managed = self._session_from_row(existing)
                if managed.session != session:
                    raise ValueError("session_id already exists with different metadata")
                return managed
            self._connection.execute(
                """
                INSERT INTO conversation_sessions (
                    owner_user_id, session_id, started_at, game_id, participants,
                    status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session.owner_user_id,
                    session.session_id,
                    _serialize_datetime(session.started_at),
                    session.game_id,
                    participants,
                    SessionStatus.ACTIVE.value,
                    _serialize_datetime(created_at),
                ),
            )
        managed = self.get_session(
            user_id=session.owner_user_id, session_id=session.session_id
        )
        if managed is None:  # pragma: no cover - defensive database invariant
            raise RuntimeError("created session could not be read back")
        return managed

    def get_session(
        self, *, user_id: int, session_id: str
    ) -> ManagedConversationSession | None:
        with self._lock:
            row = self._connection.execute(
                """
                SELECT * FROM conversation_sessions
                WHERE owner_user_id=? AND session_id=?
                """,
                (user_id, session_id),
            ).fetchone()
        return self._session_from_row(row) if row is not None else None

    def append_session_event(
        self, event: ConversationEvent, *, max_events: int = 500
    ) -> ConversationEvent:
        with self._lock, self._connection:
            session_row = self._connection.execute(
                """
                SELECT * FROM conversation_sessions
                WHERE owner_user_id=? AND session_id=?
                """,
                (event.user_id, event.session_id),
            ).fetchone()
            if session_row is None:
                raise KeyError("session not found")
            managed = self._session_from_row(session_row)
            if managed.status != SessionStatus.ACTIVE:
                raise ValueError("session is already finalized")
            duplicate = self._connection.execute(
                """
                SELECT * FROM conversation_events
                WHERE owner_user_id=? AND event_id=?
                """,
                (event.user_id, event.event_id),
            ).fetchone()
            if duplicate is not None:
                existing = self._event_from_row(duplicate)
                if existing != event:
                    raise ValueError("event_id already exists with different content")
                return existing
            count = int(
                self._connection.execute(
                    """
                    SELECT COUNT(*) FROM conversation_events
                    WHERE owner_user_id=? AND session_id=?
                    """,
                    (event.user_id, event.session_id),
                ).fetchone()[0]
            )
            if count >= max_events:
                raise ValueError(f"session cannot contain more than {max_events} events")
            existing_events = self._list_session_events_locked(
                user_id=event.user_id, session_id=event.session_id
            )
            managed.session.validate_events(tuple(existing_events + [event]))
            self._connection.execute(
                """
                INSERT INTO conversation_events (
                    owner_user_id, event_id, session_id, speaker, content,
                    created_at, speaker_ref
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.user_id,
                    event.event_id,
                    event.session_id,
                    event.speaker.value,
                    event.content,
                    _serialize_datetime(event.created_at),
                    event.speaker_ref,
                ),
            )
        return event

    def list_session_events(
        self, *, user_id: int, session_id: str
    ) -> list[ConversationEvent]:
        with self._lock:
            if self.get_session(user_id=user_id, session_id=session_id) is None:
                raise KeyError("session not found")
            return self._list_session_events_locked(
                user_id=user_id, session_id=session_id
            )

    def _list_session_events_locked(
        self, *, user_id: int, session_id: str
    ) -> list[ConversationEvent]:
        rows = self._connection.execute(
            """
            SELECT * FROM conversation_events
            WHERE owner_user_id=? AND session_id=?
            ORDER BY created_at, event_id
            """,
            (user_id, session_id),
        ).fetchall()
        return [self._event_from_row(row) for row in rows]

    def finalize_managed_session(
        self,
        *,
        user_id: int,
        session_id: str,
        finalized_at: datetime,
        extracted_count: int,
        selected_count: int,
        memory_ids: tuple[str, ...],
    ) -> ManagedConversationSession:
        with self._lock, self._connection:
            row = self._connection.execute(
                """
                SELECT * FROM conversation_sessions
                WHERE owner_user_id=? AND session_id=?
                """,
                (user_id, session_id),
            ).fetchone()
            if row is None:
                raise KeyError("session not found")
            existing = self._session_from_row(row)
            if existing.status == SessionStatus.FINALIZED:
                return existing
            self._connection.execute(
                """
                UPDATE conversation_sessions SET
                    status=?, finalized_at=?, extracted_count=?, selected_count=?,
                    memory_ids=?
                WHERE owner_user_id=? AND session_id=?
                """,
                (
                    SessionStatus.FINALIZED.value,
                    _serialize_datetime(finalized_at),
                    extracted_count,
                    selected_count,
                    json.dumps(memory_ids),
                    user_id,
                    session_id,
                ),
            )
        managed = self.get_session(user_id=user_id, session_id=session_id)
        if managed is None:  # pragma: no cover
            raise RuntimeError("finalized session could not be read back")
        return managed

    def commit_session_finalization(
        self,
        *,
        user_id: int,
        session_id: str,
        expected_event_ids: tuple[str, ...],
        finalized_at: datetime,
        extracted_count: int,
        prepared_memories: tuple[PreparedMemory, ...],
    ) -> FinalizationCommit:
        with self._lock, self._connection:
            row = self._connection.execute(
                """
                SELECT * FROM conversation_sessions
                WHERE owner_user_id=? AND session_id=?
                """,
                (user_id, session_id),
            ).fetchone()
            if row is None:
                raise KeyError("session not found")
            existing = self._session_from_row(row)
            if existing.status == SessionStatus.FINALIZED:
                memories = tuple(
                    memory
                    for memory_id in existing.memory_ids
                    for memory in [self._get_by_id_locked(user_id, memory_id)]
                    if memory is not None
                )
                return FinalizationCommit(existing, memories, True)
            event_rows = self._connection.execute(
                """
                SELECT event_id FROM conversation_events
                WHERE owner_user_id=? AND session_id=?
                ORDER BY created_at, event_id
                """,
                (user_id, session_id),
            ).fetchall()
            actual_event_ids = tuple(item["event_id"] for item in event_rows)
            if actual_event_ids != expected_event_ids:
                raise ValueError("session changed during finalization; retry")
            memories = tuple(
                self._upsert_locked(
                    item.candidate,
                    now=finalized_at,
                    expires_at=item.expires_at,
                    embedding=item.embedding,
                    embedding_model=item.embedding_model,
                )
                for item in prepared_memories
            )
            self._connection.execute(
                """
                UPDATE conversation_sessions SET
                    status=?, finalized_at=?, extracted_count=?, selected_count=?,
                    memory_ids=?
                WHERE owner_user_id=? AND session_id=?
                """,
                (
                    SessionStatus.FINALIZED.value,
                    _serialize_datetime(finalized_at),
                    extracted_count,
                    len(memories),
                    json.dumps(tuple(item.memory_id for item in memories)),
                    user_id,
                    session_id,
                ),
            )
            final_row = self._connection.execute(
                """
                SELECT * FROM conversation_sessions
                WHERE owner_user_id=? AND session_id=?
                """,
                (user_id, session_id),
            ).fetchone()
            return FinalizationCommit(
                self._session_from_row(final_row), memories, False
            )

    def _get_by_id_locked(self, user_id: int, memory_id: str) -> StoredMemory | None:
        row = self._connection.execute(
            "SELECT * FROM memories WHERE user_id=? AND memory_id=?",
            (user_id, memory_id),
        ).fetchone()
        return self._from_row(row) if row is not None else None

    def delete_user_data(self, *, user_id: int) -> tuple[int, int]:
        with self._lock, self._connection:
            memory_cursor = self._connection.execute(
                "DELETE FROM memories WHERE user_id=?", (user_id,)
            )
            session_cursor = self._connection.execute(
                "DELETE FROM conversation_sessions WHERE owner_user_id=?", (user_id,)
            )
            self._connection.execute(
                "DELETE FROM memory_route_aliases WHERE user_id=?", (user_id,)
            )
            return memory_cursor.rowcount, session_cursor.rowcount

    def health_check(self) -> bool:
        with self._lock:
            row = self._connection.execute("SELECT 1").fetchone()
        return row is not None and row[0] == 1

    def backup_to(self, destination: str | Path) -> Path:
        target = Path(destination)
        if target.exists():
            raise FileExistsError(f"backup destination already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        backup = sqlite3.connect(target)
        try:
            with self._lock:
                self._connection.backup(backup)
        finally:
            backup.close()
        return target

    def __len__(self) -> int:
        with self._lock:
            row = self._connection.execute("SELECT COUNT(*) AS count FROM memories").fetchone()
        return int(row["count"])

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    @staticmethod
    def _from_row(row: sqlite3.Row) -> StoredMemory:
        game_id = row["game_id"] or None
        teammate_id = row["teammate_id"] or None
        return StoredMemory(
            memory_id=row["memory_id"],
            key=MemoryKey(
                user_id=row["user_id"],
                scope=MemoryScope(row["scope"]),
                slot=row["slot"],
                game_id=game_id,
                teammate_id=teammate_id,
            ),
            value=row["value"],
            content=row["content"],
            confidence=row["confidence"],
            importance=row["importance"],
            source_event_ids=tuple(json.loads(row["source_event_ids"])),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            expires_at=(
                datetime.fromisoformat(row["expires_at"])
                if row["expires_at"] is not None
                else None
            ),
            embedding=tuple(json.loads(row["embedding"])),
            embedding_model=row["embedding_model"],
        )

    @staticmethod
    def _game_knowledge_from_row(row: sqlite3.Row) -> StoredGameKnowledge:
        return StoredGameKnowledge(
            game_id=row["game_id"],
            knowledge_id=row["knowledge_id"],
            category=row["category"],
            subcategory=row["subcategory"],
            title=row["title"],
            content=row["content"],
            source=row["source"],
            source_url=row["source_url"],
            confidence=row["classification_confidence"],
            importance=row["importance"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            author=row["author"],
            publish_date=row["publish_date"],
            tags=tuple(json.loads(row["tags"])),
            classification_reason=row["classification_reason"],
            embedding=tuple(json.loads(row["embedding"])),
            embedding_model=row["embedding_model"],
        )

    @staticmethod
    def _game_slang_from_row(row: sqlite3.Row) -> StoredGameSlang:
        return StoredGameSlang(
            game_id=row["game_id"],
            slang_id=row["slang_id"],
            term=row["term"],
            meaning=row["meaning"],
            category=row["category"],
            category_label=row["category_label"],
            confidence=row["confidence"],
            importance=row["importance"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            chinese_name=row["chinese_name"],
            map_name=row["map_name"],
            source=row["source"],
            tags=tuple(json.loads(row["tags"])),
            embedding=tuple(json.loads(row["embedding"])),
            embedding_model=row["embedding_model"],
        )

    @staticmethod
    def _toxic_phrase_from_row(row: sqlite3.Row) -> StoredToxicPhrase:
        return StoredToxicPhrase(
            phrase_id=row["phrase_id"],
            phrase=row["phrase"],
            intensity=row["intensity"],
            source_url=row["source_url"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            tags=tuple(json.loads(row["tags"])),
            embedding=tuple(json.loads(row["embedding"])),
            embedding_model=row["embedding_model"],
        )

    @staticmethod
    def _session_from_row(row: sqlite3.Row) -> ManagedConversationSession:
        participants = tuple(
            SessionParticipant(
                speaker_ref=item["speaker_ref"],
                user_id=item["user_id"],
                display_name=item.get("display_name"),
            )
            for item in json.loads(row["participants"])
        )
        return ManagedConversationSession(
            session=ConversationSession(
                session_id=row["session_id"],
                owner_user_id=row["owner_user_id"],
                started_at=datetime.fromisoformat(row["started_at"]),
                game_id=row["game_id"],
                participants=participants,
            ),
            status=SessionStatus(row["status"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            finalized_at=(
                datetime.fromisoformat(row["finalized_at"])
                if row["finalized_at"] is not None
                else None
            ),
            extracted_count=row["extracted_count"],
            selected_count=row["selected_count"],
            memory_ids=tuple(json.loads(row["memory_ids"])),
        )

    @staticmethod
    def _event_from_row(row: sqlite3.Row) -> ConversationEvent:
        return ConversationEvent(
            event_id=row["event_id"],
            session_id=row["session_id"],
            user_id=row["owner_user_id"],
            speaker=SpeakerType(row["speaker"]),
            content=row["content"],
            created_at=datetime.fromisoformat(row["created_at"]),
            speaker_ref=row["speaker_ref"],
        )
