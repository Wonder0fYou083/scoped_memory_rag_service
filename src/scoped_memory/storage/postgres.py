from __future__ import annotations

import json
import math
from importlib.resources import files
from typing import Any
from uuid import uuid4

from scoped_memory.models import (
    ConversationEvent,
    ConversationSession,
    FinalizationCommit,
    ManagedConversationSession,
    MemoryCandidate,
    MemoryKey,
    MemoryScope,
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
    GameKnowledgeSemanticMatch,
    GameKnowledgeSemanticSearchResult,
    GameSlangSemanticMatch,
    GameSlangSemanticSearchResult,
    SemanticMatch,
    SemanticSearchResult,
    ToxicPhraseSemanticMatch,
    ToxicPhraseSemanticSearchResult,
    IndexedGameKnowledgeMatch,
    IndexedGameSlangMatch,
)


MEMORY_COLUMNS = """
memory_id, user_id, scope, slot, game_id, teammate_id, value, content,
confidence, importance, source_event_ids, created_at, updated_at, expires_at,
embedding::text AS embedding_text, embedding_model
"""

KEYED_MEMORY_COLUMNS = """
memory.memory_id, memory.user_id, memory.scope, memory.slot, memory.game_id,
memory.teammate_id, memory.value, memory.content, memory.confidence,
memory.importance, memory.source_event_ids, memory.created_at, memory.updated_at,
memory.expires_at, memory.embedding::text AS embedding_text,
memory.embedding_model
"""

GAME_KNOWLEDGE_COLUMNS = """
game_id, knowledge_id, category, subcategory, title, content, source,
source_url, author, publish_date, tags, classification_confidence,
importance, classification_reason, created_at, updated_at,
embedding::text AS embedding_text, embedding_model
"""

GAME_SLANG_COLUMNS = """
game_id, slang_id, term, meaning, category, category_label, chinese_name,
map_name, source, tags, confidence, importance, created_at, updated_at,
embedding::text AS embedding_text, embedding_model
"""

TOXIC_PHRASE_COLUMNS = """
phrase_id, phrase, intensity, tags, source_url, created_at, updated_at,
embedding::text AS embedding_text, embedding_model
"""

KEYED_KNOWLEDGE_COLUMNS = """
knowledge.game_id, knowledge.knowledge_id, knowledge.category,
knowledge.subcategory, knowledge.title, knowledge.content, knowledge.source,
knowledge.source_url, knowledge.author, knowledge.publish_date, knowledge.tags,
knowledge.classification_confidence, knowledge.importance,
knowledge.classification_reason, knowledge.created_at, knowledge.updated_at,
knowledge.embedding::text AS embedding_text, knowledge.embedding_model
"""

KEYED_SLANG_COLUMNS = """
slang.game_id, slang.slang_id, slang.term, slang.meaning, slang.category,
slang.category_label, slang.chinese_name, slang.map_name, slang.source,
slang.tags, slang.confidence, slang.importance, slang.created_at,
slang.updated_at, slang.embedding::text AS embedding_text,
slang.embedding_model
"""


def _vector_literal(values: tuple[float, ...]) -> str | None:
    if not values:
        return None
    if any(not math.isfinite(value) for value in values):
        raise ValueError("embedding values must be finite")
    return json.dumps(values, separators=(",", ":"))


def _parse_vector(value: str | None) -> tuple[float, ...]:
    return tuple(float(item) for item in json.loads(value)) if value else ()


class PostgresMemoryRepository:
    """PostgreSQL repository with transactional writes and pgvector search."""

    def __init__(
        self,
        database_url: str,
        *,
        vector_dimensions: int = 1024,
        min_pool_size: int = 1,
        max_pool_size: int = 10,
    ) -> None:
        if not database_url.strip():
            raise ValueError("database_url cannot be empty")
        if vector_dimensions <= 0:
            raise ValueError("vector_dimensions must be positive")
        try:
            from psycopg.rows import dict_row
            from psycopg_pool import ConnectionPool
        except ImportError as error:  # pragma: no cover - installation guard
            raise RuntimeError(
                "PostgreSQL support requires psycopg and psycopg-pool"
            ) from error
        self._dimensions = vector_dimensions
        self._pool = ConnectionPool(
            conninfo=database_url,
            min_size=min_pool_size,
            max_size=max_pool_size,
            kwargs={"row_factory": dict_row},
            open=True,
        )
        try:
            self._migrate()
            self._validate_vector_dimensions()
            self._ensure_key_indexes()
        except Exception:
            self._pool.close()
            raise

    def _validate_embedding_dimensions(self, embedding: tuple[float, ...]) -> None:
        if embedding and len(embedding) != self._dimensions:
            raise ValueError(
                f"embedding has {len(embedding)} dimensions; expected {self._dimensions}"
            )

    def _migrate(self) -> None:
        migration_root = files("scoped_memory.migrations.postgres")
        with self._pool.connection() as connection, connection.transaction():
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            applied = {
                row["version"]
                for row in connection.execute(
                    "SELECT version FROM schema_migrations"
                ).fetchall()
            }
            migrations = sorted(
                item for item in migration_root.iterdir() if item.name.endswith(".sql")
            )
            for migration in migrations:
                version = int(migration.name.split("_", 1)[0])
                if version in applied:
                    continue
                sql = migration.read_text(encoding="utf-8").replace(
                    "{{VECTOR_DIMENSIONS}}", str(self._dimensions)
                )
                connection.execute(sql)
                connection.execute(
                    "INSERT INTO schema_migrations(version) VALUES (%s)", (version,)
                )

    def _validate_vector_dimensions(self) -> None:
        with self._pool.connection() as connection:
            row = connection.execute(
                """
                SELECT format_type(attribute.atttypid, attribute.atttypmod) AS type
                FROM pg_attribute AS attribute
                JOIN pg_class AS relation ON relation.oid = attribute.attrelid
                WHERE relation.relname='memories'
                  AND attribute.attname='embedding'
                  AND attribute.attnum > 0
                """
            ).fetchone()
        expected = f"vector({self._dimensions})"
        if row is None or row["type"] != expected:
            actual = row["type"] if row else "missing"
            raise RuntimeError(
                f"database embedding type is {actual}; configured type is {expected}"
            )

    def upsert(
        self,
        candidate: MemoryCandidate,
        *,
        now,
        expires_at=None,
        embedding: tuple[float, ...] = (),
        embedding_model: str | None = None,
    ) -> StoredMemory:
        if expires_at is not None and expires_at < now:
            raise ValueError("expires_at cannot be before now")
        with self._pool.connection() as connection, connection.transaction():
            return self._upsert(connection, candidate, now, expires_at, embedding, embedding_model)

    def _upsert(
        self, connection, candidate, now, expires_at, embedding, embedding_model
    ) -> StoredMemory:
        self._validate_embedding_dimensions(embedding)
        key = candidate.to_key()
        vector = _vector_literal(embedding)
        row = connection.execute(
            """
            INSERT INTO memories (
                memory_id, user_id, scope, slot, game_id, teammate_id, value,
                content, confidence, importance, source_event_ids, created_at,
                updated_at, expires_at, embedding, embedding_model
            ) VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb,
                %s, %s, %s, %s::vector, %s
            )
            ON CONFLICT (user_id, scope, slot, game_id, teammate_id) DO UPDATE SET
                value=excluded.value,
                content=excluded.content,
                confidence=excluded.confidence,
                importance=excluded.importance,
                source_event_ids=excluded.source_event_ids,
                updated_at=excluded.updated_at,
                expires_at=excluded.expires_at,
                embedding=excluded.embedding,
                embedding_model=excluded.embedding_model
            RETURNING memory_id
            """,
            (
                str(uuid4()), key.user_id, key.scope.value, key.slot,
                key.game_id or "", key.teammate_id or 0, candidate.value,
                candidate.content, candidate.confidence, candidate.importance,
                json.dumps(candidate.source_event_ids), now, now, expires_at,
                vector, embedding_model,
            ),
        ).fetchone()
        return self._get_by_id(connection, key.user_id, str(row["memory_id"]))

    def get(self, key: MemoryKey) -> StoredMemory | None:
        with self._pool.connection() as connection:
            row = connection.execute(
                f"""SELECT {MEMORY_COLUMNS} FROM memories
                WHERE user_id=%s AND scope=%s AND slot=%s
                  AND game_id=%s AND teammate_id=%s""",
                (key.user_id, key.scope.value, key.slot, key.game_id or "", key.teammate_id or 0),
            ).fetchone()
        return self._memory(row) if row else None

    def get_active_by_keys(self, *, keys: tuple[MemoryKey, ...], at) -> list[StoredMemory]:
        if not keys:
            return []
        user_ids = {key.user_id for key in keys}
        if len(user_ids) != 1:
            raise ValueError("all memory keys must belong to one user")
        placeholders = ",".join("(%s,%s,%s,%s,%s,%s)" for _ in keys)
        parameters: list[Any] = []
        for ordinal, key in enumerate(keys):
            parameters.extend(
                (
                    ordinal,
                    key.user_id,
                    key.scope.value,
                    key.slot,
                    key.game_id or "",
                    key.teammate_id or 0,
                )
            )
        parameters.append(at)
        with self._pool.connection() as connection:
            rows = connection.execute(
                f"""WITH requested (
                    ordinal, user_id, scope, slot, game_id, teammate_id
                ) AS (VALUES {placeholders})
                SELECT {KEYED_MEMORY_COLUMNS}
                FROM requested JOIN memories AS memory
                  ON memory.user_id=requested.user_id
                 AND memory.scope=requested.scope
                 AND memory.slot=requested.slot
                 AND memory.game_id=requested.game_id
                 AND memory.teammate_id=requested.teammate_id
                WHERE memory.expires_at IS NULL OR memory.expires_at > %s
                ORDER BY requested.ordinal""",
                parameters,
            ).fetchall()
        return [self._memory(row) for row in rows]

    def get_slot_aliases(self, *, user_id: int, query_hash: str) -> tuple[str, ...]:
        with self._pool.connection() as connection:
            rows = connection.execute(
                """SELECT slot FROM memory_route_aliases
                WHERE user_id=%s AND query_hash=%s
                ORDER BY confidence DESC, slot""",
                (user_id, query_hash),
            ).fetchall()
        return tuple(row["slot"] for row in rows)

    def upsert_slot_alias(
        self, *, user_id, query_hash, slot, confidence, now
    ) -> None:
        with self._pool.connection() as connection, connection.transaction():
            connection.execute(
                """INSERT INTO memory_route_aliases (
                    user_id, query_hash, slot, confidence, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (user_id, query_hash, slot) DO UPDATE SET
                    confidence=greatest(memory_route_aliases.confidence, excluded.confidence),
                    updated_at=excluded.updated_at""",
                (user_id, query_hash, slot, confidence, now, now),
            )

    def list_active(self, *, user_id: int, at) -> list[StoredMemory]:
        with self._pool.connection() as connection:
            rows = connection.execute(
                f"""SELECT {MEMORY_COLUMNS} FROM memories
                WHERE user_id=%s AND (expires_at IS NULL OR expires_at > %s)
                ORDER BY updated_at DESC""",
                (user_id, at),
            ).fetchall()
        return [self._memory(row) for row in rows]

    def list_all(self, *, user_id: int) -> list[StoredMemory]:
        with self._pool.connection() as connection:
            rows = connection.execute(
                f"SELECT {MEMORY_COLUMNS} FROM memories WHERE user_id=%s ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
        return [self._memory(row) for row in rows]

    def list_game_knowledge(self, *, game_id: str) -> list[StoredGameKnowledge]:
        if not game_id.strip():
            raise ValueError("game_id cannot be empty")
        with self._pool.connection() as connection:
            rows = connection.execute(
                f"""SELECT {GAME_KNOWLEDGE_COLUMNS} FROM game_knowledge
                WHERE game_id=%s ORDER BY updated_at DESC, knowledge_id""",
                (game_id,),
            ).fetchall()
        return [self._game_knowledge(row) for row in rows]

    def search_game_knowledge_keys(
        self, *, game_id: str, keys: tuple[str, ...], limit: int
    ) -> list[IndexedGameKnowledgeMatch]:
        if not keys or limit <= 0:
            return []
        with self._pool.connection() as connection:
            rows = connection.execute(
                f"""WITH matched AS (
                    SELECT knowledge_id, max(priority) AS match_priority,
                           count(*) AS matched_key_count,
                           (array_agg(source ORDER BY priority DESC))[1] AS match_type
                    FROM game_knowledge_keys
                    WHERE game_id=%s AND normalized_key=ANY(%s::text[])
                    GROUP BY knowledge_id
                )
                SELECT {KEYED_KNOWLEDGE_COLUMNS}, matched.match_priority,
                       matched.matched_key_count, matched.match_type
                FROM matched JOIN game_knowledge AS knowledge
                  ON knowledge.game_id=%s
                 AND knowledge.knowledge_id=matched.knowledge_id
                ORDER BY matched.match_priority DESC, matched.matched_key_count DESC,
                         knowledge.importance DESC,
                         knowledge.classification_confidence DESC,
                         knowledge.knowledge_id
                LIMIT %s""",
                (game_id, list(keys), game_id, limit),
            ).fetchall()
        return [
            IndexedGameKnowledgeMatch(
                self._game_knowledge(row), int(row["match_priority"]),
                int(row["matched_key_count"]), row["match_type"],
            )
            for row in rows
        ]

    def list_game_slang(self, *, game_id: str) -> list[StoredGameSlang]:
        if not game_id.strip():
            raise ValueError("game_id cannot be empty")
        with self._pool.connection() as connection:
            rows = connection.execute(
                f"""SELECT {GAME_SLANG_COLUMNS} FROM game_slang
                WHERE game_id=%s ORDER BY updated_at DESC, slang_id""",
                (game_id,),
            ).fetchall()
        return [self._game_slang(row) for row in rows]

    def search_game_slang_keys(
        self, *, game_id: str, keys: tuple[str, ...], limit: int
    ) -> list[IndexedGameSlangMatch]:
        if not keys or limit <= 0:
            return []
        with self._pool.connection() as connection:
            rows = connection.execute(
                f"""WITH matched AS (
                    SELECT slang_id, max(priority) AS match_priority,
                           count(*) AS matched_key_count,
                           (array_agg(source ORDER BY priority DESC))[1] AS match_type
                    FROM game_slang_keys
                    WHERE game_id=%s AND normalized_key=ANY(%s::text[])
                    GROUP BY slang_id
                )
                SELECT {KEYED_SLANG_COLUMNS}, matched.match_priority,
                       matched.matched_key_count, matched.match_type
                FROM matched JOIN game_slang AS slang
                  ON slang.game_id=%s AND slang.slang_id=matched.slang_id
                ORDER BY matched.match_priority DESC, matched.matched_key_count DESC,
                         slang.importance DESC, slang.confidence DESC, slang.slang_id
                LIMIT %s""",
                (game_id, list(keys), game_id, limit),
            ).fetchall()
        return [
            IndexedGameSlangMatch(
                self._game_slang(row), int(row["match_priority"]),
                int(row["matched_key_count"]), row["match_type"],
            )
            for row in rows
        ]

    def _ensure_key_indexes(self) -> None:
        with self._pool.connection() as connection:
            knowledge = connection.execute(
                "SELECT count(*) AS count FROM game_knowledge"
            ).fetchone()["count"]
            knowledge_keys = connection.execute(
                "SELECT count(*) AS count FROM game_knowledge_keys"
            ).fetchone()["count"]
            slang = connection.execute(
                "SELECT count(*) AS count FROM game_slang"
            ).fetchone()["count"]
            slang_keys = connection.execute(
                "SELECT count(*) AS count FROM game_slang_keys"
            ).fetchone()["count"]
        if (knowledge and not knowledge_keys) or (slang and not slang_keys):
            self.rebuild_key_indexes()

    def rebuild_key_indexes(self) -> tuple[int, int]:
        knowledge = self.list_game_knowledge_for_all_games()
        slang = self.list_game_slang_for_all_games()
        knowledge_rows = [
            (item.game_id, key.value, item.knowledge_id, key.source, key.priority)
            for item in knowledge
            for key in knowledge_index_keys(item)
        ]
        slang_rows = [
            (item.game_id, key.value, item.slang_id, key.source, key.priority)
            for item in slang
            for key in slang_index_keys(item)
        ]
        with self._pool.connection() as connection, connection.transaction():
            connection.execute("DELETE FROM game_knowledge_keys")
            connection.execute("DELETE FROM game_slang_keys")
            if knowledge_rows:
                connection.executemany(
                    """INSERT INTO game_knowledge_keys
                    (game_id, normalized_key, knowledge_id, source, priority)
                    VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING""",
                    knowledge_rows,
                )
            if slang_rows:
                connection.executemany(
                    """INSERT INTO game_slang_keys
                    (game_id, normalized_key, slang_id, source, priority)
                    VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING""",
                    slang_rows,
                )
        return len(knowledge_rows), len(slang_rows)

    def list_game_knowledge_for_all_games(self) -> list[StoredGameKnowledge]:
        with self._pool.connection() as connection:
            rows = connection.execute(
                f"SELECT {GAME_KNOWLEDGE_COLUMNS} FROM game_knowledge"
            ).fetchall()
        return [self._game_knowledge(row) for row in rows]

    def list_game_slang_for_all_games(self) -> list[StoredGameSlang]:
        with self._pool.connection() as connection:
            rows = connection.execute(
                f"SELECT {GAME_SLANG_COLUMNS} FROM game_slang"
            ).fetchall()
        return [self._game_slang(row) for row in rows]

    def list_toxic_phrases(self) -> list[StoredToxicPhrase]:
        with self._pool.connection() as connection:
            rows = connection.execute(
                f"""SELECT {TOXIC_PHRASE_COLUMNS} FROM toxic_phrases
                ORDER BY intensity DESC, phrase_id"""
            ).fetchall()
        return [self._toxic_phrase(row) for row in rows]

    def get_by_id(self, *, user_id: int, memory_id: str) -> StoredMemory | None:
        with self._pool.connection() as connection:
            return self._get_by_id(connection, user_id, memory_id)

    def _get_by_id(self, connection, user_id: int, memory_id: str) -> StoredMemory | None:
        row = connection.execute(
            f"SELECT {MEMORY_COLUMNS} FROM memories WHERE user_id=%s AND memory_id=%s",
            (user_id, memory_id),
        ).fetchone()
        return self._memory(row) if row else None

    def delete(self, *, user_id: int, memory_id: str) -> bool:
        with self._pool.connection() as connection, connection.transaction():
            result = connection.execute(
                "DELETE FROM memories WHERE user_id=%s AND memory_id=%s",
                (user_id, memory_id),
            )
            return result.rowcount > 0

    def delete_user(self, *, user_id: int) -> int:
        with self._pool.connection() as connection, connection.transaction():
            count = connection.execute(
                "DELETE FROM memories WHERE user_id=%s", (user_id,)
            ).rowcount
            connection.execute(
                "DELETE FROM memory_route_aliases WHERE user_id=%s", (user_id,)
            )
            return count

    def delete_user_data(self, *, user_id: int) -> tuple[int, int]:
        with self._pool.connection() as connection, connection.transaction():
            memories = connection.execute(
                "DELETE FROM memories WHERE user_id=%s", (user_id,)
            ).rowcount
            sessions = connection.execute(
                "DELETE FROM conversation_sessions WHERE owner_user_id=%s", (user_id,)
            ).rowcount
            connection.execute(
                "DELETE FROM memory_route_aliases WHERE user_id=%s", (user_id,)
            )
            return memories, sessions

    def update_embedding(
        self, *, user_id: int, memory_id: str, embedding, embedding_model: str
    ) -> StoredMemory | None:
        self._validate_embedding_dimensions(embedding)
        vector = _vector_literal(embedding)
        with self._pool.connection() as connection, connection.transaction():
            result = connection.execute(
                """UPDATE memories SET embedding=%s::vector, embedding_model=%s
                WHERE user_id=%s AND memory_id=%s""",
                (vector, embedding_model, user_id, memory_id),
            )
            if result.rowcount == 0:
                return None
            return self._get_by_id(connection, user_id, memory_id)

    def create_session(self, session: ConversationSession, *, created_at) -> ManagedConversationSession:
        participants = json.dumps(
            [
                {"speaker_ref": item.speaker_ref, "user_id": item.user_id, "display_name": item.display_name}
                for item in session.participants
            ]
        )
        with self._pool.connection() as connection, connection.transaction():
            row = connection.execute(
                """SELECT * FROM conversation_sessions
                WHERE owner_user_id=%s AND session_id=%s FOR UPDATE""",
                (session.owner_user_id, session.session_id),
            ).fetchone()
            if row:
                managed = self._session(row)
                if managed.session != session:
                    raise ValueError("session_id already exists with different metadata")
                return managed
            connection.execute(
                """INSERT INTO conversation_sessions (
                    owner_user_id, session_id, started_at, game_id, participants,
                    status, created_at
                ) VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s)""",
                (
                    session.owner_user_id, session.session_id, session.started_at,
                    session.game_id, participants, SessionStatus.ACTIVE.value, created_at,
                ),
            )
            return self._get_session(connection, session.owner_user_id, session.session_id)

    def get_session(self, *, user_id: int, session_id: str) -> ManagedConversationSession | None:
        with self._pool.connection() as connection:
            return self._get_session(connection, user_id, session_id)

    def _get_session(self, connection, user_id, session_id):
        row = connection.execute(
            """SELECT * FROM conversation_sessions
            WHERE owner_user_id=%s AND session_id=%s""",
            (user_id, session_id),
        ).fetchone()
        return self._session(row) if row else None

    def append_session_event(self, event: ConversationEvent, *, max_events: int = 500) -> ConversationEvent:
        with self._pool.connection() as connection, connection.transaction():
            row = connection.execute(
                """SELECT * FROM conversation_sessions
                WHERE owner_user_id=%s AND session_id=%s FOR UPDATE""",
                (event.user_id, event.session_id),
            ).fetchone()
            if row is None:
                raise KeyError("session not found")
            managed = self._session(row)
            if managed.status != SessionStatus.ACTIVE:
                raise ValueError("session is already finalized")
            duplicate = connection.execute(
                """SELECT * FROM conversation_events
                WHERE owner_user_id=%s AND event_id=%s""",
                (event.user_id, event.event_id),
            ).fetchone()
            if duplicate:
                existing = self._event(duplicate)
                if existing != event:
                    raise ValueError("event_id already exists with different content")
                return existing
            count = connection.execute(
                """SELECT count(*) AS count FROM conversation_events
                WHERE owner_user_id=%s AND session_id=%s""",
                (event.user_id, event.session_id),
            ).fetchone()["count"]
            if count >= max_events:
                raise ValueError(f"session cannot contain more than {max_events} events")
            existing_events = self._list_events(connection, event.user_id, event.session_id)
            managed.session.validate_events(tuple(existing_events + [event]))
            connection.execute(
                """INSERT INTO conversation_events (
                    owner_user_id, event_id, session_id, speaker, content, created_at, speaker_ref
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (
                    event.user_id, event.event_id, event.session_id, event.speaker.value,
                    event.content, event.created_at, event.speaker_ref,
                ),
            )
            return event

    def list_session_events(self, *, user_id: int, session_id: str) -> list[ConversationEvent]:
        with self._pool.connection() as connection:
            if self._get_session(connection, user_id, session_id) is None:
                raise KeyError("session not found")
            return self._list_events(connection, user_id, session_id)

    def _list_events(self, connection, user_id, session_id):
        rows = connection.execute(
            """SELECT * FROM conversation_events
            WHERE owner_user_id=%s AND session_id=%s ORDER BY created_at, event_id""",
            (user_id, session_id),
        ).fetchall()
        return [self._event(row) for row in rows]

    def finalize_managed_session(
        self, *, user_id, session_id, finalized_at, extracted_count, selected_count, memory_ids
    ) -> ManagedConversationSession:
        with self._pool.connection() as connection, connection.transaction():
            row = connection.execute(
                """SELECT * FROM conversation_sessions
                WHERE owner_user_id=%s AND session_id=%s FOR UPDATE""",
                (user_id, session_id),
            ).fetchone()
            if row is None:
                raise KeyError("session not found")
            existing = self._session(row)
            if existing.status == SessionStatus.FINALIZED:
                return existing
            connection.execute(
                """UPDATE conversation_sessions SET status=%s, finalized_at=%s,
                extracted_count=%s, selected_count=%s, memory_ids=%s::jsonb
                WHERE owner_user_id=%s AND session_id=%s""",
                (
                    SessionStatus.FINALIZED.value, finalized_at, extracted_count,
                    selected_count, json.dumps(memory_ids), user_id, session_id,
                ),
            )
            return self._get_session(connection, user_id, session_id)

    def commit_session_finalization(
        self, *, user_id, session_id, expected_event_ids, finalized_at,
        extracted_count, prepared_memories
    ) -> FinalizationCommit:
        with self._pool.connection() as connection, connection.transaction():
            row = connection.execute(
                """SELECT * FROM conversation_sessions
                WHERE owner_user_id=%s AND session_id=%s FOR UPDATE""",
                (user_id, session_id),
            ).fetchone()
            if row is None:
                raise KeyError("session not found")
            existing = self._session(row)
            if existing.status == SessionStatus.FINALIZED:
                memories = tuple(
                    memory for memory_id in existing.memory_ids
                    for memory in [self._get_by_id(connection, user_id, memory_id)]
                    if memory is not None
                )
                return FinalizationCommit(existing, memories, True)
            actual_ids = tuple(
                event.event_id for event in self._list_events(connection, user_id, session_id)
            )
            if actual_ids != expected_event_ids:
                raise ValueError("session changed during finalization; retry")
            memories = tuple(
                self._upsert(
                    connection, item.candidate, finalized_at, item.expires_at,
                    item.embedding, item.embedding_model,
                )
                for item in prepared_memories
            )
            connection.execute(
                """UPDATE conversation_sessions SET status=%s, finalized_at=%s,
                extracted_count=%s, selected_count=%s, memory_ids=%s::jsonb
                WHERE owner_user_id=%s AND session_id=%s""",
                (
                    SessionStatus.FINALIZED.value, finalized_at, extracted_count,
                    len(memories), json.dumps(tuple(item.memory_id for item in memories)),
                    user_id, session_id,
                ),
            )
            finalized = self._get_session(connection, user_id, session_id)
            return FinalizationCommit(finalized, memories, False)

    def semantic_search(
        self, *, user_id, at, game_id, teammate_ids, query_embedding,
        embedding_model, limit
    ) -> SemanticSearchResult:
        self._validate_embedding_dimensions(query_embedding)
        vector = _vector_literal(query_embedding)
        if vector is None:
            return SemanticSearchResult((), 0)
        conditions = """
            user_id=%s AND (expires_at IS NULL OR expires_at > %s) AND (
                scope='user_global'
                OR (scope='user_game' AND %s::text IS NOT NULL AND game_id=%s)
                OR (scope='teammate_global' AND teammate_id = ANY(%s::bigint[]))
                OR (scope='teammate_game' AND %s::text IS NOT NULL AND game_id=%s
                    AND teammate_id = ANY(%s::bigint[]))
            )
        """
        normalized_game = game_id or ""
        parameters = (
            user_id, at, game_id, normalized_game, list(teammate_ids),
            game_id, normalized_game, list(teammate_ids),
        )
        with self._pool.connection() as connection:
            eligible_count = connection.execute(
                f"SELECT count(*) AS count FROM memories WHERE {conditions}", parameters
            ).fetchone()["count"]
            rows = connection.execute(
                f"""SELECT {MEMORY_COLUMNS},
                    (2.0 - (embedding <=> %s::vector)) / 2.0 AS similarity
                FROM memories WHERE {conditions}
                  AND embedding IS NOT NULL AND embedding_model=%s
                ORDER BY embedding <=> %s::vector LIMIT %s""",
                (vector, *parameters, embedding_model, vector, limit),
            ).fetchall()
        matches = []
        for row in rows:
            similarity = float(row["similarity"])
            if not math.isfinite(similarity):
                similarity = 0.5
            matches.append(
                SemanticMatch(
                    self._memory(row), max(0.0, min(1.0, similarity))
                )
            )
        return SemanticSearchResult(tuple(matches), int(eligible_count))

    def semantic_search_game_knowledge(
        self,
        *,
        game_id,
        query_embedding,
        embedding_model,
        limit,
    ) -> GameKnowledgeSemanticSearchResult:
        if not game_id.strip():
            raise ValueError("game_id cannot be empty")
        self._validate_embedding_dimensions(query_embedding)
        vector = _vector_literal(query_embedding)
        if vector is None:
            return GameKnowledgeSemanticSearchResult((), 0)
        with self._pool.connection() as connection:
            eligible_count = connection.execute(
                "SELECT count(*) AS count FROM game_knowledge WHERE game_id=%s",
                (game_id,),
            ).fetchone()["count"]
            rows = connection.execute(
                f"""SELECT {GAME_KNOWLEDGE_COLUMNS},
                    (2.0 - (embedding <=> %s::vector)) / 2.0 AS similarity
                FROM game_knowledge
                WHERE game_id=%s AND embedding IS NOT NULL
                  AND embedding_model=%s
                ORDER BY embedding <=> %s::vector LIMIT %s""",
                (vector, game_id, embedding_model, vector, limit),
            ).fetchall()
        matches = []
        for row in rows:
            similarity = float(row["similarity"])
            if not math.isfinite(similarity):
                similarity = 0.5
            matches.append(
                GameKnowledgeSemanticMatch(
                    self._game_knowledge(row),
                    max(0.0, min(1.0, similarity)),
                )
            )
        return GameKnowledgeSemanticSearchResult(
            tuple(matches), int(eligible_count)
        )

    def semantic_search_game_slang(
        self,
        *,
        game_id,
        query_embedding,
        embedding_model,
        limit,
    ) -> GameSlangSemanticSearchResult:
        if not game_id.strip():
            raise ValueError("game_id cannot be empty")
        self._validate_embedding_dimensions(query_embedding)
        vector = _vector_literal(query_embedding)
        if vector is None:
            return GameSlangSemanticSearchResult((), 0)
        with self._pool.connection() as connection:
            eligible_count = connection.execute(
                "SELECT count(*) AS count FROM game_slang WHERE game_id=%s",
                (game_id,),
            ).fetchone()["count"]
            rows = connection.execute(
                f"""SELECT {GAME_SLANG_COLUMNS},
                    (2.0 - (embedding <=> %s::vector)) / 2.0 AS similarity
                FROM game_slang
                WHERE game_id=%s AND embedding IS NOT NULL
                  AND embedding_model=%s
                ORDER BY embedding <=> %s::vector LIMIT %s""",
                (vector, game_id, embedding_model, vector, limit),
            ).fetchall()
        matches = []
        for row in rows:
            similarity = float(row["similarity"])
            if not math.isfinite(similarity):
                similarity = 0.5
            matches.append(
                GameSlangSemanticMatch(
                    self._game_slang(row),
                    max(0.0, min(1.0, similarity)),
                )
            )
        return GameSlangSemanticSearchResult(
            tuple(matches), int(eligible_count)
        )

    def semantic_search_toxic_phrases(
        self,
        *,
        query_embedding,
        embedding_model,
        limit,
    ) -> ToxicPhraseSemanticSearchResult:
        self._validate_embedding_dimensions(query_embedding)
        vector = _vector_literal(query_embedding)
        if vector is None:
            return ToxicPhraseSemanticSearchResult((), 0)
        with self._pool.connection() as connection:
            eligible_count = connection.execute(
                "SELECT count(*) AS count FROM toxic_phrases"
            ).fetchone()["count"]
            rows = connection.execute(
                f"""SELECT {TOXIC_PHRASE_COLUMNS},
                    (2.0 - (embedding <=> %s::vector)) / 2.0 AS similarity
                FROM toxic_phrases
                WHERE embedding IS NOT NULL AND embedding_model=%s
                ORDER BY embedding <=> %s::vector LIMIT %s""",
                (vector, embedding_model, vector, limit),
            ).fetchall()
        matches = []
        for row in rows:
            similarity = float(row["similarity"])
            if not math.isfinite(similarity):
                similarity = 0.5
            matches.append(
                ToxicPhraseSemanticMatch(
                    self._toxic_phrase(row),
                    max(0.0, min(1.0, similarity)),
                )
            )
        return ToxicPhraseSemanticSearchResult(
            tuple(matches), int(eligible_count)
        )

    def health_check(self) -> bool:
        try:
            with self._pool.connection() as connection:
                return connection.execute("SELECT 1 AS ok").fetchone()["ok"] == 1
        except Exception:
            return False

    def close(self) -> None:
        self._pool.close()

    @staticmethod
    def _memory(row: dict[str, Any]) -> StoredMemory:
        return StoredMemory(
            memory_id=str(row["memory_id"]),
            key=MemoryKey(
                user_id=row["user_id"], scope=MemoryScope(row["scope"]), slot=row["slot"],
                game_id=row["game_id"] or None, teammate_id=row["teammate_id"] or None,
            ),
            value=row["value"], content=row["content"], confidence=row["confidence"],
            importance=row["importance"], source_event_ids=tuple(row["source_event_ids"]),
            created_at=row["created_at"], updated_at=row["updated_at"],
            expires_at=row["expires_at"], embedding=_parse_vector(row["embedding_text"]),
            embedding_model=row["embedding_model"],
        )

    @staticmethod
    def _game_knowledge(row: dict[str, Any]) -> StoredGameKnowledge:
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
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            author=row["author"],
            publish_date=row["publish_date"],
            tags=tuple(row["tags"]),
            classification_reason=row["classification_reason"],
            embedding=_parse_vector(row["embedding_text"]),
            embedding_model=row["embedding_model"],
        )

    @staticmethod
    def _game_slang(row: dict[str, Any]) -> StoredGameSlang:
        return StoredGameSlang(
            game_id=row["game_id"],
            slang_id=row["slang_id"],
            term=row["term"],
            meaning=row["meaning"],
            category=row["category"],
            category_label=row["category_label"],
            confidence=row["confidence"],
            importance=row["importance"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            chinese_name=row["chinese_name"],
            map_name=row["map_name"],
            source=row["source"],
            tags=tuple(row["tags"]),
            embedding=_parse_vector(row["embedding_text"]),
            embedding_model=row["embedding_model"],
        )

    @staticmethod
    def _toxic_phrase(row: dict[str, Any]) -> StoredToxicPhrase:
        return StoredToxicPhrase(
            phrase_id=row["phrase_id"],
            phrase=row["phrase"],
            intensity=row["intensity"],
            source_url=row["source_url"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            tags=tuple(row["tags"]),
            embedding=_parse_vector(row["embedding_text"]),
            embedding_model=row["embedding_model"],
        )

    @staticmethod
    def _session(row: dict[str, Any]) -> ManagedConversationSession:
        participants = tuple(
            SessionParticipant(
                speaker_ref=item["speaker_ref"], user_id=item["user_id"],
                display_name=item.get("display_name"),
            )
            for item in row["participants"]
        )
        return ManagedConversationSession(
            session=ConversationSession(
                session_id=row["session_id"], owner_user_id=row["owner_user_id"],
                started_at=row["started_at"], game_id=row["game_id"], participants=participants,
            ),
            status=SessionStatus(row["status"]), created_at=row["created_at"],
            finalized_at=row["finalized_at"], extracted_count=row["extracted_count"],
            selected_count=row["selected_count"], memory_ids=tuple(row["memory_ids"]),
        )

    @staticmethod
    def _event(row: dict[str, Any]) -> ConversationEvent:
        return ConversationEvent(
            event_id=row["event_id"], session_id=row["session_id"],
            user_id=row["owner_user_id"], speaker=SpeakerType(row["speaker"]),
            content=row["content"], created_at=row["created_at"],
            speaker_ref=row["speaker_ref"],
        )
