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
    StoredMemory,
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
            if version > 2:
                raise RuntimeError(
                    f"database schema version {version} is newer than supported version 2"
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
            self._connection.execute("PRAGMA user_version=2")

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
