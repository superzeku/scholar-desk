"""SQLite WAL Multi-Turn Chat Sessions & Bounded Per-Session Conversation Memory.

Binding contracts:
- docs/SCHEMAS.md Section 1 (Least-Privilege DB access: `connect_ro` for reads, `connect_rw` for writes)
- docs/ARCHITECTURE.md Section 4 (Pointer-preserving compaction; no raw cross-session leakage)
- Lazy DDL creation via `ensure_chat_tables` so `init_db` preserves the exact 5 core tables.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from scholardesk.db import connect_ro, connect_rw
from scholardesk.schemas import StrictSchema

ChatRole = Literal["user", "assistant"]

DEFAULT_CHAT_TITLE = "Đoạn chat mới"
DEFAULT_CHAT_SESSION_LIMIT = 50
DEFAULT_MEMORY_MAX_TURNS = 6
DEFAULT_MEMORY_MAX_CHARS = 2000
MAX_ROLLING_SUMMARY_CHARS = 900
MAX_CHAT_TITLE_CHARS = 80

_DEFAULT_TITLE_CANDIDATES: frozenset[str] = frozenset(
    {
        "đoạn chat mới",
        "doan chat moi",
        "new chat",
        "new session",
        "phiên mới",
        "untitled",
    }
)

CHAT_STORE_DDL = """
CREATE TABLE IF NOT EXISTS chat_sessions (
    id              TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    subject         TEXT NOT NULL DEFAULT 'all',
    rolling_summary TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_chat_sessions_updated ON chat_sessions (updated_at DESC);

CREATE TABLE IF NOT EXISTS chat_messages (
    id                  TEXT PRIMARY KEY,
    session_id          TEXT NOT NULL,
    role                TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content             TEXT NOT NULL,
    raw_question        TEXT NOT NULL DEFAULT '',
    normalized_question TEXT NOT NULL DEFAULT '',
    response_json       TEXT,
    created_at          TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    FOREIGN KEY (session_id) REFERENCES chat_sessions (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages (session_id, created_at ASC);
"""

_ts_lock = threading.Lock()
_last_ts_us = 0
_initialized_chat_dbs: set[str] = set()
_init_dbs_lock = threading.Lock()


def _monotonic_utc_iso() -> str:
    """Generate a strictly increasing UTC ISO-8601 timestamp (microsecond precision)."""
    global _last_ts_us
    now_dt = datetime.now(UTC)
    now_us = int(now_dt.timestamp() * 1_000_000)
    with _ts_lock:
        if now_us <= _last_ts_us:
            now_us = _last_ts_us + 1
        _last_ts_us = now_us
    dt = datetime.fromtimestamp(now_us / 1_000_000, tz=UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def ensure_chat_tables(conn: sqlite3.Connection, db_key: str | None = None) -> None:
    """Lazily create `chat_sessions` and `chat_messages` tables with `ON DELETE CASCADE`."""
    if db_key is not None:
        with _init_dbs_lock:
            if db_key in _initialized_chat_dbs:
                return
    conn.executescript(CHAT_STORE_DDL)
    if db_key is not None:
        with _init_dbs_lock:
            _initialized_chat_dbs.add(db_key)


def _has_chat_tables(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'chat_sessions';"
    ).fetchone()
    return row is not None


def _clean_non_empty(value: str, *, field_name: str, max_len: int | None = None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    cleaned = " ".join(value.replace("\x00", "").strip().split())
    if not cleaned:
        raise ValueError(f"{field_name} must be a non-empty string.")
    if max_len is not None and len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip()
    return cleaned


def _auto_title_from_question(question: str) -> str:
    cleaned = " ".join(question.replace("\x00", "").strip().split())
    if not cleaned:
        return DEFAULT_CHAT_TITLE
    if len(cleaned) <= 72:
        return cleaned
    trimmed = cleaned[:72].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return f"{trimmed or cleaned[:72]}…"


class ChatSessionRecord(StrictSchema):
    """Persistent multi-turn chat session metadata row."""

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    subject: str = Field(default="all", min_length=1)
    rolling_summary: str = ""
    created_at: str = Field(min_length=1)
    updated_at: str = Field(min_length=1)
    message_count: int = Field(default=0, ge=0)


class ChatMessageRecord(StrictSchema):
    """Persistent chat message row with optional full AskResponse JSON payload."""

    id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    role: ChatRole
    content: str
    raw_question: str = ""
    normalized_question: str = ""
    response: dict[str, Any] | None = None
    created_at: str = Field(min_length=1)


class ConversationMemory(StrictSchema):
    """Bounded per-session conversation memory for normalizer and QA synthesis."""

    session_id: str | None = None
    rolling_summary: str = ""
    recent_turns: list[tuple[str, str]] = Field(default_factory=list)
    total_chars: int = Field(default=0, ge=0)


def _row_to_session(row: sqlite3.Row) -> ChatSessionRecord:
    return ChatSessionRecord(
        id=str(row["id"]),
        title=str(row["title"]),
        subject=str(row["subject"] or "all"),
        rolling_summary=str(row["rolling_summary"] or ""),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
        message_count=int(row["message_count"]) if "message_count" in row.keys() else 0,
    )


def _row_to_message(row: sqlite3.Row) -> ChatMessageRecord:
    raw_resp = row["response_json"]
    parsed_resp: dict[str, Any] | None = None
    if isinstance(raw_resp, str) and raw_resp.strip():
        try:
            loaded = json.loads(raw_resp)
            if isinstance(loaded, dict):
                parsed_resp = loaded
        except json.JSONDecodeError:
            parsed_resp = None
    return ChatMessageRecord(
        id=str(row["id"]),
        session_id=str(row["session_id"]),
        role="assistant" if str(row["role"]) == "assistant" else "user",
        content=str(row["content"]),
        raw_question=str(row["raw_question"] or ""),
        normalized_question=str(row["normalized_question"] or ""),
        response=parsed_resp,
        created_at=str(row["created_at"]),
    )


def _compact_older_messages_to_summary(
    older_messages: list[ChatMessageRecord],
    *,
    existing_summary: str = "",
    max_chars: int = MAX_ROLLING_SUMMARY_CHARS,
) -> str:
    """Deterministically compact earlier chat messages into a bounded rolling summary."""
    parts: list[str] = []
    if existing_summary.strip():
        parts.append(existing_summary.strip())

    for msg in older_messages:
        clean = " ".join(msg.content.replace("\x00", "").split())
        if not clean:
            continue
        label = "User" if msg.role == "user" else "Assistant"
        snippet = clean[:140].rstrip() + ("…" if len(clean) > 140 else "")
        line = f"{label}: {snippet}"
        if line not in parts:
            parts.append(line)

    if not parts:
        return ""

    # Keep the earliest topic anchor plus the newest compacted points within max_chars.
    joined = " | ".join(parts)
    if len(joined) <= max_chars:
        return joined

    first = parts[0][:220]
    tail: list[str] = []
    budget = max(120, max_chars - len(first) - 6)
    used = 0
    for item in reversed(parts[1:]):
        cost = len(item) + (3 if tail else 0)
        if used + cost > budget:
            break
        tail.append(item)
        used += cost
    tail.reverse()
    if tail:
        return f"{first} | " + " | ".join(tail)
    return joined[:max_chars].rstrip()


def _select_bounded_window(
    messages: list[ChatMessageRecord],
    *,
    max_turns: int,
    max_chars: int,
) -> tuple[list[tuple[str, str]], list[ChatMessageRecord], int]:
    """Split messages into `(recent_turns_within_budget, overflow_older_messages, total_chars)`."""
    if not messages or max_turns < 1 or max_chars < 64:
        return [], list(messages), 0

    max_msgs = max_turns * 2
    tail_candidates = messages[-max_msgs:]
    overflow = list(messages[:-max_msgs]) if len(messages) > max_msgs else []

    per_user_cap = 320
    per_assistant_cap = 520

    selected_rev: list[tuple[str, str]] = []
    used_chars = 0
    kept_from_tail = 0

    for msg in reversed(tail_candidates):
        clean = " ".join(msg.content.replace("\x00", "").split())
        if not clean:
            continue
        cap = per_user_cap if msg.role == "user" else per_assistant_cap
        if len(clean) > cap:
            clean = clean[:cap].rstrip() + "…"

        if selected_rev and used_chars + len(clean) > max_chars:
            break
        if not selected_rev and len(clean) > max_chars:
            clean = clean[:max_chars].rstrip()

        selected_rev.append((msg.role, clean))
        used_chars += len(clean)
        kept_from_tail += 1

    if kept_from_tail < len(tail_candidates):
        dropped_from_tail = tail_candidates[: len(tail_candidates) - kept_from_tail]
        overflow.extend(dropped_from_tail)

    selected_rev.reverse()
    return selected_rev, overflow, used_chars


class ChatSessionStore:
    """SQLite WAL store for persistent multi-turn chat sessions and conversation memory.

    - Read paths strictly use `connect_ro` (`mode=ro`).
    - Write paths strictly use `connect_rw` (`mode=rwc`).
    - Deleting a chat session cascades only `chat_messages` (zero filesystem mutations).
    """

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path).resolve()

    # ------------------------------------------------------------------
    # Read-Only Operations (`mode=ro`)
    # ------------------------------------------------------------------

    def list_sessions(self, *, limit: int = DEFAULT_CHAT_SESSION_LIMIT) -> list[ChatSessionRecord]:
        if limit < 1:
            raise ValueError(f"limit must be >= 1; got {limit}.")
        if not self.db_path.is_file():
            return []
        conn = connect_ro(self.db_path)
        try:
            if not _has_chat_tables(conn):
                return []
            rows = conn.execute(
                """
                SELECT
                    s.id,
                    s.title,
                    s.subject,
                    s.rolling_summary,
                    s.created_at,
                    s.updated_at,
                    (SELECT COUNT(*) FROM chat_messages m WHERE m.session_id = s.id) AS message_count
                FROM chat_sessions s
                ORDER BY s.updated_at DESC, s.rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [_row_to_session(row) for row in rows]
        finally:
            conn.close()

    def get_session(self, session_id: str) -> ChatSessionRecord | None:
        cleaned_id = _clean_non_empty(session_id, field_name="session_id")
        if not self.db_path.is_file():
            return None
        conn = connect_ro(self.db_path)
        try:
            if not _has_chat_tables(conn):
                return None
            row = conn.execute(
                """
                SELECT
                    s.id,
                    s.title,
                    s.subject,
                    s.rolling_summary,
                    s.created_at,
                    s.updated_at,
                    (SELECT COUNT(*) FROM chat_messages m WHERE m.session_id = s.id) AS message_count
                FROM chat_sessions s
                WHERE s.id = ?
                """,
                (cleaned_id,),
            ).fetchone()
            return _row_to_session(row) if row is not None else None
        finally:
            conn.close()

    def get_messages(self, session_id: str) -> list[ChatMessageRecord]:
        cleaned_id = _clean_non_empty(session_id, field_name="session_id")
        if not self.db_path.is_file():
            return []
        conn = connect_ro(self.db_path)
        try:
            if not _has_chat_tables(conn):
                return []
            rows = conn.execute(
                """
                SELECT
                    id, session_id, role, content, raw_question,
                    normalized_question, response_json, created_at
                FROM chat_messages
                WHERE session_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (cleaned_id,),
            ).fetchall()
            return [_row_to_message(row) for row in rows]
        finally:
            conn.close()

    def build_memory(
        self,
        session_id: str | None,
        *,
        max_turns: int = DEFAULT_MEMORY_MAX_TURNS,
        max_chars: int = DEFAULT_MEMORY_MAX_CHARS,
    ) -> ConversationMemory:
        """Build bounded per-session memory (sliding window + rolling summary).

        Strictly scoped to `session_id`; returns empty memory when `session_id` is None or unknown.
        """
        if not session_id or not session_id.strip():
            return ConversationMemory(session_id=None, rolling_summary="", recent_turns=[], total_chars=0)
        session = self.get_session(session_id)
        if session is None:
            return ConversationMemory(session_id=None, rolling_summary="", recent_turns=[], total_chars=0)

        messages = self.get_messages(session.id)
        if not messages:
            return ConversationMemory(
                session_id=session.id,
                rolling_summary=session.rolling_summary,
                recent_turns=[],
                total_chars=len(session.rolling_summary),
            )

        recent_turns, overflow, used_chars = _select_bounded_window(
            messages,
            max_turns=max_turns,
            max_chars=max_chars,
        )
        summary = session.rolling_summary
        if overflow:
            summary = _compact_older_messages_to_summary(
                overflow,
                existing_summary=summary,
                max_chars=MAX_ROLLING_SUMMARY_CHARS,
            )

        return ConversationMemory(
            session_id=session.id,
            rolling_summary=summary,
            recent_turns=recent_turns,
            total_chars=used_chars,
        )

    # ------------------------------------------------------------------
    # Write Operations (`mode=rwc`)
    # ------------------------------------------------------------------

    def create_session(
        self,
        *,
        title: str = DEFAULT_CHAT_TITLE,
        subject: str = "all",
        session_id: str | None = None,
    ) -> ChatSessionRecord:
        cleaned_title = _clean_non_empty(title or DEFAULT_CHAT_TITLE, field_name="title", max_len=MAX_CHAT_TITLE_CHARS)
        cleaned_subject = _clean_non_empty(subject or "all", field_name="subject", max_len=64)
        new_id = (
            _clean_non_empty(session_id, field_name="session_id", max_len=128)
            if session_id is not None and session_id.strip()
            else f"chat_{uuid.uuid4().hex[:16]}"
        )
        now = _monotonic_utc_iso()

        conn = connect_rw(self.db_path)
        try:
            ensure_chat_tables(conn, str(self.db_path))
            conn.execute(
                """
                INSERT INTO chat_sessions (id, title, subject, rolling_summary, created_at, updated_at)
                VALUES (?, ?, ?, '', ?, ?)
                """,
                (new_id, cleaned_title, cleaned_subject, now, now),
            )
            row = conn.execute(
                """
                SELECT id, title, subject, rolling_summary, created_at, updated_at, 0 AS message_count
                FROM chat_sessions
                WHERE id = ?
                """,
                (new_id,),
            ).fetchone()
            conn.commit()
            assert row is not None
            return _row_to_session(row)
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def rename_session(self, session_id: str, title: str) -> ChatSessionRecord | None:
        cleaned_id = _clean_non_empty(session_id, field_name="session_id")
        cleaned_title = _clean_non_empty(title, field_name="title", max_len=MAX_CHAT_TITLE_CHARS)
        now = _monotonic_utc_iso()

        conn = connect_rw(self.db_path)
        try:
            ensure_chat_tables(conn, str(self.db_path))
            cur = conn.execute(
                """
                UPDATE chat_sessions
                SET title = ?, updated_at = ?
                WHERE id = ?
                """,
                (cleaned_title, now, cleaned_id),
            )
            if cur.rowcount == 0:
                conn.rollback()
                return None
            row = conn.execute(
                """
                SELECT
                    s.id, s.title, s.subject, s.rolling_summary, s.created_at, s.updated_at,
                    (SELECT COUNT(*) FROM chat_messages m WHERE m.session_id = s.id) AS message_count
                FROM chat_sessions s
                WHERE s.id = ?
                """,
                (cleaned_id,),
            ).fetchone()
            conn.commit()
            return _row_to_session(row) if row is not None else None
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def delete_session(self, session_id: str) -> bool:
        cleaned_id = _clean_non_empty(session_id, field_name="session_id")
        if not self.db_path.is_file():
            return False
        conn = connect_rw(self.db_path)
        try:
            ensure_chat_tables(conn, str(self.db_path))
            cur = conn.execute("DELETE FROM chat_sessions WHERE id = ?", (cleaned_id,))
            deleted = cur.rowcount > 0
            conn.commit()
            return deleted
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def append_message(
        self,
        session_id: str,
        *,
        role: ChatRole,
        content: str,
        raw_question: str = "",
        normalized_question: str = "",
        response_payload: dict[str, Any] | None = None,
    ) -> ChatMessageRecord:
        cleaned_id = _clean_non_empty(session_id, field_name="session_id")
        cleaned_content = content.replace("\x00", "").strip()
        if not cleaned_content:
            raise ValueError("content must be non-empty.")

        msg_id = f"cmsg_{uuid.uuid4().hex[:16]}"
        now = _monotonic_utc_iso()
        resp_json = (
            json.dumps(response_payload, sort_keys=True, ensure_ascii=False)
            if response_payload is not None
            else None
        )

        conn = connect_rw(self.db_path)
        try:
            ensure_chat_tables(conn, str(self.db_path))
            conn.execute("BEGIN IMMEDIATE;")
            exists = conn.execute("SELECT 1 FROM chat_sessions WHERE id = ?", (cleaned_id,)).fetchone()
            if exists is None:
                raise LookupError(f"CHAT_SESSION_NOT_FOUND: chat session '{cleaned_id}' does not exist.")

            conn.execute(
                """
                INSERT INTO chat_messages (
                    id, session_id, role, content, raw_question,
                    normalized_question, response_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    cleaned_id,
                    role,
                    cleaned_content,
                    raw_question.replace("\x00", "").strip(),
                    normalized_question.replace("\x00", "").strip(),
                    resp_json,
                    now,
                ),
            )
            conn.execute("UPDATE chat_sessions SET updated_at = ? WHERE id = ?", (now, cleaned_id))
            row = conn.execute(
                """
                SELECT
                    id, session_id, role, content, raw_question,
                    normalized_question, response_json, created_at
                FROM chat_messages
                WHERE id = ?
                """,
                (msg_id,),
            ).fetchone()
            conn.commit()
            assert row is not None
            return _row_to_message(row)
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def record_turn(
        self,
        session_id: str,
        *,
        raw_question: str,
        normalized_question: str,
        assistant_content: str,
        response_payload: dict[str, Any] | None = None,
        auto_title_if_default: bool = True,
    ) -> tuple[ChatMessageRecord, ChatMessageRecord]:
        """Atomically persist user + assistant turn, auto-title new sessions, and maintain rolling_summary."""
        cleaned_id = _clean_non_empty(session_id, field_name="session_id")
        clean_raw_q = raw_question.replace("\x00", "").strip()
        clean_norm_q = (normalized_question or raw_question).replace("\x00", "").strip()
        clean_assistant = assistant_content.replace("\x00", "").strip()
        if not clean_raw_q:
            raise ValueError("raw_question must be non-empty.")
        if not clean_assistant:
            clean_assistant = "(No response text)"

        user_msg_id = f"cmsg_{uuid.uuid4().hex[:16]}"
        asst_msg_id = f"cmsg_{uuid.uuid4().hex[:16]}"
        ts_user = _monotonic_utc_iso()
        ts_asst = _monotonic_utc_iso()
        resp_json = (
            json.dumps(response_payload, sort_keys=True, ensure_ascii=False)
            if response_payload is not None
            else None
        )

        conn = connect_rw(self.db_path)
        try:
            ensure_chat_tables(conn, str(self.db_path))
            conn.execute("BEGIN IMMEDIATE;")
            sess_row = conn.execute(
                "SELECT id, title, rolling_summary FROM chat_sessions WHERE id = ?",
                (cleaned_id,),
            ).fetchone()
            if sess_row is None:
                raise LookupError(f"CHAT_SESSION_NOT_FOUND: chat session '{cleaned_id}' does not exist.")

            existing_count = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM chat_messages WHERE session_id = ?",
                    (cleaned_id,),
                ).fetchone()["cnt"]
            )

            conn.execute(
                """
                INSERT INTO chat_messages (
                    id, session_id, role, content, raw_question,
                    normalized_question, response_json, created_at
                )
                VALUES (?, ?, 'user', ?, ?, ?, NULL, ?)
                """,
                (user_msg_id, cleaned_id, clean_raw_q, clean_raw_q, clean_norm_q, ts_user),
            )
            conn.execute(
                """
                INSERT INTO chat_messages (
                    id, session_id, role, content, raw_question,
                    normalized_question, response_json, created_at
                )
                VALUES (?, ?, 'assistant', ?, ?, ?, ?, ?)
                """,
                (asst_msg_id, cleaned_id, clean_assistant, clean_raw_q, clean_norm_q, resp_json, ts_asst),
            )

            new_title = str(sess_row["title"])
            if (
                auto_title_if_default
                and existing_count == 0
                and new_title.strip().casefold() in _DEFAULT_TITLE_CANDIDATES
            ):
                new_title = _auto_title_from_question(clean_raw_q)

            # Update rolling_summary automatically once session exceeds sliding window (6 turns = 12 msgs)
            rolling_summary = str(sess_row["rolling_summary"] or "")
            total_after = existing_count + 2
            max_window_msgs = DEFAULT_MEMORY_MAX_TURNS * 2
            if total_after > max_window_msgs:
                all_rows = conn.execute(
                    """
                    SELECT
                        id, session_id, role, content, raw_question,
                        normalized_question, response_json, created_at
                    FROM chat_messages
                    WHERE session_id = ?
                    ORDER BY created_at ASC, rowid ASC
                    """,
                    (cleaned_id,),
                ).fetchall()
                older_msgs = [_row_to_message(r) for r in all_rows[:-max_window_msgs]]
                rolling_summary = _compact_older_messages_to_summary(
                    older_msgs,
                    existing_summary="",
                    max_chars=MAX_ROLLING_SUMMARY_CHARS,
                )

            conn.execute(
                """
                UPDATE chat_sessions
                SET title = ?, rolling_summary = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_title, rolling_summary, ts_asst, cleaned_id),
            )

            u_row = conn.execute(
                """
                SELECT id, session_id, role, content, raw_question,
                       normalized_question, response_json, created_at
                FROM chat_messages WHERE id = ?
                """,
                (user_msg_id,),
            ).fetchone()
            a_row = conn.execute(
                """
                SELECT id, session_id, role, content, raw_question,
                       normalized_question, response_json, created_at
                FROM chat_messages WHERE id = ?
                """,
                (asst_msg_id,),
            ).fetchone()
            conn.commit()
            assert u_row is not None and a_row is not None
            return _row_to_message(u_row), _row_to_message(a_row)
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
