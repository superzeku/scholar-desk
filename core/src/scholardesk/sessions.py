"""SQLite WAL Study Session & Message Persistence with Least-Privilege Separation (Slice 13).

Binding contracts:
- docs/SCHEMAS.md Section 1 (Least-Privilege Database Access Law: mode=ro vs mode=rwc)
- docs/SCHEMAS.md Section 2 (study_sessions & study_messages tables, FK, CHECK, UNIQUE)
- .agents/rules/python-core.md Section 3 (SQLite WAL & Least-Privilege Access)
- .agents/rules/security-and-eval.md Section 1 (Single-Subject Session Isolation)
- plans/milestone-2-local-rag.md Slice 13
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Sequence
from pathlib import Path

from scholardesk.db import connect_ro, connect_rw
from scholardesk.qa_engine import QAResult
from scholardesk.rag_schemas import (
    Citation,
    GroundedAnswer,
    StudyMessageRecord,
    StudySessionRecord,
)
from scholardesk.retrieval import SubjectFilterRequiredError

MAX_SUBJECT_LENGTH = 64
DEFAULT_SESSION_LIMIT = 20


class SubjectMismatchError(ValueError):
    """Ring-1 containment error raised when appending a turn from a different subject."""

    code: str = "SUBJECT_MISMATCH"

    def __init__(self, *, session_subject: str, incoming_subject: str) -> None:
        super().__init__(
            f"SUBJECT_MISMATCH: cannot append subject '{incoming_subject}' "
            f"into session bound to subject '{session_subject}'."
        )
        self.session_subject = session_subject
        self.incoming_subject = incoming_subject


class SessionNotFoundError(LookupError):
    """Domain error raised when referencing an unknown study session_id."""

    code: str = "SESSION_NOT_FOUND"

    def __init__(self, session_id: str) -> None:
        super().__init__(f"SESSION_NOT_FOUND: study session '{session_id}' does not exist.")
        self.session_id = session_id


def _validate_subject(subject: str) -> str:
    if not isinstance(subject, str) or not subject.strip():
        raise SubjectFilterRequiredError(
            "A non-empty subject is mandatory for all study session operations."
        )
    cleaned = subject.strip()
    if "\x00" in cleaned:
        raise SubjectFilterRequiredError("Subject must not contain null bytes.")
    if len(cleaned) > MAX_SUBJECT_LENGTH:
        raise ValueError(f"Subject length must be <= {MAX_SUBJECT_LENGTH} characters.")
    return cleaned


def _validate_non_empty(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    cleaned = value.strip()
    if "\x00" in cleaned:
        raise ValueError(f"{field_name} must not contain null bytes.")
    return cleaned


def _row_to_session(row: sqlite3.Row) -> StudySessionRecord:
    return StudySessionRecord(
        session_id=str(row["session_id"]),
        subject=str(row["subject"]),
        title=str(row["title"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _row_to_message(row: sqlite3.Row) -> StudyMessageRecord:
    raw_citations = json.loads(str(row["citations_json"]))
    raw_chunk_ids = json.loads(str(row["chunk_ids_json"]))
    citations = [Citation.model_validate(item) for item in raw_citations]
    chunk_ids = [str(cid) for cid in raw_chunk_ids]
    verdict = row["gate_verdict"] if row["gate_verdict"] is not None else "NA"
    return StudyMessageRecord(
        message_id=str(row["message_id"]),
        session_id=str(row["session_id"]),
        turn_index=int(row["turn_index"]),
        role=str(row["role"]),
        content=str(row["content"]),
        citations=citations,
        chunk_ids=chunk_ids,
        gate_verdict=verdict,
        created_at=str(row["created_at"]),
    )


class StudySessionStore:
    """SQLite WAL store for single-subject study sessions and citation logs.

    Read paths strictly open SQLite with `connect_ro` (`mode=ro`).
    Write paths strictly open SQLite with `connect_rw` (`mode=rwc`).
    Deleting a study session only removes SQLite session metadata/messages (ON DELETE CASCADE)
    and never touches Vault files or `documents` / `file_ops_log`.
    """

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path).resolve()

    # ------------------------------------------------------------------
    # Read-Only Operations (strictly mode=ro via connect_ro)
    # ------------------------------------------------------------------

    def list_sessions(
        self,
        *,
        subject: str | None = None,
        limit: int = DEFAULT_SESSION_LIMIT,
    ) -> list[StudySessionRecord]:
        """List study sessions (optionally filtered by subject) using read-only SQLite access."""
        cleaned_subject = _validate_subject(subject) if subject is not None else None
        if limit < 1:
            raise ValueError(f"limit must be >= 1; got {limit}.")

        conn = connect_ro(self.db_path)
        try:
            if cleaned_subject is not None:
                rows = conn.execute(
                    """
                    SELECT session_id, subject, title, created_at, updated_at
                    FROM study_sessions
                    WHERE subject = ?
                    ORDER BY updated_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (cleaned_subject, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT session_id, subject, title, created_at, updated_at
                    FROM study_sessions
                    ORDER BY updated_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [_row_to_session(row) for row in rows]
        finally:
            conn.close()

    def get_session(self, session_id: str) -> StudySessionRecord | None:
        """Fetch a single study session by ID using read-only SQLite access."""
        cleaned_id = _validate_non_empty(session_id, field_name="session_id")
        conn = connect_ro(self.db_path)
        try:
            row = conn.execute(
                """
                SELECT session_id, subject, title, created_at, updated_at
                FROM study_sessions
                WHERE session_id = ?
                """,
                (cleaned_id,),
            ).fetchone()
            return _row_to_session(row) if row is not None else None
        finally:
            conn.close()

    def get_messages(self, session_id: str) -> list[StudyMessageRecord]:
        """Fetch all append-only messages for a session in chronological order (mode=ro)."""
        cleaned_id = _validate_non_empty(session_id, field_name="session_id")
        conn = connect_ro(self.db_path)
        try:
            exists = conn.execute(
                "SELECT 1 FROM study_sessions WHERE session_id = ?",
                (cleaned_id,),
            ).fetchone()
            if exists is None:
                raise SessionNotFoundError(cleaned_id)

            rows = conn.execute(
                """
                SELECT
                    message_id, session_id, turn_index, role, content,
                    citations_json, chunk_ids_json, gate_verdict, created_at
                FROM study_messages
                WHERE session_id = ?
                ORDER BY turn_index ASC
                """,
                (cleaned_id,),
            ).fetchall()
            return [_row_to_message(row) for row in rows]
        finally:
            conn.close()

    def get_history_for_prompt(
        self,
        session_id: str,
        *,
        max_messages: int | None = None,
    ) -> list[tuple[str, str]]:
        """Return append-only `(role, content)` tuples for Layer-1 QA prompt Segment 3 (mode=ro)."""
        if max_messages is not None and max_messages < 1:
            raise ValueError(f"max_messages must be >= 1; got {max_messages}.")
        messages = self.get_messages(session_id)
        if max_messages is not None:
            messages = messages[-max_messages:]
        return [(msg.role, msg.content) for msg in messages]

    # ------------------------------------------------------------------
    # Append-Only Write Operations (strictly mode=rwc via connect_rw)
    # ------------------------------------------------------------------

    def create_session(
        self,
        *,
        subject: str,
        title: str,
        session_id: str | None = None,
    ) -> StudySessionRecord:
        """Create a new single-subject study session in SQLite WAL."""
        cleaned_subject = _validate_subject(subject)
        cleaned_title = _validate_non_empty(title, field_name="title")
        new_id = (
            _validate_non_empty(session_id, field_name="session_id")
            if session_id is not None
            else f"sess_{uuid.uuid4().hex[:16]}"
        )

        conn = connect_rw(self.db_path)
        try:
            conn.execute(
                """
                INSERT INTO study_sessions (session_id, subject, title)
                VALUES (?, ?, ?)
                """,
                (new_id, cleaned_subject, cleaned_title),
            )
            row = conn.execute(
                """
                SELECT session_id, subject, title, created_at, updated_at
                FROM study_sessions
                WHERE session_id = ?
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

    def append_user_message(self, session_id: str, content: str) -> StudyMessageRecord:
        """Append a user message to an existing study session with monotonic turn_index."""
        cleaned_id = _validate_non_empty(session_id, field_name="session_id")
        cleaned_content = _validate_non_empty(content, field_name="content")

        conn = connect_rw(self.db_path)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            session_row = conn.execute(
                "SELECT subject FROM study_sessions WHERE session_id = ?",
                (cleaned_id,),
            ).fetchone()
            if session_row is None:
                raise SessionNotFoundError(cleaned_id)

            msg = self._insert_message(
                conn,
                session_id=cleaned_id,
                role="user",
                content=cleaned_content,
                citations=[],
                chunk_ids=[],
                gate_verdict="NA",
            )
            self._touch_session(conn, cleaned_id)
            conn.commit()
            return msg
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def append_assistant_answer(
        self,
        session_id: str,
        answer: GroundedAnswer,
        *,
        retrieved_chunk_ids: Sequence[str] = (),
    ) -> StudyMessageRecord:
        """Append a GroundedAnswer (GROUNDED or REFUSED) with sorted citation audit JSON."""
        cleaned_id = _validate_non_empty(session_id, field_name="session_id")
        incoming_subject = _validate_subject(answer.subject)

        conn = connect_rw(self.db_path)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            session_row = conn.execute(
                "SELECT subject FROM study_sessions WHERE session_id = ?",
                (cleaned_id,),
            ).fetchone()
            if session_row is None:
                raise SessionNotFoundError(cleaned_id)

            bound_subject = str(session_row["subject"])
            if bound_subject != incoming_subject:
                raise SubjectMismatchError(
                    session_subject=bound_subject,
                    incoming_subject=incoming_subject,
                )

            msg = self._insert_message(
                conn,
                session_id=cleaned_id,
                role="assistant",
                content=answer.answer_markdown,
                citations=answer.citations,
                chunk_ids=list(retrieved_chunk_ids),
                gate_verdict=answer.status,
            )
            self._touch_session(conn, cleaned_id)
            conn.commit()
            return msg
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def append_assistant_message(
        self,
        session_id: str,
        answer: GroundedAnswer,
        *,
        retrieved_chunk_ids: Sequence[str] = (),
    ) -> StudyMessageRecord:
        """Alias for append_assistant_answer enforcing single-subject citation persistence."""
        return self.append_assistant_answer(
            session_id,
            answer,
            retrieved_chunk_ids=retrieved_chunk_ids,
        )

    def record_qa_turn(
        self,
        session_id: str,
        *,
        question: str,
        qa_result: QAResult | None = None,
        answer: GroundedAnswer | None = None,
        retrieved_chunk_ids: Sequence[str] = (),
    ) -> tuple[StudyMessageRecord, StudyMessageRecord]:
        """Atomically persist a (user question, assistant GroundedAnswer) pair in one transaction.

        Validates session existence and single-subject binding BEFORE inserting either row so
        cross-subject contamination never leaves a partial user turn behind.
        """
        cleaned_id = _validate_non_empty(session_id, field_name="session_id")
        cleaned_question = _validate_non_empty(question, field_name="question")

        if qa_result is not None and answer is not None:
            raise ValueError("Provide either qa_result or answer, not both.")
        if qa_result is not None:
            resolved_answer = qa_result.answer
            resolved_chunk_ids = list(qa_result.trace.retrieved_chunk_ids)
        elif answer is not None:
            resolved_answer = answer
            resolved_chunk_ids = list(retrieved_chunk_ids)
        else:
            raise ValueError("Either qa_result or answer must be provided.")

        incoming_subject = _validate_subject(resolved_answer.subject)

        conn = connect_rw(self.db_path)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            session_row = conn.execute(
                "SELECT subject FROM study_sessions WHERE session_id = ?",
                (cleaned_id,),
            ).fetchone()
            if session_row is None:
                raise SessionNotFoundError(cleaned_id)

            bound_subject = str(session_row["subject"])
            if bound_subject != incoming_subject:
                raise SubjectMismatchError(
                    session_subject=bound_subject,
                    incoming_subject=incoming_subject,
                )

            user_msg = self._insert_message(
                conn,
                session_id=cleaned_id,
                role="user",
                content=cleaned_question,
                citations=[],
                chunk_ids=[],
                gate_verdict="NA",
            )
            assistant_msg = self._insert_message(
                conn,
                session_id=cleaned_id,
                role="assistant",
                content=resolved_answer.answer_markdown,
                citations=resolved_answer.citations,
                chunk_ids=resolved_chunk_ids,
                gate_verdict=resolved_answer.status,
            )
            self._touch_session(conn, cleaned_id)
            conn.commit()
            return user_msg, assistant_msg
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def delete_session(self, session_id: str) -> bool:
        """Delete a study session and its cascaded study_messages rows from SQLite WAL.

        Returns True if the session existed and was deleted, or False if not found.
        Never touches the filesystem, `documents`, or `file_ops_log`.
        """
        cleaned_id = _validate_non_empty(session_id, field_name="session_id")
        conn = connect_rw(self.db_path)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            cursor = conn.execute(
                "DELETE FROM study_sessions WHERE session_id = ?",
                (cleaned_id,),
            )
            deleted = cursor.rowcount > 0
            conn.commit()
            return deleted
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Internal Helpers (called inside an active BEGIN IMMEDIATE tx)
    # ------------------------------------------------------------------

    @staticmethod
    def _insert_message(
        conn: sqlite3.Connection,
        *,
        session_id: str,
        role: str,
        content: str,
        citations: Sequence[Citation],
        chunk_ids: Sequence[str],
        gate_verdict: str,
    ) -> StudyMessageRecord:
        turn_row = conn.execute(
            "SELECT COALESCE(MAX(turn_index), -1) + 1 AS next_turn FROM study_messages WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        next_turn = int(turn_row["next_turn"]) if turn_row is not None else 0
        message_id = f"msg_{uuid.uuid4().hex[:16]}"
        citations_json = json.dumps([c.model_dump() for c in citations], sort_keys=True)
        chunk_ids_json = json.dumps(list(chunk_ids))

        conn.execute(
            """
            INSERT INTO study_messages (
                message_id, session_id, turn_index, role, content,
                citations_json, chunk_ids_json, gate_verdict
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                message_id,
                session_id,
                next_turn,
                role,
                content,
                citations_json,
                chunk_ids_json,
                gate_verdict,
            ),
        )
        row = conn.execute(
            """
            SELECT
                message_id, session_id, turn_index, role, content,
                citations_json, chunk_ids_json, gate_verdict, created_at
            FROM study_messages
            WHERE message_id = ?
            """,
            (message_id,),
        ).fetchone()
        assert row is not None
        return _row_to_message(row)

    @staticmethod
    def _touch_session(conn: sqlite3.Connection, session_id: str) -> None:
        conn.execute(
            """
            UPDATE study_sessions
            SET updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
            WHERE session_id = ?
            """,
            (session_id,),
        )
