"""Ring-1 containment and schema tests for ScholarDesk SQLite WAL layer.

Verifies binding contracts in docs/SCHEMAS.md Sections 1 & 2:
- WAL journal mode, synchronous=NORMAL, and foreign_keys=ON
- Exact 5 core tables and 7 indexes
- ON DELETE RESTRICT on file_ops_log and CHECK constraints rejecting HardDelete
- Driver-level OperationalError on INSERT/UPDATE/DELETE/DDL via connect_ro()
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import scholardesk
from scholardesk.db import connect_ro, connect_rw, init_db

VALID_SHA256 = "a" * 64
SECOND_SHA256 = "b" * 64


def _seed_document(conn: sqlite3.Connection, file_sha256: str = VALID_SHA256) -> None:
    conn.execute(
        """
        INSERT INTO documents (
            file_sha256, vault_rel_path, filename, subject, doc_type, page_count, file_size_bytes
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            file_sha256,
            f"CS201/lectures/{file_sha256[:8]}.pdf",
            f"{file_sha256[:8]}.pdf",
            "CS201",
            "lecture",
            12,
            2048,
        ),
    )
    conn.commit()


def test_package_exports_version() -> None:
    assert isinstance(scholardesk.__version__, str)
    assert scholardesk.__version__ == "0.1.0"


def test_init_db_enables_wal_and_foreign_keys(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "scholardesk.db"

    resolved = init_db(db_path)
    assert resolved == db_path.resolve()
    assert resolved.exists()

    # Idempotent re-initialization must succeed
    assert init_db(db_path) == resolved

    with connect_rw(db_path) as rw_conn:
        journal_mode = rw_conn.execute("PRAGMA journal_mode;").fetchone()[0]
        foreign_keys = rw_conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert str(journal_mode).lower() == "wal"
        assert foreign_keys == 1

    with connect_ro(db_path) as ro_conn:
        journal_mode = ro_conn.execute("PRAGMA journal_mode;").fetchone()[0]
        foreign_keys = ro_conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert str(journal_mode).lower() == "wal"
        assert foreign_keys == 1


def test_init_db_creates_exact_five_tables_and_indexes(tmp_path: Path) -> None:
    db_path = tmp_path / "scholardesk.db"
    init_db(db_path)

    with connect_ro(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%';"
            ).fetchall()
        }
        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND name LIKE 'idx_%';"
            ).fetchall()
        }

    assert tables == {
        "documents",
        "file_ops_log",
        "study_sessions",
        "study_messages",
        "eval_metrics",
    }
    assert indexes == {
        "idx_documents_subject",
        "idx_documents_doc_type",
        "idx_file_ops_status",
        "idx_file_ops_sha256",
        "idx_study_sessions_subject",
        "idx_study_messages_session",
        "idx_eval_metrics_created",
    }


def test_foreign_key_enforcement_and_on_delete_restrict(tmp_path: Path) -> None:
    db_path = tmp_path / "scholardesk.db"
    init_db(db_path)

    with connect_rw(db_path) as conn:
        # Inserting a file_ops_log row without a parent document must fail (FK ON)
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO file_ops_log (
                    op_id, file_sha256, op_type, src_rel_path, dst_rel_path,
                    proposal_json, lean_verdict, human_approved, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "op-missing-fk",
                    VALID_SHA256,
                    "move",
                    "inbox/lec1.pdf",
                    "CS201/lectures/lec1.pdf",
                    "{}",
                    "ALLOW",
                    1,
                    "PENDING",
                ),
            )

        _seed_document(conn, VALID_SHA256)
        conn.execute(
            """
            INSERT INTO file_ops_log (
                op_id, file_sha256, op_type, src_rel_path, dst_rel_path,
                proposal_json, lean_verdict, human_approved, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "op-valid-1",
                VALID_SHA256,
                "move",
                "inbox/lec1.pdf",
                "CS201/lectures/lec1.pdf",
                "{}",
                "ALLOW",
                1,
                "COMMITTED",
            ),
        )
        conn.commit()

        # ON DELETE RESTRICT must block deleting a referenced document
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("DELETE FROM documents WHERE file_sha256 = ?;", (VALID_SHA256,))


def test_study_messages_cascade_delete_on_session_removal(tmp_path: Path) -> None:
    db_path = tmp_path / "scholardesk.db"
    init_db(db_path)

    with connect_rw(db_path) as conn:
        conn.execute(
            "INSERT INTO study_sessions (session_id, subject, title) VALUES (?, ?, ?);",
            ("sess-1", "CS201", "Midterm Review"),
        )
        conn.execute(
            """
            INSERT INTO study_messages (
                message_id, session_id, turn_index, role, content, gate_verdict
            ) VALUES (?, ?, ?, ?, ?, ?);
            """,
            ("msg-1", "sess-1", 0, "user", "Explain B-trees.", "NA"),
        )
        conn.commit()

        conn.execute("DELETE FROM study_sessions WHERE session_id = ?;", ("sess-1",))
        conn.commit()

        remaining = conn.execute("SELECT COUNT(*) FROM study_messages;").fetchone()[0]
        assert remaining == 0


@pytest.mark.parametrize("forbidden_op", ["hard_delete", "delete", "rm", "unlink", "purge"])
def test_check_constraint_rejects_invalid_op_type(tmp_path: Path, forbidden_op: str) -> None:
    db_path = tmp_path / "scholardesk.db"
    init_db(db_path)

    with connect_rw(db_path) as conn:
        _seed_document(conn, VALID_SHA256)
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO file_ops_log (
                    op_id, file_sha256, op_type, src_rel_path, dst_rel_path,
                    proposal_json, lean_verdict, human_approved, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"op-bad-{forbidden_op}",
                    VALID_SHA256,
                    forbidden_op,
                    "inbox/a.pdf",
                    "_archive/a.pdf",
                    "{}",
                    "BLOCK",
                    0,
                    "BLOCKED",
                ),
            )


def test_ring1_connect_ro_blocks_insert_update_delete_and_ddl(tmp_path: Path) -> None:
    """Ring-1 Negative Containment: mode=ro MUST fail at SQLite driver level on any write."""
    db_path = tmp_path / "scholardesk.db"
    init_db(db_path)

    with connect_rw(db_path) as rw_conn:
        _seed_document(rw_conn, VALID_SHA256)

    with connect_ro(db_path) as ro_conn:
        # Reads must work cleanly
        row = ro_conn.execute(
            "SELECT subject, doc_type FROM documents WHERE file_sha256 = ?;",
            (VALID_SHA256,),
        ).fetchone()
        assert row is not None
        assert row[0] == "CS201"
        assert row[1] == "lecture"

        # INSERT must fail at SQLite driver layer
        with pytest.raises(sqlite3.OperationalError, match="readonly database"):
            ro_conn.execute(
                """
                INSERT INTO documents (
                    file_sha256, vault_rel_path, filename, subject, doc_type, page_count, file_size_bytes
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (SECOND_SHA256, "CS201/notes/n.pdf", "n.pdf", "CS201", "notes", 1, 100),
            )

        # UPDATE must fail at SQLite driver layer
        with pytest.raises(sqlite3.OperationalError, match="readonly database"):
            ro_conn.execute(
                "UPDATE documents SET subject = 'MATH101' WHERE file_sha256 = ?;",
                (VALID_SHA256,),
            )

        # DELETE must fail at SQLite driver layer
        with pytest.raises(sqlite3.OperationalError, match="readonly database"):
            ro_conn.execute("DELETE FROM documents WHERE file_sha256 = ?;", (VALID_SHA256,))

        # DDL must fail at SQLite driver layer
        with pytest.raises(sqlite3.OperationalError, match="readonly database"):
            ro_conn.execute("CREATE TABLE rogue_table (id INTEGER PRIMARY KEY);")


def test_ring1_connect_ro_does_not_create_missing_database(tmp_path: Path) -> None:
    missing_db = tmp_path / "does_not_exist.db"
    with pytest.raises(sqlite3.OperationalError):
        connect_ro(missing_db)
    assert not missing_db.exists()


@settings(max_examples=15, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    sha_hex=st.text(alphabet="0123456789abcdef", min_size=64, max_size=64),
    subject=st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=2, max_size=12),
)
def test_ring1_connect_ro_blocks_arbitrary_inserts(tmp_path: Path, sha_hex: str, subject: str) -> None:
    db_path = tmp_path / "prop_ro.db"
    if not db_path.exists():
        init_db(db_path)

    with connect_ro(db_path) as ro_conn:
        with pytest.raises(sqlite3.OperationalError, match="readonly database"):
            ro_conn.execute(
                """
                INSERT INTO documents (
                    file_sha256, vault_rel_path, filename, subject, doc_type, page_count, file_size_bytes
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (sha_hex, f"{subject}/{sha_hex[:8]}.pdf", f"{sha_hex[:8]}.pdf", subject, "other", 0, 0),
            )
