"""SQLite WAL schema initialization and least-privilege connection helpers.

Binding contracts:
- docs/SCHEMAS.md Section 1 (Least-Privilege Database Access Law)
- docs/SCHEMAS.md Section 2 (SQLite WAL DDL — 5 Core Tables)
- .agents/rules/python-core.md Section 3
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_DDL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

-- 1. Indexed academic documents inside the Vault
CREATE TABLE IF NOT EXISTS documents (
    file_sha256       TEXT PRIMARY KEY,
    vault_rel_path    TEXT NOT NULL UNIQUE,
    filename          TEXT NOT NULL,
    subject           TEXT NOT NULL,
    doc_type          TEXT NOT NULL CHECK (
        doc_type IN ('lecture', 'paper', 'textbook', 'assignment', 'notes', 'syllabus', 'other')
    ),
    page_count        INTEGER NOT NULL DEFAULT 0 CHECK (page_count >= 0),
    file_size_bytes   INTEGER NOT NULL CHECK (file_size_bytes >= 0),
    mtime_ns          INTEGER NOT NULL DEFAULT 0 CHECK (mtime_ns >= 0),
    is_archived       INTEGER NOT NULL DEFAULT 0 CHECK (is_archived IN (0, 1)),
    indexed_at        TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at        TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_documents_subject ON documents (subject);
CREATE INDEX IF NOT EXISTS idx_documents_doc_type ON documents (doc_type);

-- 2. Atomic audit & rollback log for every file operation (NO HardDelete)
CREATE TABLE IF NOT EXISTS file_ops_log (
    op_id             TEXT PRIMARY KEY,
    file_sha256       TEXT NOT NULL,
    op_type           TEXT NOT NULL CHECK (op_type IN ('move', 'rename', 'archive', 'rollback')),
    src_rel_path      TEXT NOT NULL,
    dst_rel_path      TEXT NOT NULL,
    proposal_json     TEXT NOT NULL,
    lean_verdict      TEXT NOT NULL CHECK (lean_verdict IN ('ALLOW', 'BLOCK')),
    human_approved    INTEGER NOT NULL DEFAULT 0 CHECK (human_approved IN (0, 1)),
    status            TEXT NOT NULL CHECK (status IN ('PENDING', 'COMMITTED', 'ROLLED_BACK', 'BLOCKED', 'FAILED')),
    error_detail      TEXT,
    created_at        TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    completed_at      TEXT,
    FOREIGN KEY (file_sha256) REFERENCES documents (file_sha256) ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_file_ops_status ON file_ops_log (status);
CREATE INDEX IF NOT EXISTS idx_file_ops_sha256 ON file_ops_log (file_sha256);

-- 3. Grounded study companion sessions (scoped to a single subject)
CREATE TABLE IF NOT EXISTS study_sessions (
    session_id        TEXT PRIMARY KEY,
    subject           TEXT NOT NULL,
    title             TEXT NOT NULL,
    created_at        TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at        TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_study_sessions_subject ON study_sessions (subject);

-- 4. Append-only study conversation messages with citation pointers
CREATE TABLE IF NOT EXISTS study_messages (
    message_id        TEXT PRIMARY KEY,
    session_id        TEXT NOT NULL,
    turn_index        INTEGER NOT NULL CHECK (turn_index >= 0),
    role              TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool', 'compaction_summary')),
    content           TEXT NOT NULL,
    citations_json    TEXT NOT NULL DEFAULT '[]',
    chunk_ids_json    TEXT NOT NULL DEFAULT '[]',
    gate_verdict      TEXT CHECK (gate_verdict IN ('GROUNDED', 'REFUSED', 'NA')),
    created_at        TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    FOREIGN KEY (session_id) REFERENCES study_sessions (session_id) ON DELETE CASCADE,
    UNIQUE (session_id, turn_index)
);

CREATE INDEX IF NOT EXISTS idx_study_messages_session ON study_messages (session_id, turn_index);

-- 5. Behavioral trace evaluation runs (per-behavior breakdown, never aggregate-only)
CREATE TABLE IF NOT EXISTS eval_metrics (
    run_id                    TEXT PRIMARY KEY,
    git_commit                TEXT NOT NULL,
    model_id                  TEXT NOT NULL,
    prompt_hash               TEXT NOT NULL,
    dataset_version           TEXT NOT NULL,
    total_cases               INTEGER NOT NULL CHECK (total_cases > 0),
    citation_rate             REAL NOT NULL CHECK (citation_rate >= 0.0 AND citation_rate <= 1.0),
    search_before_answer_rate REAL NOT NULL CHECK (
        search_before_answer_rate >= 0.0 AND search_before_answer_rate <= 1.0
    ),
    refusal_accuracy          REAL NOT NULL CHECK (refusal_accuracy >= 0.0 AND refusal_accuracy <= 1.0),
    approval_before_move_rate REAL NOT NULL CHECK (
        approval_before_move_rate >= 0.0 AND approval_before_move_rate <= 1.0
    ),
    json_accuracy             REAL NOT NULL CHECK (json_accuracy >= 0.0 AND json_accuracy <= 1.0),
    avg_latency_ms            REAL NOT NULL CHECK (avg_latency_ms >= 0.0),
    tokens_per_sec            REAL NOT NULL CHECK (tokens_per_sec >= 0.0),
    peak_vram_mb              REAL NOT NULL CHECK (peak_vram_mb >= 0.0),
    false_pass_count          INTEGER NOT NULL DEFAULT 0 CHECK (false_pass_count >= 0),
    created_at                TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_eval_metrics_created ON eval_metrics (created_at DESC);
"""


def ensure_documents_stat_columns(conn: sqlite3.Connection) -> None:
    """Backward-compatible migration adding `mtime_ns` to pre-existing `documents` tables."""
    cols = {
        str(row[1]).lower()
        for row in conn.execute("PRAGMA table_info(documents);").fetchall()
    }
    if cols and "mtime_ns" not in cols:
        conn.execute("ALTER TABLE documents ADD COLUMN mtime_ns INTEGER NOT NULL DEFAULT 0;")


def connect_rw(db_path: Path | str, *, bulk: bool = False) -> sqlite3.Connection:
    """Open SQLite in isolated read-write-create mode (mode=rwc) with foreign keys enabled."""
    resolved = Path(db_path).resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(f"file:{resolved.as_posix()}?mode=rwc", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    if bulk:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        conn.execute("PRAGMA cache_size = -64000;")
    return conn


def connect_ro(db_path: Path | str) -> sqlite3.Connection:
    """Open SQLite in strict read-only URI mode (mode=ro) for RAG and read-only paths."""
    resolved = Path(db_path).resolve()
    conn = sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


def init_db(db_path: Path | str) -> Path:
    """Initialize the ScholarDesk SQLite database in WAL mode with all 5 core tables."""
    resolved = Path(db_path).resolve()
    conn = connect_rw(resolved)
    try:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(SCHEMA_DDL)
        ensure_documents_stat_columns(conn)
        conn.commit()
    finally:
        conn.close()
    return resolved
