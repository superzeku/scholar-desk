"""SQLite WAL schema initialization and least-privilege connection helpers.

Binding contracts:
- docs/SCHEMAS.md Section 1 (Least-Privilege Database Access Law)
- docs/SCHEMAS.md Section 2 (SQLite WAL DDL — 5 Core Tables)
- .agents/rules/python-core.md Section 3
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Sequence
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


LLM_TOPIC_CACHE_DDL = """
CREATE TABLE IF NOT EXISTS llm_topic_cache (
    rel_path         TEXT NOT NULL,
    mtime_ns         INTEGER NOT NULL CHECK (mtime_ns >= 0),
    file_size_bytes  INTEGER NOT NULL CHECK (file_size_bytes >= 0),
    topic_slug       TEXT NOT NULL,
    confidence       REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    reason           TEXT NOT NULL,
    suggested_title  TEXT NOT NULL DEFAULT '',
    updated_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (rel_path, mtime_ns, file_size_bytes)
);
"""


def ensure_llm_topic_cache_table(conn: sqlite3.Connection) -> None:
    """Lazily create/migrate the auxiliary `llm_topic_cache` table without altering `init_db` core DDL."""
    conn.execute(LLM_TOPIC_CACHE_DDL)
    cols = {
        str(row[1]).lower()
        for row in conn.execute("PRAGMA table_info(llm_topic_cache);").fetchall()
    }
    if cols and "suggested_title" not in cols:
        conn.execute("ALTER TABLE llm_topic_cache ADD COLUMN suggested_title TEXT NOT NULL DEFAULT '';")


DEFAULT_LLM_CACHE_TAXONOMY_VERSION = "v3-200-smart"


def _namespace_llm_cache_rel_path(rel_path: str, taxonomy_version: str) -> str:
    """Prefix cache key with taxonomy version so old taxonomy entries never shadow newer versions."""
    cleaned_ver = taxonomy_version.strip()
    if not cleaned_ver:
        return rel_path
    return f"tax:{cleaned_ver}::{rel_path}"


def get_llm_topic_cache_smart_entries(
    db_path: Path | str,
    keys: list[tuple[str, int, int]],
    *,
    taxonomy_version: str = DEFAULT_LLM_CACHE_TAXONOMY_VERSION,
) -> dict[tuple[str, int, int], tuple[str, float, str, str]]:
    """Read cached LLM topic + suggested_title entries via `connect_ro` (namespaced by taxonomy version)."""
    resolved = Path(db_path).resolve()
    if not keys or not resolved.is_file():
        return {}
    results: dict[tuple[str, int, int], tuple[str, float, str, str]] = {}
    conn = connect_ro(resolved)
    try:
        table_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'llm_topic_cache';"
        ).fetchone()
        if table_exists is None:
            return {}
        cols = {
            str(row[1]).lower()
            for row in conn.execute("PRAGMA table_info(llm_topic_cache);").fetchall()
        }
        has_title = "suggested_title" in cols
        query = (
            """
            SELECT topic_slug, confidence, reason, suggested_title
            FROM llm_topic_cache
            WHERE rel_path = ? AND mtime_ns = ? AND file_size_bytes = ?
            """
            if has_title
            else """
            SELECT topic_slug, confidence, reason, '' AS suggested_title
            FROM llm_topic_cache
            WHERE rel_path = ? AND mtime_ns = ? AND file_size_bytes = ?
            """
        )
        for rel_path, mtime_ns, file_size_bytes in keys:
            namespaced_rel = _namespace_llm_cache_rel_path(rel_path, taxonomy_version)
            row = conn.execute(
                query,
                (namespaced_rel, int(mtime_ns), int(file_size_bytes)),
            ).fetchone()
            if row is not None:
                results[(rel_path, int(mtime_ns), int(file_size_bytes))] = (
                    str(row["topic_slug"]),
                    float(row["confidence"]),
                    str(row["reason"]),
                    str(row["suggested_title"] or ""),
                )
    except sqlite3.Error:
        return {}
    finally:
        conn.close()
    return results


def get_llm_topic_cache_entries(
    db_path: Path | str,
    keys: list[tuple[str, int, int]],
    *,
    taxonomy_version: str = DEFAULT_LLM_CACHE_TAXONOMY_VERSION,
) -> dict[tuple[str, int, int], tuple[str, float, str]]:
    """Read cached LLM topic classifications via `connect_ro` (namespaced by taxonomy version)."""
    smart = get_llm_topic_cache_smart_entries(db_path, keys, taxonomy_version=taxonomy_version)
    return {key: (slug, conf, reason) for key, (slug, conf, reason, _title) in smart.items()}


def put_llm_topic_cache_entries(
    db_path: Path | str,
    entries: list[tuple[str, int, int, str, float, str] | tuple[str, int, int, str, float, str, str]],
    *,
    taxonomy_version: str = DEFAULT_LLM_CACHE_TAXONOMY_VERSION,
) -> int:
    """Persist LLM topic + optional suggested_title entries keyed by `(taxonomy_version, rel_path, mtime_ns, size)`."""
    if not entries:
        return 0
    resolved = Path(db_path).resolve()
    conn = connect_rw(resolved)
    try:
        ensure_llm_topic_cache_table(conn)
        params: list[tuple[str, int, int, str, float, str, str]] = []
        for entry in entries:
            if len(entry) == 7:
                rel_path, mtime_ns, file_size_bytes, topic_slug, confidence, reason, suggested_title = entry
            else:
                rel_path, mtime_ns, file_size_bytes, topic_slug, confidence, reason = entry
                suggested_title = ""
            params.append(
                (
                    _namespace_llm_cache_rel_path(str(rel_path), taxonomy_version),
                    max(0, int(mtime_ns)),
                    max(0, int(file_size_bytes)),
                    str(topic_slug),
                    float(confidence),
                    str(reason)[:500],
                    str(suggested_title)[:128],
                )
            )
        conn.executemany(
            """
            INSERT OR REPLACE INTO llm_topic_cache (
                rel_path,
                mtime_ns,
                file_size_bytes,
                topic_slug,
                confidence,
                reason,
                suggested_title,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            """,
            params,
        )
        conn.commit()
        return len(entries)
    except sqlite3.Error:
        return 0
    finally:
        conn.close()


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


QA_RESPONSE_CACHE_DDL = """
CREATE TABLE IF NOT EXISTS qa_response_cache (
    cache_key     TEXT PRIMARY KEY,
    vault_epoch   TEXT NOT NULL,
    response_json TEXT NOT NULL,
    updated_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_qa_response_cache_epoch ON qa_response_cache (vault_epoch);
"""

MAX_QA_CACHE_ROWS = 512


def ensure_qa_response_cache_table(conn: sqlite3.Connection) -> None:
    """Lazily create the auxiliary `qa_response_cache` table without altering `init_db` core DDL."""
    conn.executescript(QA_RESPONSE_CACHE_DDL)


def get_vault_documents_fingerprint(db_path: Path | str) -> str:
    """Return a fast read-only fingerprint of indexed Vault documents (`count:max_updated_at`)."""
    resolved = Path(db_path).resolve()
    if not resolved.is_file():
        return "0:"
    try:
        conn = connect_ro(resolved)
        try:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(MAX(updated_at), '') AS max_ts FROM documents"
            ).fetchone()
            if row is None:
                return "0:"
            return f"{int(row['cnt'])}:{str(row['max_ts'])}"
        finally:
            conn.close()
    except sqlite3.Error:
        return "0:"


def get_qa_response_cache_entry(
    db_path: Path | str,
    cache_key: str,
    *,
    vault_epoch: str,
) -> str | None:
    """Read a Vault-versioned cached Q&A JSON payload strictly via `connect_ro`."""
    resolved = Path(db_path).resolve()
    if not cache_key or not resolved.is_file():
        return None
    try:
        conn = connect_ro(resolved)
        try:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'qa_response_cache';"
            ).fetchone()
            if exists is None:
                return None
            row = conn.execute(
                """
                SELECT response_json
                FROM qa_response_cache
                WHERE cache_key = ? AND vault_epoch = ?
                """,
                (cache_key, vault_epoch),
            ).fetchone()
            return str(row["response_json"]) if row is not None else None
        finally:
            conn.close()
    except sqlite3.Error:
        return None


def put_qa_response_cache_entry(
    db_path: Path | str,
    cache_key: str,
    *,
    vault_epoch: str,
    response_json: str,
) -> bool:
    """Persist a Vault-versioned Q&A JSON payload into SQLite and prune oldest entries beyond cap."""
    resolved = Path(db_path).resolve()
    if not cache_key or not response_json or not resolved.is_file():
        return False
    conn = connect_rw(resolved)
    try:
        ensure_qa_response_cache_table(conn)
        conn.execute(
            """
            INSERT OR REPLACE INTO qa_response_cache (
                cache_key,
                vault_epoch,
                response_json,
                updated_at
            ) VALUES (?, ?, ?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            """,
            (cache_key, vault_epoch, response_json),
        )
        conn.execute(
            """
            DELETE FROM qa_response_cache
            WHERE cache_key NOT IN (
                SELECT cache_key FROM qa_response_cache
                ORDER BY updated_at DESC
                LIMIT ?
            )
            """,
            (MAX_QA_CACHE_ROWS,),
        )
        conn.commit()
        return True
    except sqlite3.Error:
        return False
    finally:
        conn.close()


SEMANTIC_CACHE_SIMILARITY_THRESHOLD = 0.94
MAX_SEMANTIC_CACHE_ROWS = 512

SEMANTIC_CACHE_DDL = """
CREATE TABLE IF NOT EXISTS semantic_cache (
    query_hash          TEXT PRIMARY KEY,
    normalized_query    TEXT NOT NULL,
    query_embedding     TEXT NOT NULL,
    vault_index_version TEXT NOT NULL,
    zone                TEXT NOT NULL,
    response_payload    TEXT NOT NULL,
    sources_json        TEXT NOT NULL DEFAULT '[]',
    created_at          TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_semantic_cache_version
    ON semantic_cache (vault_index_version, zone);
"""


def ensure_semantic_cache_table(conn: sqlite3.Connection) -> None:
    """Lazily create `semantic_cache` without altering `init_db` core 5 tables."""
    conn.executescript(SEMANTIC_CACHE_DDL)


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute bounded cosine similarity in [-1.0, 1.0] between two float vectors."""
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b, strict=True):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        norm_a += fa * fa
        norm_b += fb * fb
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    sim = dot / math.sqrt(norm_a * norm_b)
    if not math.isfinite(sim):
        return 0.0
    return max(-1.0, min(1.0, sim))


def lookup_semantic_cache_entry(
    db_path: Path | str,
    *,
    query_hash: str,
    query_embedding: Sequence[float],
    vault_index_version: str,
    zone: str,
    threshold: float = SEMANTIC_CACHE_SIMILARITY_THRESHOLD,
) -> tuple[str, str, float] | None:
    """Look up a version-matched Semantic Cache hit strictly via `connect_ro`.

    Returns `(response_payload, sources_json, similarity)` on hit (`>= threshold`), else `None`.
    """
    resolved = Path(db_path).resolve()
    if not resolved.is_file():
        return None
    try:
        conn = connect_ro(resolved)
        try:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'semantic_cache';"
            ).fetchone()
            if exists is None:
                return None

            # 1. Exact hash fast-path (O(1) PK lookup)
            if query_hash:
                exact = conn.execute(
                    """
                    SELECT response_payload, sources_json
                    FROM semantic_cache
                    WHERE query_hash = ? AND vault_index_version = ? AND zone = ?
                    """,
                    (query_hash, vault_index_version, zone),
                ).fetchone()
                if exact is not None:
                    return str(exact["response_payload"]), str(exact["sources_json"] or "[]"), 1.0

            # 2. Vector cosine similarity lookup across entries matching (vault_index_version, zone)
            if not query_embedding:
                return None
            rows = conn.execute(
                """
                SELECT query_embedding, response_payload, sources_json
                FROM semantic_cache
                WHERE vault_index_version = ? AND zone = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (vault_index_version, zone, MAX_SEMANTIC_CACHE_ROWS),
            ).fetchall()
            best_sim = -1.0
            best_row: sqlite3.Row | None = None
            for row in rows:
                try:
                    cached_vec = json.loads(str(row["query_embedding"]))
                except json.JSONDecodeError:
                    continue
                if not isinstance(cached_vec, list):
                    continue
                sim = cosine_similarity(query_embedding, cached_vec)
                if sim >= threshold and sim > best_sim:
                    best_sim = sim
                    best_row = row
            if best_row is not None:
                return (
                    str(best_row["response_payload"]),
                    str(best_row["sources_json"] or "[]"),
                    best_sim,
                )
            return None
        finally:
            conn.close()
    except sqlite3.Error:
        return None


def put_semantic_cache_entry(
    db_path: Path | str,
    *,
    query_hash: str,
    normalized_query: str,
    query_embedding: Sequence[float],
    vault_index_version: str,
    zone: str,
    response_payload: str,
    sources_json: str = "[]",
) -> bool:
    """Persist a Semantic Cache entry into SQLite WAL and prune oldest entries beyond cap."""
    resolved = Path(db_path).resolve()
    if not query_hash or not response_payload or not resolved.is_file():
        return False
    conn = connect_rw(resolved)
    try:
        ensure_semantic_cache_table(conn)
        emb_json = json.dumps([round(float(v), 6) for v in query_embedding], separators=(",", ":"))
        conn.execute(
            """
            INSERT OR REPLACE INTO semantic_cache (
                query_hash,
                normalized_query,
                query_embedding,
                vault_index_version,
                zone,
                response_payload,
                sources_json,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            """,
            (
                query_hash,
                normalized_query,
                emb_json,
                vault_index_version,
                zone,
                response_payload,
                sources_json,
            ),
        )
        conn.execute(
            """
            DELETE FROM semantic_cache
            WHERE query_hash NOT IN (
                SELECT query_hash FROM semantic_cache
                ORDER BY created_at DESC
                LIMIT ?
            )
            """,
            (MAX_SEMANTIC_CACHE_ROWS,),
        )
        conn.commit()
        return True
    except sqlite3.Error:
        return False
    finally:
        conn.close()
