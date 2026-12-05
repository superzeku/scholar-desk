# ScholarDesk Data & Interface Schemas

**Status:** BINDING CONTRACT

---

## 1. Least-Privilege Database Access Law

SQLite is the system of record for document metadata, rollback logs, study sessions, and evaluation metrics.

1. **Mandatory WAL & Foreign Keys:** Every connection MUST enable `PRAGMA foreign_keys = ON;`. The database MUST be initialized with `PRAGMA journal_mode = WAL;` and `PRAGMA synchronous = NORMAL;`.
2. **Strict Read-Only RAG Access (`mode=ro`):**
   - ALL RAG retrieval, citation lookup, and study companion read paths MUST open SQLite using a read-only URI:
     ```python
     sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
     ```
   - Attempting any `INSERT`, `UPDATE`, `DELETE`, or DDL on a RAG connection MUST fail at the SQLite driver/OS level (`sqlite3.OperationalError: attempt to write a readonly database`).
3. **Isolated Read-Write Transaction Layer:**
   - ONLY the verified `file_ops` transaction layer (and dedicated session/eval persistence writers) may open SQLite in read-write mode (`mode=rwc`).
   - Every filesystem move MUST write its `PENDING` rollback record to `file_ops_log` BEFORE touching the filesystem, and update to `COMMITTED` or `ROLLED_BACK` immediately after.

---

## 2. SQLite WAL DDL (5 Core Tables)

```sql
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- 1. Indexed academic documents inside the Vault
CREATE TABLE IF NOT EXISTS documents (
    file_sha256       TEXT PRIMARY KEY,
    vault_rel_path    TEXT NOT NULL UNIQUE,
    filename          TEXT NOT NULL,
    subject           TEXT NOT NULL,
    doc_type          TEXT NOT NULL CHECK (doc_type IN ('lecture', 'paper', 'textbook', 'assignment', 'notes', 'syllabus', 'other')),
    page_count        INTEGER NOT NULL DEFAULT 0 CHECK (page_count >= 0),
    file_size_bytes   INTEGER NOT NULL CHECK (file_size_bytes >= 0),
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
    search_before_answer_rate REAL NOT NULL CHECK (search_before_answer_rate >= 0.0 AND search_before_answer_rate <= 1.0),
    refusal_accuracy          REAL NOT NULL CHECK (refusal_accuracy >= 0.0 AND refusal_accuracy <= 1.0),
    approval_before_move_rate REAL NOT NULL CHECK (approval_before_move_rate >= 0.0 AND approval_before_move_rate <= 1.0),
    json_accuracy             REAL NOT NULL CHECK (json_accuracy >= 0.0 AND json_accuracy <= 1.0),
    avg_latency_ms            REAL NOT NULL CHECK (avg_latency_ms >= 0.0),
    tokens_per_sec            REAL NOT NULL CHECK (tokens_per_sec >= 0.0),
    peak_vram_mb              REAL NOT NULL CHECK (peak_vram_mb >= 0.0),
    false_pass_count          INTEGER NOT NULL DEFAULT 0 CHECK (false_pass_count >= 0),
    created_at                TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_eval_metrics_created ON eval_metrics (created_at DESC);
```

---

## 3. LanceDB Vector Store Schema (`document_chunks`)

Embedded LanceDB stores document chunk embeddings produced by `Qwen3-Embedding-0.6B` (1024-dimensional float32 vectors).

| Column | Arrow / LanceDB Type | Nullable | Description |
|---|---|---|---|
| `chunk_id` | `string` | No | Deterministic ID: `{file_sha256[:16]}_p{page_number}_c{chunk_idx}` |
| `file_sha256` | `string` | No | Foreign reference to `documents.file_sha256` |
| `filename` | `string` | No | Basename used for `[filename - Page X]` citations |
| `subject` | `string` | No | Mandatory partition/filter key (prevents cross-subject leakage) |
| `doc_type` | `string` | No | Document category (`lecture`, `paper`, `textbook`, `assignment`, `notes`, `syllabus`, `other`) |
| `page_number` | `int32` | No | 1-based page number (`>= 1`) |
| `text` | `string` | No | Normalized chunk text (BM25 + display excerpt) |
| `vector` | `fixed_size_list<float32>[1024]` | No | L2-normalized embedding from `Qwen3-Embedding-0.6B` (ONNX) |

**Mandatory Query Rule:** Every vector or hybrid search against `document_chunks` MUST include a non-empty `subject` pre-filter (`WHERE subject = '...'`). Unfiltered global scans are forbidden in study Q&A flows.

---

## 4. Constrained JSON Output Schemas (GBNF / Pydantic v2)

All LLM structured outputs MUST be decoded via GBNF grammar constraints and validated by strict Pydantic v2 models (`extra="forbid"`).

### 4.1 `TriageProposal`

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "TriageProposal",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "confidence",
    "doc_type",
    "file_sha256",
    "op_type",
    "rationale",
    "src_rel_path",
    "subject",
    "target_rel_path"
  ],
  "properties": {
    "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
    "doc_type": {
      "type": "string",
      "enum": ["lecture", "paper", "textbook", "assignment", "notes", "syllabus", "other"]
    },
    "file_sha256": { "type": "string", "pattern": "^[a-f0-9]{64}$" },
    "op_type": {
      "type": "string",
      "enum": ["move", "rename", "archive", "needs_manual_review"]
    },
    "rationale": { "type": "string", "minLength": 5, "maxLength": 500 },
    "src_rel_path": { "type": "string", "minLength": 1 },
    "subject": { "type": "string", "minLength": 1, "maxLength": 64 },
    "target_rel_path": { "type": "string", "minLength": 1 }
  }
}
```

### 4.2 `GroundedAnswer`

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "GroundedAnswer",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "answer_markdown",
    "citations",
    "confidence",
    "refusal_reason",
    "status",
    "subject"
  ],
  "properties": {
    "answer_markdown": { "type": "string" },
    "citations": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["chunk_id", "filename", "page_number", "quote_span"],
        "properties": {
          "chunk_id": { "type": "string", "minLength": 1 },
          "filename": { "type": "string", "minLength": 1 },
          "page_number": { "type": "integer", "minimum": 1 },
          "quote_span": { "type": "string", "minLength": 1, "maxLength": 300 }
        }
      }
    },
    "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
    "refusal_reason": { "type": ["string", "null"] },
    "status": { "type": "string", "enum": ["GROUNDED", "REFUSED"] },
    "subject": { "type": "string", "minLength": 1, "maxLength": 64 }
  }
}
```

**Citation Rendering Rule:** Every claim in `answer_markdown` MUST reference its supporting source inline using the exact format `[filename - Page X]` (e.g., `[CS229_Notes.pdf - Page 12]`). When `status == "REFUSED"`, `answer_markdown` MUST state the refusal clearly and `refusal_reason` MUST be non-null.
