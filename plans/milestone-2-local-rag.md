# Milestone 2 Implementation Blueprint: Local RAG & Grounded Study Assistant

**Status:** DRAFT — AWAITING USER APPROVAL (Planning Only; Zero Code Modified)  
**Target Milestone:** M2 — Offline Grounded Study Engine (`docs/ARCHITECTURE.md` §7)  
**Slices:** Slice 10 through Slice 14 (5 atomic vertical slices, ≤ 3 files per slice)  
**Binding Contracts Verified:** `GEMINI.md`, `docs/ARCHITECTURE.md`, `docs/SCHEMAS.md`, `docs/TOOLS_SPEC.md`, `docs/HARNESS_AND_EVALS.md`, `.agents/rules/00-hard-laws.md`, `.agents/rules/python-core.md`, `.agents/rules/security-and-eval.md`

---

## 1. Applicable Constraints & Hardware/Security Invariants

| Constraint | Binding Requirement for Milestone 2 |
|---|---|
| **100% Offline & Loopback-Only** | Zero cloud LLM SDK imports (`openai`, `anthropic`, `google.genai`, `litellm`), zero outbound network sockets, zero telemetry. Local `llama-server` calls MUST pass `validate_loopback_url()` (`127.0.0.1` / `localhost` / `::1`, no credentials, proxy-bypassed `urllib.request.ProxyHandler({})`). |
| **Hardware Budgets** | **GPU < 4.0 GB VRAM:** `llama-server` (`Qwen3-4B` `Q6_K`, `-fa`, `-ctk q8_0 -ctv q8_0`, 5-min Idle Unload via `LlamaServerManager`). **CPU < 2.0 GB RAM:** Embedded LanceDB + pure-Python Okapi BM25 + CPU embedder (`DeterministicHashEmbedder` for zero-download offline `pytest`; optional ONNX `Qwen3-Embedding-0.6B` runtime adapter) + SQLite WAL. |
| **Vault-Jail Read-Only** | Ingestion reads PDFs/Markdown/text strictly through `VaultJail.resolve_path()`. Vault files are NEVER modified or deleted during indexing, search, or Q&A. |
| **Storage Placement (Outside Vault)** | LanceDB directory lives **outside the Vault** alongside the SQLite WAL file (default: `<db_path.parent>/lancedb/`, e.g., `.scholardesk/lancedb/`), preventing index artifacts from polluting the academic Vault. |
| **Least-Privilege SQLite (`mode=ro` vs `mode=rwc`)** | All RAG retrieval, citation lookup, and session-read flows MUST use `connect_ro(db_path)` (`file:<posix>?mode=ro`, `uri=True`). Only dedicated ingestion metadata upserts (`documents`) and session persistence writers (`study_sessions`, `study_messages`) use `connect_rw(db_path)` (`mode=rwc`). |
| **Mandatory Subject Isolation** | Every LanceDB / BM25 hybrid query MUST require a non-empty `subject` (exposed in CLI as `--course`) pre-filter (`WHERE subject = '...'`). Empty or missing `subject` fails immediately with `SUBJECT_FILTER_REQUIRED`. |
| **KV-Cache Static Prefix Law** | `qa_system_prompt.py` MUST contain ZERO dynamic timestamps (`datetime.now`, `time.time`, `date.today`) or random UUIDs. Prompt order: `[1. Static System Prompt] -> [2. Fixed Sorted Schema] -> [3. Append-only History] -> [4. Retrieved Chunks / Retry Diagnostics] -> [5. Tail: Current Question]`. |
| **No `HardDelete`** | Zero `os.remove`, `os.unlink`, `shutil.rmtree`, or `.unlink(` in `core/src/` or `mcp-servers/`. Re-indexing changed documents in LanceDB uses LanceDB table row deletion (`table.delete(...)`), never filesystem deletion. |
| **Fail-Closed Grounding Gate** | Any retrieval score below threshold, empty result set, offline/timed-out `llama-server`, schema violation, hallucinated `chunk_id`, or out-of-range page citation MUST emit `GroundedAnswer(status="REFUSED", refusal_reason="insufficient_evidence" | ...)` — never an ungrounded answer. |
| **Windows 11 PowerShell Only** | Native PowerShell commands only; `.\scripts\verify.ps1` must exit `0` after every slice. |

---

## 2. Classification Across the 5-Layer Agent Stack

1. **Layer 1 — Context & KV-Cache (`qa_system_prompt.py`, `sessions.py`):**
   - Static `QA_SYSTEM_PROMPT` (automatically audited by `arch_guard.py` `*system_prompt*` rule) + fixed `sort_keys=True` JSON schema block in Segment 2 + append-only `study_messages` history in Segment 3 + retrieved chunks with explicit `(chunk_id, rel_path, page_start..page_end)` pointers in Segment 4 + tail question in Segment 5.
2. **Layer 2 — Hybrid Loop (`ingestion.py`, `retrieval.py`, `qa_engine.py`):**
   - **Deterministic Filter First (0 LLM Calls):** Incremental SHA-256 skip in `ingestion.py`; mandatory `subject` filter + hybrid LanceDB dense + BM25 + RRF retrieval in `retrieval.py`; immediate fail-closed `insufficient_evidence` short-circuit (0 LLM calls) if retrieved chunks are empty or top fused/relevance score is below threshold.
   - **Bounded Agent Loop (Max 3 Cycles):** `GroundedQAEngine` calls loopback `LlamaServerClient.complete_json()` with `GROUNDED_ANSWER_GBNF`, validates with Pydantic v2 + deterministic citation verifier, feeds validation diagnostics back into Segment 4 for at most 3 cycles, then falls back deterministically to `status="REFUSED"`.
3. **Layer 3 — Fail-Closed Gate (`qa_engine.py`):**
   - Deterministic `GroundingGate` enforces: (a) `hybrid_search` executed in current turn with non-empty `subject`, (b) top retrieval score ≥ threshold, (c) every claim has an inline citation, (d) every cited `chunk_id` is a strict subset of current-turn retrieved chunks, and (e) `(rel_path, page_start, page_end)` matches the retrieved chunk metadata. Designed with a pluggable verdict hook so Pure Lean 4 `GroundingKernel` (`docs/TOOLS_SPEC.md` §4.2) can drop in without altering Slice 12 interfaces.
4. **Layer 4 — 4-Ring Harness:**
   - **Ring 1 (Containment):** `VaultJail` read-only ingestion, `connect_ro` (`mode=ro`) for RAG/session reads, mandatory `subject` pre-filter (`SUBJECT_FILTER_REQUIRED`), `validate_loopback_url` (`LoopbackOnlyError`), LanceDB outside Vault, zero OS delete calls.
   - **Ring 2 (Guides):** Schema alignment with `docs/SCHEMAS.md` §2–4.2 and `docs/TOOLS_SPEC.md` §3.
   - **Ring 3 (Sensors):** `.\scripts\verify.ps1` (`arch_guard.py`, `ruff check .`, `pytest -q`, `lake build`).
   - **Ring 4 (Permissions):** All Milestone 2 commands (`index`, `search`, `ask`, `sessions`) are non-destructive to Vault files and never trigger HITL file-move approval fatigue.
5. **Layer 5 — Behavioral Trace Evals (`test_qa_engine.py`, `test_cli_rag.py`):**
   - Execution trace assertions verifying `search_before_answer_rate == 1.0`, `citation_rate == 1.0` on grounded answers, `refusal_accuracy == 1.0` on out-of-scope/offline/low-score queries, and zero hallucinated `chunk_id`s.

---

## 3. Atomic Vertical Slices (Slice 10 – Slice 14, ≤ 3 Files per Slice)

### Slice 10 — Page-Aware Document Ingestion & Chunking (3 files)

#### Exact Files
1. `core/src/scholardesk/rag_schemas.py` *(create)* — Strict Pydantic v2 (`StrictSchema`, `extra="forbid"`) schemas for Milestone 2: `DocumentChunk`, `IngestionFileStatus`, `IngestionSummary`, `RetrievalHit`, `Citation`, `GroundedAnswer`, `StudySessionRecord`, `StudyMessageRecord`.
2. `core/src/scholardesk/ingestion.py` *(create)* — Vault-jailed page-aware extractor (`pymupdf` for `.pdf`, UTF-8 single-page extraction for `.md`/`.txt`), deterministic sliding-window chunker tracking `(page_start, page_end, chunk_index, char_offset)`, course/subject inference (from explicit `--course`, parent Vault directory, or filename fallback), and incremental indexing against SQLite `documents` (skips unchanged `file_sha256`).
3. `core/tests/test_ingestion.py` *(create)* — Unit, Hypothesis property, and Ring-1 containment tests.

#### Pydantic v2 Schemas & Storage Layout
- **`DocumentChunk(StrictSchema)`** (bridges `docs/SCHEMAS.md` §3 canonical columns + page-span metadata):
  - `chunk_id: str` — Deterministic `{file_sha256[:16]}_p{page_start}_c{chunk_index}`
  - `file_sha256: str` — 64-char lowercase hex (`SHA256_PATTERN`, canonical alias `doc_sha256` property)
  - `rel_path: str` — POSIX Vault-relative path (`min_length=1`)
  - `filename: str` — Basename (`Path(rel_path).name`) for `[filename - Page X]` citations
  - `subject: str` — Non-empty course/subject code (`min_length=1, max_length=64`; maps to `course_code`)
  - `doc_type: DocType` — From `schemas.py` (`lecture | paper | textbook | assignment | notes | syllabus | other`)
  - `page_number: int` — 1-based (`ge=1`, equals `page_start` for `docs/SCHEMAS.md` §3 compatibility)
  - `page_start: int` — 1-based start page (`ge=1`)
  - `page_end: int` — 1-based end page (`ge=1`, model validator enforces `page_end >= page_start`)
  - `chunk_index: int` — 0-based sequential chunk index within document (`ge=0`)
  - `char_offset: int` — 0-based character offset from start of extracted document text (`ge=0`)
  - `text: str` — Normalized non-empty chunk text (`min_length=1`)
- **SQLite `documents` table** (`docs/SCHEMAS.md` §2 — no DDL changes needed):
  - Incremental check queries `SELECT file_sha256, vault_rel_path, subject, page_count FROM documents WHERE file_sha256 = ?` via `connect_ro()` (or single-tx `connect_rw()` during upsert).
  - Unchanged `file_sha256` at same `vault_rel_path` is skipped (`status="skipped_unchanged"`). New or modified files upsert `documents` via `connect_rw()`.

#### Security Invariants
- Every path passes `VaultJail.resolve_path()`; traversal (`../`), UNC, absolute paths, and symlink escapes raise `VaultJailViolation`.
- Vault files are opened strictly read-only (`"rb"` / `pymupdf.open(str(path))`); zero Vault mutations.
- Excludes hidden dotfiles (`.git`, `.scholardesk`) and `_archive/` by default during Vault scans.
- Purely local CPU extraction; zero network calls.

#### Concrete TDD Test Matrix (`core/tests/test_ingestion.py`)
- **Unit:** Multi-page PDF created in-memory via `pymupdf` extracts exact per-page text with accurate `page_start`, `page_end`, `chunk_index`, and `char_offset`.
- **Unit:** `.md` and `.txt` files extract as `page_start=1, page_end=1` with deterministic chunk boundaries and overlap.
- **Unit:** Incremental indexing skips files whose `file_sha256` is already recorded in SQLite `documents`; modifying file content changes `file_sha256` and triggers re-chunking.
- **Unit:** Empty/whitespace-only PDF pages or empty `.txt` files produce zero chunks without crashing.
- **Hypothesis Property Tests:** For arbitrary UTF-8 strings (`st.text(...)`), `chunk_size` (`50..500`), and `overlap` (`0..chunk_size-1`):
  - `chunk_index` is strictly contiguous `0, 1, ..., N-1`;
  - `char_offset` is strictly non-decreasing;
  - `page_start >= 1` and `page_end >= page_start`;
  - `chunk_id` is deterministic and unique across all chunks of a document.
- **Ring-1 Negative Containment:** Passing `../../Windows/System32/cmd.exe` or a symlink escaping Vault raises `VaultJailViolation`; Vault file mtime/SHA-256 is byte-identical before and after ingestion.

#### New Dependencies & `arch_guard.py` Impact
- **None** (`pymupdf>=1.24.0` and `pydantic>=2.0.0,<3.0.0` are already in `pyproject.toml`).
- `arch_guard.py`: Zero cloud imports, zero destructive calls.

---

### Slice 11 — Local Hybrid Retrieval (LanceDB + BM25 + RRF) (3 files)

#### Exact Files
1. `pyproject.toml` *(modify)* — Add `lancedb>=0.15.0` to `[project.dependencies]` (and optional `[project.optional-dependencies] onnx-rag = ["onnxruntime>=1.19.0", "flashrank>=0.2.9"]` so default offline `pytest` never downloads model weights).
2. `core/src/scholardesk/retrieval.py` *(create)* — Pluggable `Embedder` protocol, `DeterministicHashEmbedder` (1024-dim L2-normalized `float32`, pure stdlib/hashlib, 0 downloads), pure-Python `OkapiBM25Index`, Reciprocal Rank Fusion (`rrf_fuse`, `k=60`), and `HybridRetriever` backed by embedded LanceDB stored outside the Vault.
3. `core/tests/test_retrieval.py` *(create)* — Unit, Hypothesis property, and Ring-1 containment tests.

#### Pydantic v2 Schemas & LanceDB Storage Layout
- **LanceDB Table: `document_chunks`** (stored at `<db_path.parent>/lancedb/` — strictly outside Vault):
  - **Binding columns (`docs/SCHEMAS.md` §3):** `chunk_id` (`string`), `file_sha256` (`string`), `filename` (`string`), `subject` (`string`), `doc_type` (`string`), `page_number` (`int32`), `text` (`string`), `vector` (`fixed_size_list<float32>[1024]`).
  - **Extended page-span columns (Slice 10):** `rel_path` (`string`), `page_start` (`int32`), `page_end` (`int32`), `chunk_index` (`int32`), `char_offset` (`int32`).
- **`RetrievalHit(StrictSchema)`** (defined in `rag_schemas.py`):
  - `chunk_id: str`, `file_sha256: str`, `rel_path: str`, `filename: str`, `subject: str`, `doc_type: DocType`, `page_start: int`, `page_end: int`, `text: str`, `vector_score: float`, `bm25_score: float`, `rrf_score: float`.
- **Pluggable `Embedder` Protocol:**
  - `dim: int` (default `1024` matching `Qwen3-Embedding-0.6B`), `embed_documents(texts: Sequence[str]) -> list[list[float]]`, `embed_query(text: str) -> list[float]`.
  - `DeterministicHashEmbedder(dim=1024)`: Token-n-gram signed feature hashing via `hashlib.blake2b` + L2 normalization -> deterministic, zero external weights, preserves lexical cosine similarity for offline unit/integration tests.
- **Hybrid Fusion (Dense + BM25 + RRF):**
  1. Validate non-empty `subject` (reject empty/whitespace with `SubjectFilterRequiredError`, code `SUBJECT_FILTER_REQUIRED`).
  2. Query LanceDB `document_chunks` with strict SQL pre-filter `subject = '<escaped_subject>'` (and optional `doc_type = '...'`), retrieving top-`candidate_k` dense hits.
  3. Score subject-filtered chunks with pure-Python Okapi BM25 (`k1=1.5, b=0.75`) over normalized Unicode tokens (handles Vietnamese diacritics & LaTeX identifiers cleanly).
  4. Fuse dense rank list and BM25 rank list via Reciprocal Rank Fusion: $\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{bm25}\}} \frac{1}{k + \text{rank}_r(d)}$ ($k = 60$), breaking ties deterministically by `chunk_id`.

#### Security Invariants
- **Mandatory Subject Isolation (`security-and-eval.md` §1):** Empty or missing `subject` raises `SubjectFilterRequiredError` (`SUBJECT_FILTER_REQUIRED`). SQL predicate uses strict identifier/string escaping to prevent filter injection.
- **Storage Outside Vault:** `HybridRetriever.__init__` rejects any `lancedb_dir` that resolves inside `vault_root` (prevents Vault pollution).
- **SQLite Read-Only:** Any document metadata enrichment reads SQLite via `connect_ro(db_path)` only.
- **No `HardDelete`:** Re-indexing an updated `file_sha256` removes stale rows via LanceDB `table.delete(...)` — zero `os.remove` / `shutil.rmtree` / `.unlink(` calls.

#### Concrete TDD Test Matrix (`core/tests/test_retrieval.py`)
- **Unit:** `DeterministicHashEmbedder` produces exact 1024-dim unit-norm vectors (`abs(norm - 1.0) < 1e-5`) and is 100% deterministic across calls.
- **Unit:** Indexing chunks from `CS201` and `PHYS101` and querying `subject="CS201"` returns ONLY `CS201` chunks (zero cross-subject leakage).
- **Unit:** Hybrid RRF promotes chunks matching both exact rare keyword (BM25) and semantic overlap (dense) above single-signal matches.
- **Unit:** Incremental re-index of a modified `rel_path` replaces old `file_sha256` chunks without duplicate `chunk_id`s.
- **Hypothesis Property Tests:** For arbitrary disjoint ranked lists of `chunk_id`s, `rrf_fuse` is deterministic, strictly positive, monotonically decreases with worse rank, and never invents unknown `chunk_id`s.
- **Ring-1 Negative Containment:**
  - `search(query="Bellman-Ford", subject="")` and `subject="   "` raise `SubjectFilterRequiredError`.
  - Attempting to place `lancedb_dir` inside `vault_root` raises `ValueError`.
  - SQLite metadata lookup uses `connect_ro` (read-only).

#### New Dependencies & `arch_guard.py` Impact
- **Added to `pyproject.toml`:** `lancedb>=0.15.0` (pulls `pyarrow` transitively; pure embedded Rust/Arrow local store, zero network calls at runtime).
- **Pure-Python BM25:** Zero extra dependency needed.
- **`arch_guard.py`:** Audits only `core/src/` and `mcp-servers/` AST/text. `lancedb` is not in `FORBIDDEN_CLOUD_ROOTS`; using `table.delete(...)` avoids `NO_HARD_DELETE` triggers.

---

### Slice 12 — Grounded QA Engine (Loopback LLM + Citation Enforcement) (3 files)

#### Exact Files
1. `core/src/scholardesk/qa_system_prompt.py` *(create)* — Layer-1 static `QA_SYSTEM_PROMPT` (filename matches `*system_prompt*` so `arch_guard.py` enforces zero dynamic timestamps), fixed `sort_keys=True` schema segment, and `GROUNDED_ANSWER_GBNF` llama.cpp grammar matching `GroundedAnswer`.
2. `core/src/scholardesk/qa_engine.py` *(create)* — Layer-2/3 `GroundedQAEngine` and `GroundingGate`: enforces mandatory `hybrid_search` before LLM call, loopback-only `LlamaServerClient` (`validate_loopback_url`), bounded 3-cycle GBNF + Pydantic v2 loop, strict citation subset & page-range verification, and fail-closed `REFUSED` (`insufficient_evidence`, `llm_offline`, `citation_verification_failed`).
3. `core/tests/test_qa_engine.py` *(create)* — Unit, Ring-1 containment, and Layer-5 behavioral trace tests.

#### Pydantic v2 Schemas & Grounding Contract
- **`Citation(StrictSchema)`** (in `rag_schemas.py`, honoring `docs/SCHEMAS.md` §4.2 + `(rel_path, page_start..page_end)`):
  - `chunk_id: str` (`min_length=1`)
  - `filename: str` (`min_length=1`)
  - `rel_path: str` (`min_length=1`)
  - `page_number: int` (`ge=1`, equals `page_start`)
  - `page_start: int` (`ge=1`)
  - `page_end: int` (`ge=1`, validator: `page_end >= page_start`)
  - `quote_span: str` (`min_length=1, max_length=300`)
- **`GroundedAnswer(StrictSchema)`** (exact fields of `docs/SCHEMAS.md` §4.2):
  - `answer_markdown: str`
  - `citations: list[Citation]`
  - `confidence: float` (`ge=0.0, le=1.0, allow_inf_nan=False`)
  - `refusal_reason: str | None`
  - `status: Literal["GROUNDED", "REFUSED"]`
  - `subject: str` (`min_length=1, max_length=64`)
  - Model validator: when `status == "REFUSED"`, `refusal_reason` MUST be non-empty; when `status == "GROUNDED"`, `citations` MUST be non-empty and `refusal_reason` MUST be `None`.
- **`QATrace(StrictSchema)`** (for Layer-5 behavioral trace assertions):
  - `events: list[str]` (e.g., `["hybrid_search", "llm_complete", "grounding_gate"]`)
  - `subject: str`, `retrieved_chunk_ids: list[str]`, `top_rrf_score: float`, `cycles_used: int`, `gate_verdict: Literal["GROUNDED", "REFUSED"]`.

#### Fail-Closed Gate Rules (`GroundingGate`)
1. **Pre-LLM Short-Circuit (0 LLM Calls):** If `hybrid_search` returns `0` chunks OR `max(hit.rrf_score) < min_rrf_score` (default calibrated threshold, configurable for testing), skip `llama-server` and immediately emit `GroundedAnswer(status="REFUSED", refusal_reason="insufficient_evidence", citations=[], confidence=0.0, ...)`.
2. **Offline / Unreachable `llama-server`:** Catch `LlamaRuntimeError` -> fail closed with `status="REFUSED"`, `refusal_reason="insufficient_evidence: local llama-server offline or unreachable"`.
3. **Post-LLM Deterministic Verification (up to 3 cycles):**
   - Valid JSON + `GroundedAnswer.model_validate()`.
   - `answer.subject == requested_subject`.
   - Every `citation.chunk_id` is in `retrieved_by_id` (current turn only — zero fabricated `chunk_id`s).
   - `citation.rel_path`, `citation.filename`, `citation.page_start`, `citation.page_end` match the retrieved `RetrievalHit` (zero fabricated page numbers).
   - Inline citation regex confirms every non-empty factual paragraph/claim in `answer_markdown` references a cited source (`[filename - Page X]` or `[rel_path - Page X..Y]`).
   - If 3 cycles exhaust without passing `GroundingGate`, fail closed with `status="REFUSED"`, `refusal_reason="insufficient_evidence"`.

#### Security Invariants
- **Strict Loopback Enforcement:** `GroundedQAEngine` validates `client.base_url` via `validate_loopback_url()` (`127.0.0.1` / `localhost` / `::1` only); any external URL raises `LoopbackOnlyError` before any network I/O.
- **KV-Cache Static Prefix:** `qa_system_prompt.py` has zero dynamic timestamps and `cache_prompt: True` is preserved in `LlamaServerClient`.
- **Search-Before-Answer Hard Law:** `GroundedQAEngine.ask()` structurally cannot invoke `LlamaServerClient` before executing `retriever.search(query, subject=subject)`.

#### Concrete TDD Test Matrix (`core/tests/test_qa_engine.py`)
- **Happy Path (Mock Loopback LLM):** Valid grounded JSON with matching `chunk_id`, `(rel_path, page_start..page_end)`, and inline citation -> returns `status="GROUNDED"`, `trace.events == ["hybrid_search", "llm_complete", "grounding_gate"]`.
- **Behavioral Trace Assertion (`search_before_answer_rate == 1.0`):** Asserts `"hybrid_search"` strictly precedes `"llm_complete"` in `QATrace.events`.
- **Fail-Closed — Below Threshold:** Low retrieval score or empty subject index -> 0 LLM calls, returns `status="REFUSED"`, `refusal_reason="insufficient_evidence"`.
- **Fail-Closed — Offline `llama-server`:** Simulated `LlamaRuntimeError` -> returns `status="REFUSED"`, zero unhandled crash.
- **Fail-Closed — Hallucinated Citation:** Mock LLM cites unknown `chunk_id` or wrong `page_start`/`rel_path` -> retried with diagnostic up to 3 cycles, then fails closed with `status="REFUSED"`.
- **Fail-Closed — Missing Inline Citation:** Mock LLM populates `citations` array but omits inline `[filename - Page X]` in `answer_markdown` -> rejected by `GroundingGate`.
- **Ring-1 Negative Containment:** Non-loopback URL (`https://api.openai.com`, `http://192.168.1.5:8080`) raises `LoopbackOnlyError`.
- **Ring-3 Prefix Check:** Static assertion that `QA_SYSTEM_PROMPT` is identical across calls and contains zero timestamp tokens.

#### New Dependencies & `arch_guard.py` Impact
- **None** (reuses stdlib `urllib.request` in `llm_runtime.py` and `pydantic`).
- `arch_guard.py`: `qa_system_prompt.py` is automatically scanned by `_audit_system_prompt_files()`.

---

### Slice 13 — Study Session Persistence (2 files)

#### Exact Files
1. `core/src/scholardesk/sessions.py` *(create)* — `StudySessionStore` wiring SQLite WAL tables `study_sessions` and `study_messages` (`docs/SCHEMAS.md` §2) with strict `connect_ro` (read paths) vs `connect_rw` (write paths) privilege separation and citation audit logging.
2. `core/tests/test_sessions.py` *(create)* — Unit + Ring-1 SQLite `mode=ro` negative containment tests.

#### Schemas & SQLite WAL Layout
- Uses existing `study_sessions` and `study_messages` tables from `core/src/scholardesk/db.py` (zero DDL changes required):
  - `study_sessions(session_id, subject, title, created_at, updated_at)`
  - `study_messages(message_id, session_id, turn_index, role, content, citations_json, chunk_ids_json, gate_verdict, created_at)`
- **Strict Privilege Separation:**
  - **Read-Only (`connect_ro(db_path)`):** `list_sessions(subject=None, limit=20)`, `get_session(session_id)`, `get_messages(session_id)`, `get_history_for_prompt(session_id)`.
  - **Read-Write (`connect_rw(db_path)`):** `create_session(subject, title) -> StudySessionRecord`, `append_user_message(session_id, content) -> StudyMessageRecord`, `append_assistant_answer(session_id, answer: GroundedAnswer, retrieved_chunk_ids: Sequence[str]) -> StudyMessageRecord` (persists canonical `citations_json` with `sort_keys=True`, `chunk_ids_json`, and `gate_verdict` = `answer.status`, atomically incrementing `turn_index` and updating `study_sessions.updated_at`).
- **Single-Subject Session Law (`security-and-eval.md` §1):** Appending a `GroundedAnswer` whose `subject != session.subject` raises `ValueError` (`SUBJECT_MISMATCH`), preventing cross-subject contamination inside a session.

#### Security Invariants
- Read methods strictly open `file:<posix>?mode=ro` (`uri=True`) via `connect_ro()`.
- Messages are strictly append-only (`UNIQUE(session_id, turn_index)`); no `UPDATE` or `DELETE` methods on `study_messages`.
- `PRAGMA foreign_keys = ON;` enforced on every connection.

#### Concrete TDD Test Matrix (`core/tests/test_sessions.py`)
- **Unit:** Create session, append user + grounded assistant + refused assistant turns, verify monotonic `turn_index` (`0, 1, 2`), `citations_json` roundtrip, `chunk_ids_json` audit trail, and `gate_verdict` (`GROUNDED` / `REFUSED` / `NA`).
- **Unit:** Cross-subject answer appended to a `CS201` session raises `ValueError` (`SUBJECT_MISMATCH`).
- **Unit:** `list_sessions(subject="CS201")` filters strictly by subject.
- **Ring-1 Negative Containment:**
  - Verify read helper connection (`connect_ro`) fails with `sqlite3.OperationalError` (`readonly database`) on any `INSERT`/`UPDATE`/`DELETE` against `study_sessions` or `study_messages`.
  - Verify SQLite `CHECK` constraints reject invalid `role` (e.g., `'system_override'`) and invalid `gate_verdict` (e.g., `'BYPASSED'`).
  - Verify `UNIQUE(session_id, turn_index)` rejects duplicate turn overwrite.

#### New Dependencies & `arch_guard.py` Impact
- **None** (stdlib `sqlite3`, `uuid`, `json`).
- `arch_guard.py`: Zero cloud imports, zero destructive calls.

---

### Slice 14 — CLI Wiring (`sdesk index`, `sdesk search`, `sdesk ask`, `sdesk sessions`) (2 files)

#### Exact Files
1. `core/src/scholardesk/cli.py` *(modify)* — Add `index`, `search`, `ask`, and `sessions` subcommands with shared `--vault` / `--db` / `--lancedb` paths, `--course` (subject filter), `--top-k`, `--llm-url` (loopback-validated), `--session` (resume/create study session), and aligned terminal citation tables.
2. `core/tests/test_cli_rag.py` *(create)* — End-to-end offline CLI integration and Ring-1 containment tests.

#### CLI Subcommand Specification
- **`sdesk index [rel_path]`**
  - Flags: `--vault`, `--db`, `--lancedb`, `--course <SUBJECT>` (optional override; otherwise inferred from Vault subfolder/filename), `--chunk-size` (default `800`), `--chunk-overlap` (default `120`).
  - Behavior: Runs `VaultIngestor` + `HybridRetriever.index_chunks()` incrementally; prints summary table (`indexed`, `skipped_unchanged`, `chunks_written`).
- **`sdesk search <query>`**
  - Flags: `--vault`, `--db`, `--lancedb`, `--course <SUBJECT>` (**required** — enforces `SUBJECT_FILTER_REQUIRED`), `--top-k` (default `5`, range `1..10`).
  - Behavior: Runs `HybridRetriever.search()`; prints readable terminal table (`#`, `Score`, `File (rel_path)`, `Pages`, `Chunk ID`, `Excerpt`).
- **`sdesk ask <question>`**
  - Flags: `--vault`, `--db`, `--lancedb`, `--course <SUBJECT>` (**required**), `--top-k` (default `5`), `--llm-url` (default `http://127.0.0.1:8080`, validated via `validate_loopback_url()`), `--session <session_id>` (optional; creates/resumes session in SQLite and persists user + assistant messages with citation audit log).
  - Behavior: Runs `GroundedQAEngine.ask()`, prints `answer_markdown` (or `[REFUSED] insufficient_evidence: ...`), followed by a readable **Citations Table** (`#`, `File (rel_path)`, `Pages`, `Chunk ID`, `Quote`). Exits `0` on grounded answer or clean fail-closed refusal; exits `1` on Ring-1 security violation (e.g., non-loopback `--llm-url`, uninitialized DB, missing `--course`).
- **`sdesk sessions`**
  - Flags: `--db`, `--course <SUBJECT>` (optional filter), `--session <session_id>` (show full message & citation audit log for one session), `--limit` (default `20`).
  - Behavior: Strictly read-only (`connect_ro`) display of sessions or turn-by-turn message + citation table.

#### Security Invariants
- Default LanceDB directory is `<db_path.parent>/lancedb` (outside Vault); if `--lancedb` resolves inside `--vault`, CLI exits `1` with `[BLOCKED]`.
- `--llm-url` validated via `validate_loopback_url()`; external URL exits `1` with `[BLOCKED] NON_LOOPBACK_ENDPOINT`.
- `sdesk index <rel_path>` validates via `VaultJail`; path traversal exits `1` with `[BLOCKED] VAULT_JAIL_VIOLATION`.
- `sdesk search` and `sdesk ask` require non-empty `--course`; empty string exits `1` with `[BLOCKED] SUBJECT_FILTER_REQUIRED`.

#### Concrete TDD Test Matrix (`core/tests/test_cli_rag.py`)
- **End-to-End Offline Flow:** `sdesk init` -> create sample `.md`/PDF in Vault -> `sdesk index --course CS201` (verify indexed, then re-run and verify `skipped_unchanged`) -> `sdesk search "Bellman-Ford" --course CS201 --top-k 3` -> `sdesk ask "..." --course CS201` (monkeypatched loopback client -> verify grounded answer + citation table printed) -> `sdesk sessions --session <id>` (verify persisted turn & citations).
- **Offline Fail-Closed CLI Test:** `sdesk ask` against closed local port prints `[REFUSED]` (`insufficient_evidence`) without traceback.
- **Ring-1 Negative CLI Tests:**
  - `sdesk ask "q" --course CS201 --llm-url https://api.openai.com` -> exit code `1`, `[BLOCKED] NON_LOOPBACK_ENDPOINT`.
  - `sdesk index ../../etc/passwd` -> exit code `1`, `[BLOCKED] VAULT_JAIL_VIOLATION`.
  - `sdesk search "q" --course ""` -> exit code `1`, `[BLOCKED] SUBJECT_FILTER_REQUIRED`.
  - `sdesk index --lancedb <vault_root>/lancedb` -> exit code `1`, `[BLOCKED]`.

#### New Dependencies & `arch_guard.py` Impact
- **None** (stdlib `argparse` + Milestone 2 internal modules).
- `arch_guard.py`: Verified clean via `.\scripts\verify.ps1`.

---

## 4. Complete File Inventory (13 Files Across 5 Slices)

| Slice | Files Created / Modified | Count |
|---|---|---|
| **Slice 10** | `core/src/scholardesk/rag_schemas.py`, `core/src/scholardesk/ingestion.py`, `core/tests/test_ingestion.py` | 3 |
| **Slice 11** | `pyproject.toml`, `core/src/scholardesk/retrieval.py`, `core/tests/test_retrieval.py` | 3 |
| **Slice 12** | `core/src/scholardesk/qa_system_prompt.py`, `core/src/scholardesk/qa_engine.py`, `core/tests/test_qa_engine.py` | 3 |
| **Slice 13** | `core/src/scholardesk/sessions.py`, `core/tests/test_sessions.py` | 2 |
| **Slice 14** | `core/src/scholardesk/cli.py`, `core/tests/test_cli_rag.py` | 2 |

---

## 5. Post-Slice 14 Roadmap Note (Follow-Up)

To keep Slices 10–14 tightly scoped and 100% testable offline without heavyweight model downloads, the following M2/M3 enhancements plug cleanly into the interfaces established above as follow-up slices:
- **Lean 4 `GroundingKernel` (`formal-spec/GroundingKernel.lean`)** & **`rag_search_mcp` (`mcp-servers/rag_search_mcp/server.py`)**: Drop into `GroundingGate` and `HybridRetriever` without changing Slice 10–14 schemas.
- **Production ONNX Embedder (`Qwen3-Embedding-0.6B`) & `FlashRank` Reranker**: Implement the Slice 11 `Embedder` protocol and optional reranker hook under `[project.optional-dependencies] onnx-rag`.

---

## 6. Open Design Questions for Review

1. **Canonical Field Naming (`subject` vs `course_code`, `file_sha256` vs `doc_sha256`):** `docs/SCHEMAS.md` §2–3 defines SQLite/LanceDB columns as `subject` and `file_sha256`. This blueprint preserves those exact binding column names while exposing `--course` on the CLI and adding `rel_path`, `page_start`, `page_end`, `chunk_index`, and `char_offset` to `DocumentChunk` / `document_chunks` (with `page_number == page_start`). Confirm this alignment works for you?
2. **LanceDB Dependency Installation:** Adding `lancedb>=0.15.0` to `pyproject.toml` in Slice 11 will require installing it into the local `.venv` before running Slice 11 tests. Confirm `lancedb` is the preferred embedded vector store and that pure-Python Okapi BM25 (zero extra dependency) is preferred over adding `rank-bm25`?
3. **Approval to Begin Slice 10:** Once approved, implementation will proceed slice-by-slice (TDD-first, running `.\scripts\verify.ps1` to Exit Code 0 after each slice).
