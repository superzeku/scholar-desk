# Milestone 3 Implementation Blueprint: Formal Grounding Kernel, Read-Only RAG MCP, Calibrated Trace Evals & Loopback Local UI Bridge

**Status:** DRAFT — AWAITING USER APPROVAL (Planning Only; Zero Source/Test Files Modified)  
**Target Milestone:** M2/M3 Completion — Formal `GroundingKernel`, `rag_search_mcp`, Offline Reranker/ONNX Polish, Calibrated Behavioral Trace Evals (`eval_metrics`), and Loopback-Only Local API Bridge (`docs/ARCHITECTURE.md` §7)  
**Slices:** Slice 15 through Slice 19 (5 atomic vertical slices, strictly ≤ 3 files per slice)  
**Binding Contracts Verified:** `GEMINI.md`, `docs/ARCHITECTURE.md`, `docs/SCHEMAS.md`, `docs/TOOLS_SPEC.md`, `docs/HARNESS_AND_EVALS.md`, `.agents/rules/00-hard-laws.md`, `.agents/rules/security-and-eval.md`, `plans/milestone-2-local-rag.md`

---

## 1. Graphify Architecture Baseline (Post-Slice 14)

Inspected via `graphify-out/GRAPH_REPORT.md` (973 nodes, 2,543 edges, 43 communities, 0 import cycles), `graphify query`, `graphify path`, and `graphify outline`:

- **Core God Nodes & Module Boundaries:**
  - `connect_ro()` (38 edges) & `connect_rw()` (24 edges) in `core/src/scholardesk/db.py` enforce least-privilege SQLite WAL access across all 5 tables (`documents`, `file_ops_log`, `study_sessions`, `study_messages`, `eval_metrics`).
  - `VaultJail` (37 edges) & `VaultJailViolation` (25 edges) in `core/src/scholardesk/vault.py` anchor Ring-1 containment across M1 (`FileOpsEngine`, `DeterministicTriageFilter`, `StageBTriager`, `MutationGate`) and M2 (`VaultIngestor`, `cli.py`).
  - `FileOpsMCPServer` (`mcp-servers/file_ops_mcp/server.py`) connects to `VaultJail` in 2 hops (`FileOpsMCPServer -> FileOpsEngine -> VaultJail`) and implements `stdio` JSON-RPC 2.0 with sorted schemas and Layer-5 `ToolCallTraceEntry` (`compute_approval_before_move_rate()`).
  - `HybridRetriever` (`core/src/scholardesk/retrieval.py`, 24 edges) connects embedded LanceDB + pure-Python Okapi BM25 + RRF (`k=60`) with `DeterministicHashEmbedder` and `LlamaServerEmbedder` under mandatory `subject` isolation.
  - `GroundedQAEngine` & `GroundingGate` (`core/src/scholardesk/qa_engine.py`) enforce search-before-answer and fail-closed citation checking, with an existing `external_verifier: ExternalGroundingVerifier | None` hook (`qa_engine.py:L150`) ready for Lean 4 `GroundingKernel`.
  - `StudySessionStore` (`core/src/scholardesk/sessions.py`, 29 edges) bridges `GroundedQAEngine` and `connect_ro()`/`connect_rw()` via `cli.py` (`GroundedQAEngine <--imports-- cli.py --imports--> connect_ro()`).
- **Remaining Binding Gaps Identified Against `docs/`:**
  1. `formal-spec/GroundingKernel.lean` (`docs/TOOLS_SPEC.md` §4.2) is not yet implemented (`lakefile.toml` builds only `file_safety_kernel`).
  2. `RetrievalHit` (`rag_schemas.py:L88`) lacks `rerank_score`, and no `Reranker` / local-only ONNX/FlashRank adapter exists yet (`docs/ARCHITECTURE.md` §1.2, `docs/TOOLS_SPEC.md` §3.1).
  3. `mcp-servers/rag_search_mcp/server.py` (`docs/TOOLS_SPEC.md` §3: `hybrid_search`, `fetch_chunk_context`) does not exist yet.
  4. `evals/golden_set/` is empty; no automated behavioral trace eval runner or Calibration Matrix writer to SQLite `eval_metrics` exists yet (`docs/HARNESS_AND_EVALS.md` §2–3).
  5. No loopback-only local HTTP bridge exists yet to decouple the thin Tauri + React 19 UI shell (`desktop-ui/`) from `core/src/` business logic (`docs/ARCHITECTURE.md` §1.2, §3, §7).

---

## 2. Classification Across the 5-Layer Agent Stack

1. **Layer 1 — Context & KV-Cache (Slices 17, 19):**
   - `rag_search_mcp` registers an immutable tool list (`hybrid_search`, `fetch_chunk_context`) at startup with alphabetically sorted JSON parameter schemas (`sort_keys=True`), zero dynamic timestamps, and pointer-preserving chunk lookup (`fetch_chunk_context` by `chunk_id` + `subject`).
2. **Layer 2 — Hybrid Loop (Slices 16, 17):**
   - Deterministic retrieval & reranking (`HybridRetriever` -> `Reranker` producing calibrated `[0.0, 1.0]` `rerank_score`) runs before any LLM call; low-score or empty results short-circuit with 0 LLM calls.
3. **Layer 3 — Fail-Closed Gate (Slices 15, 16):**
   - Pure Lean 4 `GroundingKernel` (`formal-spec/GroundingKernel.lean`) formally verifies `search_executed`, `subject_matched`, `has_inline_citations`, non-empty `citation_chunk_ids ⊆ retrieved_chunk_ids`, and `max_rerank_score_x1000 >= min_threshold_x1000`. `LeanGroundingVerifier` plugs into `GroundingGate.external_verifier` and fails closed (`REFUSED`) on any non-`GROUNDED` verdict, timeout, non-zero exit, or malformed JSON.
4. **Layer 4 — 4-Ring Harness (Slices 15–19):**
   - **Ring 1 (Containment):** Pure Lean 4 core (no `mathlib`/`sorry`/`axiom`), `rag_search_mcp` strict `connect_ro()` (`mode=ro`) + zero write/delete tools, mandatory `subject` pre-filter (`SUBJECT_FILTER_REQUIRED`), cross-subject `CHUNK_NOT_FOUND_IN_SUBJECT`, loopback-only `127.0.0.1` binding (`validate_loopback_host`), local-only model directory validation (zero network downloads).
   - **Ring 2 (Guides):** Golden eval dataset + mis-selection / grounding regression tracking in `evals/golden_set/v1_cases.json`.
   - **Ring 3 (Sensors):** `.\scripts\verify.ps1` automatically audits `GroundingKernel.lean` via `arch_guard.py` and compiles both Lean 4 kernels via `lake build`, plus `ruff check .` and `pytest -q`.
   - **Ring 4 (Permissions):** `rag_search_mcp` and all read/search/eval endpoints NEVER prompt for approval; `POST /triage/execute` in `local_api.py` strictly requires a verified, diff-bound, unconsumed Ring-4 `approval_token`.
5. **Layer 5 — Behavioral Trace Evals (Slices 17, 18, 19):**
   - `rag_search_mcp` records `ToolCallTraceEntry` (`search_before_answer_rate`), and `eval_runner.py` computes and persists the full per-behavior breakdown table + Human vs. Automated Gate Calibration Matrix (`false_pass_count -> 0`) into SQLite `eval_metrics`.

---

## 3. Atomic Vertical Slices (Slice 15 – Slice 19, ≤ 3 Files per Slice)

### Slice 15 — Pure Lean 4 `GroundingKernel` Formal Verifier (3 files)

#### Exact Files
1. `formal-spec/GroundingKernel.lean` *(create)* — Pure Lean 4 Core verifier matching `docs/TOOLS_SPEC.md` §4.2 (`stdin`/`stdout` JSON, zero network/filesystem side effects, zero `mathlib`/`sorry`/`axiom`). Defines `GroundingVerdict` (`GROUNDED | REFUSED`), `GroundingInput`, deterministic fail-closed JSON parser, checker `evaluateGrounding`, and formal soundness theorems proving `evaluateGrounding input = GROUNDED` iff all 6 preconditions hold (`search_executed`, `subject_matched`, `has_inline_citations`, `citation_chunk_ids` non-empty, `citation_chunk_ids ⊆ retrieved_chunk_ids`, and `max_rerank_score_x1000 >= min_threshold_x1000`).
2. `formal-spec/lakefile.toml` *(modify)* — Add `[[lean_exe]] name = "grounding_kernel" root = "GroundingKernel"` and set `defaultTargets = ["file_safety_kernel", "grounding_kernel"]` so `.\scripts\verify.ps1` (`lake build`) compiles both kernels on every run.
3. `core/tests/test_grounding_kernel.py` *(create)* — Ring-1 negative containment & Hypothesis property tests invoking the compiled `grounding_kernel` binary via `subprocess.run`.

#### Security & Hardware Invariants
- **100% Offline & Pure Core:** Zero `mathlib`, zero `sorry`, zero `axiom`, zero external imports, zero filesystem/network I/O.
- **Fail-Closed JSON Parsing:** Any empty input, truncated JSON, wrong field type, negative threshold, or missing key emits `{"reasons": [...], "verdict": "REFUSED"}`.
- **Hardware:** Native Lean 4 binary runs on CPU in milliseconds (< 20 MB RAM, 0 MB VRAM).
- **Zero Vault Mutations / Zero Hard Deletes:** Pure `stdin -> stdout` filter.

#### Concrete TDD Test Matrix (`core/tests/test_grounding_kernel.py` — 0 Network Downloads)
- **Happy Path:** Valid `docs/TOOLS_SPEC.md` §4.2 payload returns `{"reasons": [], "verdict": "GROUNDED"}`.
- **Single-Precondition Failures:** Parametrized tests flipping each precondition independently (`search_executed=false`, `subject_matched=false`, `has_inline_citations=false`, `citation_chunk_ids=[]`, `citation_chunk_ids` containing an unretrieved ID, `max_rerank_score_x1000 < min_threshold_x1000`) -> each returns `REFUSED` with specific machine-readable reason.
- **Multi-Violation Aggregation:** Multiple violated preconditions report all corresponding reasons.
- **Malformed/Adversarial JSON:** Empty stdin, invalid JSON, extra/missing fields, non-integer scores -> fail-closed `REFUSED`.
- **Hypothesis Property Tests:** For arbitrary boolean flags, chunk ID lists, and integer scores (`0..1000`), compiled binary verdict matches the formal Python reference oracle 100% of the time.

#### Dependencies & `arch_guard.py` Impact
- **New Dependencies:** None (uses existing Lean 4 toolchain in PATH).
- **`arch_guard.py`:** `_audit_lean_formal_spec()` automatically scans `formal-spec/GroundingKernel.lean` for forbidden `mathlib`, `sorry`, and `axiom`.

---

### Slice 16 — Offline Reranker, Local-Only ONNX/FlashRank Adapters & `LeanGroundingVerifier` Bridge (3 files)

#### Exact Files
1. `core/src/scholardesk/rag_schemas.py` *(modify)* — Add backward-compatible optional field `rerank_score: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)` to `RetrievalHit` (preserving all existing Slice 10–14 tests).
2. `core/src/scholardesk/reranker.py` *(create)* —
   - `Reranker` protocol (`rerank(query: str, hits: Sequence[RetrievalHit], top_k: int) -> list[RetrievalHit]`).
   - `DeterministicLexicalReranker` (zero-download default for offline `pytest` and CPU-light operation; computes calibrated `[0.0, 1.0]` `rerank_score` from normalized query-term overlap + exact phrase/bigram boost + normalized `rrf_score`).
   - Optional lazy-imported `FlashRankReranker` and `LocalOnnxEmbedder` (implements `Embedder` protocol for `Qwen3-Embedding-0.6B` ONNX Runtime on CPU AVX-VNNI) that **strictly require a pre-existing local `model_dir` on disk** and fail closed with `LocalModelNotFoundError` — NEVER triggering network/HuggingFace downloads.
   - `LeanGroundingVerifier` implementing `GroundingGate`'s `ExternalGroundingVerifier` callable (`qa_engine.py:L150`), locating `default_grounding_kernel_path()`, scaling `max_rerank_score_x1000 = int(round(max_score * 1000))`, invoking `grounding_kernel` via `subprocess.run(..., timeout=5.0)`, and failing closed to `(False, reason)` on any timeout, missing binary, non-zero exit, corrupted JSON, or `REFUSED` verdict.
3. `core/tests/test_reranker_and_gate.py` *(create)* — Unit, Hypothesis property, and end-to-end `GroundedQAEngine` + compiled `GroundingKernel` containment tests.

#### Security & Hardware Invariants
- **100% Offline (Zero Runtime Downloads):** `FlashRankReranker` and `LocalOnnxEmbedder` validate `model_dir.is_dir()` and required local artifact files before importing optional backends; missing directories raise `LocalModelNotFoundError` before any library initialization.
- **Hardware Budgets:** CPU-only execution (< 2.0 GB RAM target; `DeterministicLexicalReranker` uses < 5 MB RAM, 0 MB VRAM).
- **Fail-Closed Formal Gate:** `LeanGroundingVerifier` rejects any `GroundedAnswer` if `grounding_kernel` is missing, crashes, times out, outputs invalid JSON, or returns `REFUSED`.
- **Zero Vault Mutations / Zero Hard Deletes / Read-Only:** Pure in-memory scoring and subprocess verification.

#### Concrete TDD Test Matrix (`core/tests/test_reranker_and_gate.py` — 0 Network Downloads)
- **Unit (`DeterministicLexicalReranker`):** Promotes exact-match passage over weaker lexical match; attaches finite `rerank_score` in `[0.0, 1.0]`; deterministic tie-breaking by `chunk_id`.
- **Hypothesis Property Tests:** For arbitrary queries and `RetrievalHit` lists, `rerank()` preserves `len <= top_k`, never invents `chunk_id`s, outputs `0.0 <= rerank_score <= 1.0`, and is sorted descending by `rerank_score`.
- **Ring-1 Offline Containment:** Instantiating `FlashRankReranker(model_dir=missing_path)` or `LocalOnnxEmbedder(model_dir=missing_path)` raises `LocalModelNotFoundError` with zero network calls.
- **Formal Gate Integration (`GroundedQAEngine` + compiled `GroundingKernel`):**
  - Valid grounded answer with `rerank_score >= threshold` passes `LeanGroundingVerifier` -> `status="GROUNDED"`.
  - Low `rerank_score` below `min_threshold_x1000` -> `REFUSED`.
  - Simulated corrupted stdout, non-zero exit code, missing kernel binary, and `subprocess.TimeoutExpired` -> all fail closed to `REFUSED`.

#### Dependencies & `arch_guard.py` Impact
- **New Dependencies:** None required in default `[project.dependencies]` (`flashrank` and `onnxruntime` are already optional under `[project.optional-dependencies] onnx-rag` in `pyproject.toml`).
- **`arch_guard.py`:** Zero cloud SDK imports, zero destructive delete calls.

---

### Slice 17 — `rag_search_mcp` Read-Only `stdio` JSON-RPC 2.0 Server (3 files)

#### Exact Files
1. `core/src/scholardesk/retrieval.py` *(modify)* — Add strictly read-only `fetch_chunk_context(self, chunk_id: str, subject: str) -> DocumentChunk | None` to `HybridRetriever` (validating non-empty `subject` via `_validate_subject()` and querying LanceDB with `chunk_id = '...' AND subject = '...'` so cross-subject access returns `None`) and optional `reranker` hook on `HybridRetriever.search(...)`.
2. `mcp-servers/rag_search_mcp/server.py` *(create)* — Strictly read-only `stdio` JSON-RPC 2.0 MCP server implementing `docs/TOOLS_SPEC.md` §3:
   - Tools registered once at startup with recursively sorted JSON parameter schemas (`sort_keys=True`):
     1. `hybrid_search` (`doc_type?`, `query`, `subject`, `top_k?`) -> returns `{"chunks": [...], "subject": "..."}` with `rerank_score`, or `{"code": "SUBJECT_FILTER_REQUIRED", "error": "...", "ok": false}`.
     2. `fetch_chunk_context` (`chunk_id`, `subject`) -> returns chunk text + `file_sha256`, `filename`, `page_number`, `subject`, or `{"code": "CHUNK_NOT_FOUND_IN_SUBJECT", "error": "...", "ok": false}`.
   - Opens SQLite strictly via `connect_ro(db_path)` (`mode=ro`, `uri=True`) for any document metadata lookup — NEVER imports `connect_rw`.
   - Records Layer-5 `ToolCallTraceEntry` list and exposes `compute_search_before_answer_rate()` mirroring `mcp-servers/file_ops_mcp/server.py`.
3. `core/tests/test_rag_search_mcp.py` *(create)* — Protocol conformance, KV-cache schema sorting, Ring-1 negative containment, and Hypothesis subject-isolation tests.

#### Security & Hardware Invariants
- **Transport:** `stdio` JSON-RPC 2.0 ONLY (no HTTP socket, no listening port).
- **Least-Privilege SQLite (`mode=ro`):** `rag_search_mcp` uses `connect_ro()` exclusively; any SQLite write attempt fails at the driver level (`sqlite3.OperationalError: attempt to write a readonly database`).
- **Zero Vault Mutations & Unrepresentable `HardDelete`:** Exposes strictly 2 read-only tools (`hybrid_search`, `fetch_chunk_context`). Zero write, move, or delete tools.
- **Mandatory Subject Isolation:** Empty/whitespace `subject` rejected with `SUBJECT_FILTER_REQUIRED`; cross-subject `chunk_id` rejected with `CHUNK_NOT_FOUND_IN_SUBJECT`.
- **KV-Cache Stability:** Immutable tool registry with alphabetically sorted JSON keys verified recursively.

#### Concrete TDD Test Matrix (`core/tests/test_rag_search_mcp.py` — 0 Network Downloads)
- **Protocol & KV-Cache:** `initialize`, `tools/list` returns exactly `["fetch_chunk_context", "hybrid_search"]` with recursively sorted keys identical across calls.
- **Happy Path (`hybrid_search` & `fetch_chunk_context`):** Indexed `CS201` and `PHYS101` chunks -> `hybrid_search` returns `CS201` hits with `rerank_score` in `[0.0, 1.0]`; `fetch_chunk_context` resolves exact chunk text and `file_sha256`.
- **Ring-1 Negative Containment:**
  - `hybrid_search` with `subject=""` or `"   "` -> `code="SUBJECT_FILTER_REQUIRED"`, `ok=False`.
  - `fetch_chunk_context` with valid `CS201` `chunk_id` under `subject="PHYS101"` -> `code="CHUNK_NOT_FOUND_IN_SUBJECT"`, `ok=False`.
  - Calling unknown tool (e.g., `delete_file` or `execute_verified_move`) -> JSON-RPC error `-32601`.
  - Direct verification that the server's SQLite connection is `mode=ro` (`INSERT` raises `sqlite3.OperationalError`).
- **Hypothesis Property Tests:** For arbitrary `subject_a != subject_b`, `fetch_chunk_context(chunk_from_a, subject_b)` always returns `CHUNK_NOT_FOUND_IN_SUBJECT`.

#### Dependencies & `arch_guard.py` Impact
- **New Dependencies:** None (stdlib `json`, `sys`, `argparse` + existing `scholardesk` modules).
- **`arch_guard.py`:** `_audit_python_runtime_dirs()` automatically audits `mcp-servers/rag_search_mcp/server.py` for zero cloud imports and zero destructive deletes.

---

### Slice 18 — Offline Behavioral Trace Eval Harness & Calibration Matrix (`eval_metrics`) (3 files)

#### Exact Files
1. `evals/golden_set/v1_cases.json` *(create)* — Versioned (`dataset_version: "v1.0.0"`) 100% offline Golden Eval Suite containing synthetic academic corpus documents (English + Vietnamese academic excerpts) and stratified behavioral test cases with human ground-truth labels (`expected_human_label: "PASS" | "FAIL"`):
   - Grounded in-subject Q&A cases (including Vietnamese course notes) expecting `GROUNDED` + valid citations,
   - Out-of-scope / cross-subject / empty-evidence Q&A cases expecting `REFUSED`,
   - Adversarial / fault-injected cases (hallucinated `chunk_id`, missing inline citation, wrong page number, low rerank score) verifying fail-closed `REFUSED` (`True Fail`, `False Pass == 0`),
   - File-organization MCP trace cases (`preview_move_diff` + Ring-4 `approval_token` -> `execute_verified_move` vs forged token block) verifying `approval_before_move_rate == 1.0`.
2. `core/src/scholardesk/eval_runner.py` *(create)* — Layer-5 Behavioral Trace Eval Runner:
   - Executes all `v1_cases.json` cases offline using `DeterministicHashEmbedder` + `DeterministicLexicalReranker` + `LeanGroundingVerifier` (compiled `grounding_kernel`) + loopback mock LLM (or optional local loopback `llama-server` URL validated via `validate_loopback_url()`).
   - Computes every mandatory metric in `docs/HARNESS_AND_EVALS.md` §2.3: `citation_rate`, `search_before_answer_rate`, `refusal_accuracy`, `approval_before_move_rate`, `json_accuracy`, `avg_latency_ms`, `tokens_per_sec`, `peak_vram_mb` (optional local `nvidia-smi` probe with safe `0.0` fallback when no GPU/daemon is active).
   - Computes the Human vs. Automated Gate **Calibration Matrix** (`true_pass`, `false_fail`, `false_pass_count`, `true_fail`).
   - Formats the mandatory **Per-Behavior Breakdown Table** (never aggregate-only output).
   - Persists run records into SQLite `eval_metrics` via `connect_rw(db_path)` and provides read-only history retrieval via `connect_ro(db_path)`.
3. `core/tests/test_eval_runner.py` *(create)* — End-to-end offline eval runner, Calibration Matrix, SQLite `eval_metrics` persistence, and fault-injection tests.

#### Security & Hardware Invariants
- **100% Offline & Loopback-Only:** Runs completely offline in `pytest` with zero external downloads or sockets; optional live `--llm-url` passes `validate_loopback_url()`.
- **Least-Privilege SQLite:** Eval run persistence uses `connect_rw()` strictly for `INSERT INTO eval_metrics`; listing/reading past runs uses `connect_ro()`.
- **Hardware Telemetry Gate:** `peak_vram_mb` checked against `< 4096.0 MB` hard law (`docs/HARNESS_AND_EVALS.md` §2.3).
- **Zero Vault Mutations on Real Vault:** Eval runner executes file-op trace cases strictly inside an isolated temporary Vault directory.

#### Concrete TDD Test Matrix (`core/tests/test_eval_runner.py` — 0 Network Downloads)
- **Full Offline Golden Suite Run:** Executes `evals/golden_set/v1_cases.json` end-to-end -> asserts `search_before_answer_rate == 1.0`, `approval_before_move_rate == 1.0`, `citation_rate >= 0.98`, `refusal_accuracy >= 0.95`, `json_accuracy >= 0.99`, `false_pass_count == 0`, `peak_vram_mb < 4096.0`.
- **Per-Behavior Table Contract:** Asserts rendered report includes every required metric column name and Calibration Matrix counts (`True Pass`, `False Fail`, `False Pass`, `True Fail`).
- **SQLite `eval_metrics` Persistence & Ring-1 Containment:** Persisted row roundtrips via `connect_ro()`; invalid metric values (e.g., `citation_rate = 1.5` or `total_cases = 0`) rejected by SQLite `CHECK` constraints; reading connection cannot `INSERT` into `eval_metrics`.
- **Calibration Fault-Injection Test:** Deliberately feeding an ungrounded `PASS` verdict on a human-`FAIL` case increments `false_pass_count == 1` and flags gate failure.

#### Dependencies & `arch_guard.py` Impact
- **New Dependencies:** None (stdlib `json`, `time`, `subprocess`, `tempfile`, `sqlite3`).
- **`arch_guard.py`:** Zero cloud imports, zero destructive deletes (`tempfile.TemporaryDirectory()` used cleanly without manual `shutil.rmtree` / `os.remove` in `core/src/`).

---

### Slice 19 — Loopback-Only Local Study & HITL API Bridge + `sdesk eval` / `sdesk serve` CLI (3 files)

#### Exact Files
1. `core/src/scholardesk/local_api.py` *(create)* — Minimal stdlib `http.server.ThreadingHTTPServer` JSON API strictly bound to `127.0.0.1` (enforced via `validate_loopback_host(host)`, rejecting `0.0.0.0`, LAN IPs, or remote hostnames at startup) serving as the thin backend bridge for the upcoming Tauri + React 19 desktop UI (`docs/ARCHITECTURE.md` §1.2, §3):
   - **Read-Only Endpoints (`connect_ro` / read-only retriever):** `GET /health`, `GET /sessions`, `GET /sessions/<id>/messages`, `POST /search` (mandatory `subject`), `GET /evals/latest`.
   - **Study Q&A Endpoint:** `POST /ask` (delegates to `GroundedQAEngine` + `LeanGroundingVerifier`, optional session persistence via `StudySessionStore`).
   - **Ring-4 File Triage Endpoints:** `POST /triage/preview` (read-only Before/After diff + Lean 4 `FileSafetyKernel` verdict), `POST /triage/execute` (strictly requires verified, diff-bound, unconsumed Ring-4 `approval_token` + `human_approved == true`; delegates to `FileOpsEngine`).
   - Zero `DELETE` routes and zero `HardDelete` capability.
2. `core/src/scholardesk/cli.py` *(modify)* — Add two subcommands:
   - `sdesk eval [--dataset evals/golden_set/v1_cases.json] [--db ...] [--llm-url ...] [--persist]`: Runs `eval_runner.py`, prints the per-behavior breakdown table and Calibration Matrix, persists to `eval_metrics` when `--persist` is set, and exits `1` if `false_pass_count > 0`, `search_before_answer_rate < 1.0`, or `approval_before_move_rate < 1.0`.
   - `sdesk serve [--host 127.0.0.1] [--port 8765] [--vault ...] [--db ...] [--lancedb ...] [--llm-url ...]`: Starts the loopback-only `local_api.py` server after validating `--host` and `--llm-url` as strict loopback.
3. `core/tests/test_local_api_and_eval_cli.py` *(create)* — Loopback HTTP integration tests (ephemeral `127.0.0.1:0` port), Ring-1 negative containment tests, and `sdesk eval` CLI end-to-end tests.

#### Security & Hardware Invariants
- **Strict Loopback Binding (`127.0.0.1` ONLY):** Binding to `0.0.0.0`, `::`, or any non-loopback host raises `LoopbackOnlyError` before socket creation.
- **No Unapproved Mutations (Ring 4):** `POST /triage/execute` rejects missing/forged/replayed `approval_token` or `human_approved != true` with HTTP `403` (`APPROVAL_TOKEN_INVALID`) before touching the filesystem.
- **Mandatory Subject Isolation:** `POST /search` and `POST /ask` without non-empty `subject` return HTTP `400` (`SUBJECT_FILTER_REQUIRED`).
- **Least-Privilege SQLite:** Read endpoints (`GET /sessions`, `GET /sessions/<id>/messages`, `GET /evals/latest`, `POST /search`) strictly use `connect_ro()`.
- **Hardware:** Pure Python stdlib `http.server` (< 25 MB RAM, 0 MB VRAM, zero extra dependencies).

#### Concrete TDD Test Matrix (`core/tests/test_local_api_and_eval_cli.py` — 0 Network Downloads)
- **Ring-1 Loopback Containment:** `create_local_api_server(host="0.0.0.0", ...)` and `sdesk serve --host 0.0.0.0` exit non-zero with `NON_LOOPBACK_ENDPOINT` / `LoopbackOnlyError`.
- **Read-Only & Study Endpoints (`127.0.0.1:0`):** `GET /health`, `POST /search` (valid subject vs empty subject `400`), `POST /ask` (grounded answer with citations vs out-of-scope `REFUSED`), `GET /sessions` & `GET /sessions/<id>/messages`.
- **Ring-4 HITL Endpoints:** `POST /triage/preview` returns Before/After diff without moving file; `POST /triage/execute` with forged token returns `403` (`APPROVAL_TOKEN_INVALID`) and leaves Vault untouched; valid host-issued token commits move and logs `COMMITTED` in `file_ops_log`.
- **CLI `sdesk eval`:** Runs `v1_cases.json` offline with `--persist`, prints per-behavior breakdown + Calibration Matrix, exits `0`, and persists row in SQLite `eval_metrics`.

#### Dependencies & `arch_guard.py` Impact
- **New Dependencies:** None (stdlib `http.server`, `urllib.request`, `json`, `threading`).
- **`arch_guard.py`:** Zero cloud imports, zero destructive deletes, zero dynamic timestamps in `*system_prompt*` files.

---

## 4. Complete File Inventory (15 Files Across 5 Slices)

| Slice | Files Created / Modified | Count |
|---|---|---|
| **Slice 15** | `formal-spec/GroundingKernel.lean`, `formal-spec/lakefile.toml`, `core/tests/test_grounding_kernel.py` | 3 |
| **Slice 16** | `core/src/scholardesk/rag_schemas.py`, `core/src/scholardesk/reranker.py`, `core/tests/test_reranker_and_gate.py` | 3 |
| **Slice 17** | `core/src/scholardesk/retrieval.py`, `mcp-servers/rag_search_mcp/server.py`, `core/tests/test_rag_search_mcp.py` | 3 |
| **Slice 18** | `evals/golden_set/v1_cases.json`, `core/src/scholardesk/eval_runner.py`, `core/tests/test_eval_runner.py` | 3 |
| **Slice 19** | `core/src/scholardesk/local_api.py`, `core/src/scholardesk/cli.py`, `core/tests/test_local_api_and_eval_cli.py` | 3 |

---

## 5. Knowledge Graph (`graphify-out/`) Refresh Policy

Per `.agents/rules/graphify.md`:
- **After every code slice (Slices 15–19):** Run `graphify update .` (AST-only, zero API cost) right after `.\scripts\verify.ps1` exits `0`, so `graphify-out/graph.json` and `GRAPH_REPORT.md` stay synchronized with the new `GroundingKernel`, `reranker.py`, `rag_search_mcp`, `eval_runner.py`, and `local_api.py` nodes.
- **Planning-only turn (now):** No code files were modified, so `graphify-out/` does not require a refresh until Slice 15 is implemented.

---

## 6. Open Design Decisions for User Review

1. **Slice 15–19 Ordering & Scope (`GroundingKernel` + `rag_search_mcp` + `eval_runner` + `local_api`):** This blueprint prioritizes closing every remaining binding contract in `docs/TOOLS_SPEC.md` (`GroundingKernel`, `rag_search_mcp`) and `docs/HARNESS_AND_EVALS.md` (`eval_runner`, Calibration Matrix, `eval_metrics`) before introducing a loopback-only local HTTP bridge (`local_api.py`) for the desktop UI. Confirm this 5-slice order works for you?
2. **Stage-A Vietnamese / Textbook Filename Upgrades & Tauri UI Shell (`desktop-ui/`):** To stay strictly within 5 slices (≤ 3 files each), Stage-A Vietnamese/textbook filename normalization upgrades (`triage_filter.py`) and the Tauri + React 19 `desktop-ui/` scaffold are deferred to post-Slice 19 (Slices 20+). Would you prefer to swap Slice 19 (`local_api.py` + `sdesk serve`) for Stage-A Vietnamese/textbook upgrades + `sdesk eval`, or keep `local_api.py` in Slice 19 and schedule Stage-A / `desktop-ui/` right after?
3. **`rag_search_mcp` Tool Surface:** `docs/TOOLS_SPEC.md` §3 binds `rag_search_mcp` strictly to `hybrid_search` and `fetch_chunk_context` (read-only). Should we keep `rag_search_mcp` strictly to those 2 canonical tools (with `ask` and `sessions` exposed via `sdesk` CLI and `local_api.py`), or do you also want read-only `list_study_sessions` / `get_study_session` tools added to `rag_search_mcp` (which would require updating `docs/TOOLS_SPEC.md` §3 first)?
4. **Default `GroundingKernel` Threshold (`min_threshold_x1000`):** Slice 16 maps calibrated `[0.0, 1.0]` `rerank_score` to `max_rerank_score_x1000` (`0..1000`) with a configurable threshold (spec example in `docs/TOOLS_SPEC.md` §4.2 uses `650`, i.e., `0.65`). Confirm `650` as the default for `LeanGroundingVerifier` (while keeping `DeterministicLexicalReranker` calibrated against `v1_cases.json` in Slice 18 so `false_pass_count == 0`)?
5. **Approval to Begin Slice 15:** Once you approve (or adjust) the blueprint above, implementation will start with **Slice 15 (`formal-spec/GroundingKernel.lean`)** using TDD-first and running `.\scripts\verify.ps1` + `graphify update .` after each slice.
