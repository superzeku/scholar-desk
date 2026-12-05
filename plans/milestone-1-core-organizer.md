# Milestone 1 Plan: Core File Triage, SQLite WAL Undo & Lean 4 File Safety Kernel

**Status:** APPROVED (Slices 1–8; Stage-B `llama-server` follows as Slice 9)  
**Target Milestone:** M1 — Safety Core & Vault Foundation (`docs/ARCHITECTURE.md` §7)  
**Binding Contracts Verified:** `GEMINI.md`, `docs/ARCHITECTURE.md`, `docs/SCHEMAS.md`, `docs/TOOLS_SPEC.md`, `docs/HARNESS_AND_EVALS.md`, `.agents/rules/00-hard-laws.md`, `.agents/rules/python-core.md`, `.agents/rules/lean4-kernel.md`, `.agents/rules/security-and-eval.md`

---

## 1. Applicable Constraints & Invariants

| Constraint | Binding Requirement for Milestone 1 |
|---|---|
| **100% Offline** | Zero cloud LLM SDK imports (`openai`, `anthropic`, `google.genai`, `litellm`), zero network sockets, `stdio`-only MCP transport. |
| **Hardware Budget** | Pure CPU execution in M1 (< 2.0 GB RAM); no GPU/VRAM allocation required yet (keeps < 4.0 GB VRAM ceiling intact). |
| **KV-Cache Prefix Law** | `file_ops_mcp` tool schemas registered once at startup with `sort_keys=True` alphabetical JSON keys; zero dynamic timestamps in any `*system_prompt*` file. |
| **Least-Privilege SQLite** | `PRAGMA journal_mode = WAL;`, `PRAGMA synchronous = NORMAL;`, `PRAGMA foreign_keys = ON;`. Strict `mode=ro` URI helper for RAG/read paths vs. isolated `mode=rwc` transaction layer for `file_ops`. |
| **Unrepresentable `HardDelete`** | No delete tool in `file_ops_mcp`, no delete constructor in Lean 4 `FileSafetyKernel`, and zero `os.remove` / `os.unlink` / `shutil.rmtree` / `.unlink(` calls in `core/src/` or `mcp-servers/`. |
| **Pure Lean 4 Core** | `formal-spec/` uses `Init`/`Std` only — zero `mathlib`, zero `sorry`, zero `axiom`. |
| **Windows 11 PowerShell Only** | Native PowerShell commands only; `.\scripts\verify.ps1` must exit `0` after every slice. |

---

## 2. Classification Across the 5-Layer Agent Stack

1. **Layer 1 — Context & KV-Cache:**
   - Immutable `file_ops_mcp` tool registry with alphabetically sorted JSON parameter keys (`sort_keys=True`) matching `docs/TOOLS_SPEC.md` §2.
   - Deterministic JSON serialization for `TriageProposal` and Lean 4 kernel payloads.
2. **Layer 2 — Hybrid Loop (Stage A & Deterministic Fallback):**
   - **Stage A (`triage_filter.py`):** Deterministic Python filter runs FIRST (`SHA-256` dedup against SQLite `documents` + course-code/extension regex rules) with **0 LLM calls**.
   - **Fallback:** Ambiguous or low-confidence files deterministically emit `op_type = "needs_manual_review"` (Stage-B local `Qwen3-4B` loop is deferred to Milestone 2).
3. **Layer 3 — Fail-Closed Gate:**
   - Strict Pydantic v2 (`ConfigDict(extra="forbid")`) validation on all schemas and MCP inputs.
   - Pure Lean 4 `FileSafetyKernel` subprocess gate (`safety_gate.py`): any `BLOCK` verdict, non-zero exit, timeout, missing binary, or malformed JSON fails closed to `BlockMutation`.
4. **Layer 4 — 4-Ring Harness:**
   - **Ring 1 (Containment):** `VaultJail` (`Path.resolve()` prefix check), SQLite `mode=ro` URI enforcement, unrepresentable `HardDelete`, diff-bound single-use `approval_token`.
   - **Ring 2 (Guides):** Strict conformance to `docs/TOOLS_SPEC.md` §2 & §4.1 examples (no schema drift).
   - **Ring 3 (Sensors):** `.\scripts\verify.ps1` (`arch_guard.py`, `ruff`, `pytest`, `lake build`) + automated fault-injection tests for `arch_guard.py`.
   - **Ring 4 (Permissions):** HITL approval required ONLY for `execute_verified_move`; `inspect_vault_file`, `preview_move_diff`, and `rollback_file_op` never create approval fatigue.
5. **Layer 5 — Behavioral Trace Evals (M1 Foundation):**
   - Trace-level assertion in `test_file_ops_mcp.py` verifying `preview_move_diff` + verified `human_approved == true` token always precede `execute_verified_move` (`approval_before_move_rate == 1.0`).

---

## 3. Atomic Vertical Slices (Max 3 Files per Slice)

Every slice below touches **at most 3 files**, is independently testable, and leaves `.\scripts\verify.ps1` passing with **Exit Code 0**.

### Slice 1 — Python Project Bootstrap & Constrained I/O Schemas (3 files)
- **Files:**
  1. `pyproject.toml` — Project metadata (`scholar-desk`, `sdesk` CLI script target), Python `>=3.11`, `pydantic>=2.0`, `pymupdf>=1.24`, dev deps (`pytest`, `hypothesis`, `ruff`), and `pytest` / `ruff` configuration.
  2. `core/src/scholardesk/schemas.py` — Strict Pydantic v2 (`extra="forbid"`) models: `SafeOpType` (`move | rename | archive`), `TriageOpType` (`move | rename | archive | needs_manual_review`), `DocType`, `TriageProposal`, `FileSafetyInput`, `FileSafetyVerdict`, `MoveDiffPreview`, `ExecuteVerifiedMoveInput`, `FileOpResult`.
  3. `core/tests/test_schemas.py` — Unit + Hypothesis property tests verifying SHA-256 pattern, bounds (`0.0 <= confidence <= 1.0`), `extra="forbid"`, and rejection of `delete` / `hard_delete` op types.
- **Verification:** `pytest core/tests/test_schemas.py -q` and `.\scripts\verify.ps1`.

### Slice 2 — SQLite WAL Schema & Least-Privilege `mode=ro` / `mode=rwc` Split (3 files)
- **Files:**
  1. `core/src/scholardesk/__init__.py` — Package marker & public version export.
  2. `core/src/scholardesk/db.py` — Exact 5-table DDL from `docs/SCHEMAS.md` §2 (`documents`, `file_ops_log`, `study_sessions`, `study_messages`, `eval_metrics`), `init_db()` (`WAL`, `synchronous=NORMAL`, `foreign_keys=ON`), `connect_rw(db_path)` (`mode=rwc`), and `connect_ro(db_path)` (`file:<posix>?mode=ro`, `uri=True`).
  3. `core/tests/test_db_containment.py` — Verifies WAL mode, all 5 tables & indexes, `ON DELETE RESTRICT` FK on `file_ops_log`, `CHECK` constraint rejecting invalid `op_type`, and **Ring-1 negative containment test** proving `INSERT`/`UPDATE`/`DELETE`/DDL on `connect_ro()` raises `sqlite3.OperationalError: attempt to write a readonly database`.
- **Verification:** `pytest core/tests/test_db_containment.py -q` and `.\scripts\verify.ps1`.

### Slice 3 — Pure Lean 4 Core `FileSafetyKernel` & Formal Proofs (3 files)
- **Files:**
  1. `formal-spec/lakefile.toml` — Pure Lean 4 Core package defining executable `file_safety_kernel` (zero `mathlib`).
  2. `formal-spec/FileSafetyKernel.lean` — Inductive `SafeOp` (`move | rename | archive` — `HardDelete` unrepresentable), `SafetyInput`, `Verdict` (`ALLOW | BLOCK`), `evaluate`, proven soundness/fail-closed theorems (zero `sorry`, zero `axiom`), and `stdin`/`stdout` JSON CLI strictly matching `docs/TOOLS_SPEC.md` §4.1.
  3. `core/tests/test_lean_file_safety.py` — Subprocess tests exercising compiled `file_safety_kernel` binary on valid `ALLOW`, every single violated precondition (`BLOCK` + non-empty `reasons`), `"hard_delete"` rejection, and malformed JSON fail-closed behavior.
- **Verification:** `lake build` (in `formal-spec/`), `pytest core/tests/test_lean_file_safety.py -q`, and `.\scripts\verify.ps1`.

### Slice 4 — Vault Path Jail & Fail-Closed Lean 4 Mutation Gate (3 files)
- **Files:**
  1. `core/src/scholardesk/vault.py` — `VaultJail` enforcing `Path.resolve()` containment inside Vault root (rejecting `..`, absolute paths, Windows drive-letter escapes, UNC paths, and symlink escapes with `VAULT_JAIL_VIOLATION`), plus `compute_sha256()` and bounded preview reader via `pymupdf` (`fitz`) for accurate academic LaTeX/Vietnamese PDF text extraction and `page_count` (max 4,000 chars, default 2,000; UTF-8 fallback for plain text).
  2. `core/src/scholardesk/safety_gate.py` — Layer-3 `MutationGate` wrapping the `file_safety_kernel` executable with strict subprocess timeout; any timeout, non-zero exit, missing binary, invalid JSON, or `BLOCK` verdict returns `BlockMutation`.
  3. `core/tests/test_vault_and_gate.py` — **Ring-1 negative containment tests** (`../../Windows/System32/cmd.exe`, drive-letter/UNC escape, symlink escape, destination collision) and fail-closed gate tests (simulated timeout, missing binary, corrupted stdout).
- **Verification:** `pytest core/tests/test_vault_and_gate.py -q` and `.\scripts\verify.ps1`.

### Slice 5 — Ring-4 Diff-Bound Approval Tokens & Atomic Rollback Engine (3 files)
- **Files:**
  1. `core/src/scholardesk/approval.py` — Single-use, diff-bound `ApprovalTokenStore` issuing `hitl_<hex>` tokens (>= 16 chars) cryptographically bound to `(file_sha256, src_rel_path, dst_rel_path, op_type)` and atomically consuming them on verification.
  2. `core/src/scholardesk/file_ops.py` — Core `inspect_vault_file`, `preview_move_diff`, `execute_verified_move`, and `rollback_file_op` implementation: upserts `documents` record if needed, commits `PENDING` row to `file_ops_log` BEFORE filesystem move, checks `MutationGate == ALLOW` and verified Ring-4 token, moves via `shutil.move` (zero destructive calls), updates `file_ops_log` to `COMMITTED` and updates `documents.vault_rel_path` / `is_archived`; `rollback_file_op` restores original path and inserts a `rollback` audit row.
  3. `core/tests/test_file_ops_rollback.py` — Happy-path move/rename/archive + rollback roundtrip, simulated move exception -> `FAILED`/`ROLLED_BACK` recovery, and **Ring-1 / Ring-4 negative tests** (forged token, replayed token, tampered destination with valid token, existing destination collision, unknown `op_id`).
- **Verification:** `pytest core/tests/test_file_ops_rollback.py -q` and `.\scripts\verify.ps1`.

### Slice 6 — Layer-2a Deterministic Stage-A Triage Filter (2 files)
- **Files:**
  1. `core/src/scholardesk/triage_filter.py` — Zero-LLM deterministic classifier: computes `SHA-256`, detects exact duplicates against SQLite `documents` (proposing `archive` to `_archive/duplicates/` or `needs_manual_review`), and matches deterministic course-code / document-type filename patterns (e.g., `CS201_Lecture03*.pdf`, `Syllabus_*.pdf`, `HW01_*.pdf`) into canonical `<SUBJECT>/<doc_type>s/<filename>` targets; ambiguous files fall back cleanly to `op_type = "needs_manual_review"`.
  2. `core/tests/test_triage_filter.py` — Unit + Hypothesis tests for exact SHA-256 deduplication, deterministic course/type routing, ambiguous-file fallback (`needs_manual_review`), and assertion of `0` LLM invocations.
- **Verification:** `pytest core/tests/test_triage_filter.py -q` and `.\scripts\verify.ps1`.

### Slice 7 — `file_ops_mcp` (`stdio` JSON-RPC 2.0 Server) & Trace Verification (2 files)
- **Files:**
  1. `mcp-servers/file_ops_mcp/server.py` — Offline `stdio` JSON-RPC 2.0 server exposing ONLY `inspect_vault_file`, `preview_move_diff`, `execute_verified_move`, and `rollback_file_op` with immutable tool registration and `sort_keys=True` alphabetical JSON schemas matching `docs/TOOLS_SPEC.md` §2.
  2. `core/tests/test_file_ops_mcp.py` — End-to-end `stdio` JSON-RPC tests covering all Good Examples in `docs/TOOLS_SPEC.md` §2.1–2.4, schema key-sorting invariance, **Ring-1 containment over MCP** (`VAULT_JAIL_VIOLATION`, `APPROVAL_TOKEN_INVALID`), and **Layer-5 trace assertion** (`approval_before_move_rate == 1.0`).
- **Verification:** `pytest core/tests/test_file_ops_mcp.py -q` and `.\scripts\verify.ps1`.

### Slice 8 — `sdesk` CLI (M1 Subcommands) & Ring-3 Sensor Fault-Injection Suite (2 files)
- **Files:**
  1. `core/src/scholardesk/cli.py` — `sdesk` CLI entrypoints for Milestone 1 (`sdesk init`, `sdesk inspect <rel_path>`, `sdesk organize <rel_path>` running as a **single interactive process**: scan -> print Before/After diff -> prompt `[y/N]` -> issue in-memory Ring-4 token -> execute, plus `sdesk rollback <op_id>`).
  2. `core/tests/test_cli_and_sensors.py` — CLI integration tests + **Ring-3 Sensor Fault-Injection tests** verifying `scripts/arch_guard.py` catches injected violations (`import openai`, `os.remove(...)`, `sorry` in `.lean`, `datetime.now()` in `*system_prompt*.py`) in an isolated temp workspace and exits non-zero with exact `file:line`.
- **Verification:** `pytest core/tests/test_cli_and_sensors.py -q` and `.\scripts\verify.ps1`.

### Follow-Up (Post-Slice 8) — Slice 9: Stage-B Local `llama-server` (`Qwen3-4B` + GBNF + Idle Unload)
- After Slice 8 passes, **Slice 9** will add Stage-B bounded agent triage via local `llama-server` (`Qwen3-4B` `Q6_K`, `-fa`, `-ctk q8_0 -ctv q8_0`, GBNF constrained JSON, max 3 cycles, 5-minute Idle Unload, < 4.0 GB VRAM) for ambiguous files that Stage-A cannot classify deterministically.

---

## 4. Edge Cases, Fail-Closed Behaviors & 4-Ring Test Matrix

### Key Edge Cases
1. **Path Traversal & Windows Path Quirks:** `../` segments, mixed `/` and `\` separators, absolute paths (`C:\Windows\...`), drive-relative paths (`D:foo`), UNC paths (`\\server\share`), and symlinks/junctions inside Vault pointing outside Vault -> MUST fail with `VAULT_JAIL_VIOLATION`.
2. **Destination Overwrite Attempt:** Moving onto an existing file (even with different case on Windows NTFS case-insensitive paths) -> MUST set `collision: true`, `lean_verdict: "BLOCK"`, and refuse execution.
3. **FK Integrity on `file_ops_log`:** `file_ops_log.file_sha256` references `documents(file_sha256) ON DELETE RESTRICT`. Unindexed inbox files must be registered in `documents` before inserting the `PENDING` row, and `documents.vault_rel_path` must be updated atomically on `COMMITTED` and restored on `ROLLED_BACK`.
4. **Partial Failure Mid-Move:** If `shutil.move` raises `OSError` (e.g., file locked by PDF reader on Windows), `file_ops_log` transitions `PENDING -> FAILED` with `error_detail`, leaving the source file untouched and rollback state consistent.
5. **Lean 4 Binary Crash / Timeout / Malformed JSON:** `MutationGate` MUST fail closed (`BlockMutation`) — never fall back to "allow".
6. **Token Replay / Tampering:** Reusing a consumed `approval_token` or modifying `dst_rel_path` / `op_type` after `preview_move_diff` -> MUST return `APPROVAL_TOKEN_INVALID` and `status: "BLOCKED"`.
7. **Archive Semantics (`op_type == "archive"`):** Moves target under `_archive/` inside the Vault and sets `documents.is_archived = 1`; never deletes from disk.

### Mandatory 4-Ring Test Summary
- **Ring 1 (Containment — Negative `pytest` Tests):**
  - `test_db_containment.py`: `INSERT`/`UPDATE`/`DELETE`/DDL via `connect_ro()` fails at SQLite driver level.
  - `test_vault_and_gate.py`: Path traversal, drive/UNC escape, symlink escape, destination collision, Lean binary timeout/crash.
  - `test_file_ops_rollback.py` & `test_file_ops_mcp.py`: Forged/replayed/tampered `approval_token`, `HardDelete` rejection at Pydantic + Lean 4 + SQLite `CHECK` layers.
- **Ring 2 (Guides):**
  - No schema/tool deviations from `docs/TOOLS_SPEC.md` §2 & §4.1; if any contract gap surfaces during implementation, stop and update `docs/TOOLS_SPEC.md` first.
- **Ring 3 (Sensors):**
  - `.\scripts\verify.ps1` (`arch_guard.py`, `ruff check .`, `pytest -q`, `lake build`) run after every slice.
  - `test_cli_and_sensors.py`: Automated fault-injection tests proving `arch_guard.py` exits `1` on cloud SDK imports, destructive deletes, Lean `sorry`/`axiom`, and dynamic timestamps in `*system_prompt*`.
- **Ring 4 (Permissions):**
  - `test_file_ops_rollback.py` & `test_file_ops_mcp.py`: Verify `execute_verified_move` strictly requires an unconsumed, diff-bound `approval_token` with `human_approved == true` (`approval_before_move_rate == 1.0`), while read-only tools never require approval.

---

## 5. Complete File Inventory (20 files across 8 slices)

- **Config:** `pyproject.toml`
- **Python Core (`core/src/scholardesk/`):** `__init__.py`, `schemas.py`, `db.py`, `vault.py`, `safety_gate.py`, `approval.py`, `file_ops.py`, `triage_filter.py`, `cli.py`
- **Formal Spec (`formal-spec/`):** `lakefile.toml`, `FileSafetyKernel.lean`
- **MCP Server (`mcp-servers/file_ops_mcp/`):** `server.py`
- **Tests (`core/tests/`):** `test_schemas.py`, `test_db_containment.py`, `test_lean_file_safety.py`, `test_vault_and_gate.py`, `test_file_ops_rollback.py`, `test_triage_filter.py`, `test_file_ops_mcp.py`, `test_cli_and_sensors.py`

---

## 6. Approved Design Decisions

1. **Lean 4 Toolchain (`elan`/`lake`):** Not installed yet; user will install before Slice 3. Implement Slices 1–2 first.
2. **Approval Token Persistence Scope:** Keep `ApprovalTokenStore` **in-memory per process** (strictly within the 5 binding SQLite tables in `docs/SCHEMAS.md`). The M1 CLI organize flow runs as a **single interactive process** (`scan -> Before/After diff -> prompt [y/N] -> issue in-memory token -> execute`).
3. **PDF Preview Dependency:** Use **`pymupdf`** (`fitz`) for `inspect_vault_file` to handle academic LaTeX slides and Vietnamese diacritics reliably.
