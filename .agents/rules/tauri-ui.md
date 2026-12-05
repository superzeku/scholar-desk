---
trigger: glob
globs: "**/*.ts, **/*.tsx, **/*.rs"
---
# Tauri + React 19 Thin UI Rules

## 1. Thin UI Shell Architecture
- `desktop-ui/` uses **React 19** with **strict TypeScript** (`strict: true`, no `any`) and a minimal Rust/Tauri bridge.
- Keep ALL business logic, RAG retrieval, LLM orchestration, SQLite mutations, and safety verification inside `core/src/`, `mcp-servers/`, and `formal-spec/`.
- The UI MUST NEVER mutate vault files directly or bypass `file_ops_mcp` / Lean 4 verification.

## 2. Ring-4 Human-in-the-Loop Approval UX
- ONLY `execute_verified_move` triggers a Ring-4 approval prompt; read-only operations MUST NOT prompt.
- Every Ring-4 approval modal/card MUST clearly display:
  - Explicit **Before / After** vault-relative path diff (`src_rel_path` -> `dst_rel_path`),
  - Operation type (`move` | `rename` | `archive`), `file_sha256` prefix, and Lean 4 `ALLOW` badge,
  - Explicit Confirm (emitting single-use `approval_token`) and Cancel actions.

## 3. Grounded Study Companion UX
- Render inline citations (`[filename - Page X]`) as clickable references tied to `chunk_id` and `page_number`.
- Clearly distinguish `GROUNDED` answers from fail-closed `REFUSED` responses (displaying `refusal_reason`).
- Zero external network requests, CDN scripts, or telemetry beacons; bundle all assets locally for 100% offline execution.
