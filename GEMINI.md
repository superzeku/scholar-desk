# ScholarDesk Constitution (`scholar-desk` / CLI: `sdesk`)

ScholarDesk is a 100% offline, local-first AI Agent combining Safe Academic File Organization and a Grounded Study Companion on Windows 11.

## 1. Binding Contracts

All specification documents under `docs/` are **BINDING CONTRACTS**. Before modifying code, schemas, prompts, or tools, you MUST verify compliance with:
- `docs/ARCHITECTURE.md` — System boundaries, hardware budgets, Context/Loop/Gate laws.
- `docs/SCHEMAS.md` — SQLite WAL DDL, Least-Privilege DB access, LanceDB schema, constrained JSON contracts.
- `docs/TOOLS_SPEC.md` — `stdio` MCP contracts, sorted JSON keys, tool examples, Lean 4 kernel JSON contracts.
- `docs/HARNESS_AND_EVALS.md` — 4-Ring Harness, Ring Test Protocol, Behavioral Trace Evals, Calibration Matrix.
- `.agents/rules/00-hard-laws.md` — Mandatory pre-flight & exit gate for all edits and mutating terminal commands.

If a task conflicts with a binding contract, STOP and surface the conflict to the user before editing.

## 2. 5-Layer Agent Stack (Mandatory Build Order)

Every agent feature MUST be designed, implemented, and verified in strict layer order:
1. **Layer 1 — Context & KV-Cache:** Static prefix -> fixed sorted tool schemas -> append-only history -> retrieved outputs -> tail goal. NEVER inject timestamps into prefixes or mutate tools mid-session.
2. **Layer 2 — Hybrid Loop:** Deterministic Python filter FIRST (0 LLM calls for known cases) -> bounded agent loop (max 3 cycles with external Pydantic + Lean 4 checker) -> deterministic fallback (`NeedsManualReview`).
3. **Layer 3 — Fail-Closed Gate:** Every output MUST pass threshold, citation, and safety verification or fail closed (`RefuseToAnswer` / `BlockMutation`).
4. **Layer 4 — 4-Ring Harness:** Containment (Ring 1), Guides (Ring 2), Sensors (Ring 3), Permissions (Ring 4). An untested ring is an assumption.
5. **Layer 5 — Behavioral Trace Evals:** Assert tool-call sequences and per-behavior metrics, never aggregate text scores alone.

## 3. Non-Negotiable Hardware & Runtime Laws

- **Target Host:** Windows 11 (PowerShell), Intel Core i7-13620H, 16GB DDR5 RAM, NVIDIA RTX 5060 Laptop (8GB GDDR7 VRAM, 45W TDP).
- **GPU Budget (< 4.0 GB VRAM):** Local `llama-server` running `Qwen3-4B` (`Q6_K`, ~3.3 GB VRAM), Flash Attention (`-fa`), 8-bit KV cache (`-ctk q8_0 -ctv q8_0`), constrained JSON (GBNF/Pydantic), and mandatory **Idle Unload** after 5 minutes.
- **CPU Budget (< 2.0 GB RAM):** `Qwen3-Embedding-0.6B` (ONNX Runtime, AVX-VNNI) + `FlashRank` reranker, embedded SQLite (WAL mode), LanceDB, and Pure Lean 4 Core verifier.

## 4. Hard Prohibitions

- **NEVER** use Docker Desktop during local development.
- **NEVER** import or call cloud LLM SDKs (`openai`, `anthropic`, `google.genai`, `litellm`) or emit telemetry.
- **NEVER** introduce `HardDelete` or destructive filesystem calls (`os.remove`, `os.unlink`, `shutil.rmtree`, `.unlink(`) in `core/src/` or `mcp-servers/`.
- **NEVER** depend on `mathlib` or write `sorry` / `axiom` in `formal-spec/`.
- **NEVER** run Unix-only shell commands (`touch`, `rm -rf`, `export`, `chmod`); use native PowerShell only.

## 5. Mandatory Definition of Done

A task is **NOT DONE** until `.\scripts\verify.ps1` exits with **Exit Code 0**.
If `.\scripts\verify.ps1` fails, STOP, diagnose the failing gate, and fix the root cause before reporting completion.

## 6. Research Before Implementing (Unfamiliar Features)
- Với những tính năng chưa quen thuộc, đừng vội viết code từ đầu.
- Trước khi triển khai, hãy tìm kiếm các dự án mã nguồn mở uy tín trên GitHub, so sánh các cách tiếp cận/kiến trúc khác nhau (ưu nhược điểm, trade-offs, edge cases) rồi mới chốt thiết kế và bắt đầu viết code.
