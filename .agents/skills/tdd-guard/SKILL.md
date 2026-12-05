---
name: tdd-guard
description: Enforce test-first development for ScholarDesk using pytest and Hypothesis, including Ring-1 negative containment tests and behavioral trace assertions, followed by minimal implementation and .\scripts\verify.ps1 until 100% pass.
---
# ScholarDesk TDD Guard

Use this skill whenever implementing or modifying Python modules in `core/src/` or `mcp-servers/`.

## Mandatory Test-First Workflow

1. **Pre-Flight Check:**
   - Confirm relevant contracts in `docs/ARCHITECTURE.md`, `docs/SCHEMAS.md`, `docs/TOOLS_SPEC.md`, and `docs/HARNESS_AND_EVALS.md`.
   - Output the 3-line Pre-Flight Compliance Gate required by `.agents/rules/00-hard-laws.md`.

2. **Write Failing Tests FIRST (`pytest` + `Hypothesis`):**
   - Place tests in `core/tests/` (mirroring module structure).
   - Include property-based tests (`hypothesis`) for path normalization, SHA-256 deduplication, JSON schema validation, and fail-closed gates.
   - **Mandatory Ring-1 Negative Containment Tests:** For any filesystem, DB, or approval boundary, write negative tests proving forbidden actions (path traversal `../../`, SQLite write on RAG `mode=ro` connection, overwrite collision, invalid `approval_token`) fail at the OS/DB/code level.
   - **Mandatory Behavioral Trace Assertions:** For agent loop changes, assert tool-call order (`hybrid_search` before `GroundedAnswer`; `preview_move_diff` + `human_approved` before `execute_verified_move`).
   - Run `pytest -q` and confirm the new tests fail for the expected reason before writing implementation code.

3. **Implement Minimal Passing Code:**
   - Write the smallest clean, strictly typed Python 3.11+ implementation that satisfies the tests and binding contracts.
   - Respect deterministic-first filtering (0 LLM calls for known cases) and KV-cache prefix ordering.

4. **Verify Until 100% Pass:**
   - Run `.\scripts\verify.ps1` in PowerShell.
   - Fix any `arch_guard.py`, `ruff`, `pytest`, or `lake build` failure until `.\scripts\verify.ps1` exits with **Exit Code 0**.
