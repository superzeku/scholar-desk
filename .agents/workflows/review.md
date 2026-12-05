---
description: Run .\scripts\verify.ps1 and audit the current git diff against ScholarDesk's 5-Layer Agent Stack, 4-Ring Harness, and non-negotiable hardware/offline laws.
---
# /review — Full 5-Layer & 4-Ring Audit

Perform a strict architectural and safety review of the current workspace changes:

1. **Run Mandatory Ring-3 Sensor Gate:**
   - Execute `.\scripts\verify.ps1` in PowerShell. If it exits non-zero, flag immediately as a blocking failure.
2. **Inspect Diff:**
   - Run `git status` and `git diff` (staged and unstaged) to inspect all modified and new files.
3. **Audit Against the 5-Layer Agent Stack:**
   - **Layer 1 (Context & KV-Cache):** Static system prompt (no timestamps), sorted fixed tool schemas, append-only history, pointer-preserving compaction.
   - **Layer 2 (Hybrid Loop):** Deterministic Python filter runs before LLM; bounded loop <= 3 cycles; fixed fallback (`NeedsManualReview` / `RefuseToAnswer`).
   - **Layer 3 (Fail-Closed Gate):** Pydantic v2 + Lean 4 verification before emission; fail-closed on errors/missing evidence.
   - **Layer 4 (4-Ring Harness):**
     - *Ring 1 (Containment):* Vault path jail, SQLite `mode=ro` for RAG, zero `HardDelete`, offline-only.
     - *Ring 2 (Guides):* `docs/*.md` and `TOOLS_SPEC.md` examples stay in sync with code.
     - *Ring 3 (Sensors):* `verify.ps1` passes cleanly with zero suppressed warnings.
     - *Ring 4 (Permissions):* Only `execute_verified_move` prompts human approval with Before/After diff.
   - **Layer 5 (Behavioral Trace Evals):** New bugs have regression trace tests; per-behavior breakdown logged; `false_pass_count -> 0`.
4. **Report Findings:**
   - Output a concise structured report grouped by `[BLOCKING]`, `[WARNING]`, and `[PASS]` with exact `file:line` references.
