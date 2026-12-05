---
name: spec-planner
description: Spec-driven feature planner for ScholarDesk. Reads GEMINI.md and all docs/*.md, classifies the task across the 5-Layer Agent Stack, breaks work into atomic vertical slices (<= 3 files per slice) with edge cases and 4-Ring tests, writes plans/<feature-slug>.md, and stops for user approval.
---
# ScholarDesk Spec Planner

Use this skill before implementing any non-trivial feature or architectural change in ScholarDesk.

## Mandatory Procedure

1. **Read Binding Contracts First:**
   - Read `GEMINI.md`
   - Read all files in `docs/` (`docs/ARCHITECTURE.md`, `docs/SCHEMAS.md`, `docs/TOOLS_SPEC.md`, `docs/HARNESS_AND_EVALS.md`).
   - Identify every constraint that applies (Hardware/VRAM/RAM budgets, Offline law, KV-Cache prefix law, SQLite `mode=ro` vs `mode=rwc`, No `HardDelete`, Pure Lean 4 Core).

2. **Classify Task by the 5-Layer Agent Stack:**
   Explicitly map the feature onto the 5 layers in build order:
   - **Layer 1 (Context & KV-Cache):** Prompt segments, sorted tool schemas, pointer-preserving compaction.
   - **Layer 2 (Hybrid Loop):** Deterministic Python filter first -> bounded loop (max 3 cycles) -> fixed fallback.
   - **Layer 3 (Fail-Closed Gate):** Pydantic + Lean 4 verifier + `RefuseToAnswer` / `BlockMutation` gate.
   - **Layer 4 (4-Ring Harness):** Containment, Guides, Sensors, Permissions.
   - **Layer 5 (Behavioral Trace Evals):** Trace assertions, per-behavior breakdown, calibration impact.

3. **Decompose into Atomic Vertical Slices:**
   - Break the implementation into ordered vertical slices where **each slice touches at most 3 files**.
   - Every slice MUST be independently testable and leave `.\scripts\verify.ps1` passing with Exit Code 0.

4. **Enumerate Edge Cases & Ring Tests:**
   - List failure modes, boundary inputs, and fail-closed behaviors.
   - Specify exact Ring tests required:
     - Ring 1 negative containment tests (OS/DB/code-level failures),
     - Ring 2 guide/example updates (if tools/schemas change),
     - Ring 3 sensor verification (`.\scripts\verify.ps1`),
     - Ring 4 HITL diff/token checks (if mutating).

5. **Write Plan & STOP for User Approval:**
   - Save the complete plan to `plans/<feature-slug>.md`.
   - Include a clear summary of slices, file list, and open design questions.
   - **STOP** and wait for explicit user approval before editing any application source code.
