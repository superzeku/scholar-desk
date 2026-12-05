---
description: Plan a ScholarDesk feature using the spec-planner skill (5-Layer Stack classification, <= 3-file atomic slices, Ring tests, saved to plans/<feature-slug>.md, STOP for approval).
---
# /plan — Spec-Driven Feature Planning

Invoke the `spec-planner` skill (`.agents/skills/spec-planner/SKILL.md`) for the requested feature or change:

1. Read `GEMINI.md` and all binding contracts under `docs/` (`ARCHITECTURE.md`, `SCHEMAS.md`, `TOOLS_SPEC.md`, `HARNESS_AND_EVALS.md`).
2. Classify the work across the **5-Layer Agent Stack** (Context -> Loop -> Gate -> Harness -> Evals).
3. Break the work into atomic vertical slices (**<= 3 files per slice**), each independently verifiable via `.\scripts\verify.ps1`.
4. List edge cases, fail-closed behaviors, and mandatory **4-Ring Harness** tests (especially Ring-1 negative containment tests and Layer-5 trace assertions).
5. Write the plan to `plans/<feature-slug>.md`.
6. **STOP** and ask the user for approval before writing any code.
