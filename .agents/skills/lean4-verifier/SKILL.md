---
name: lean4-verifier
description: Author, prove, and verify Pure Lean 4 Core safety kernels (FileSafetyKernel and GroundingKernel) in formal-spec/ without mathlib, sorry, or axiom, iterating lake build up to 5 loops until Exit Code 0.
---
# ScholarDesk Lean 4 Kernel Verifier

Use this skill when creating or updating formal verification kernels inside `formal-spec/`.

## Non-Negotiable Constraints

- **Pure Lean 4 Core ONLY:** NEVER add `mathlib` to `formal-spec/lakefile.lean` or `formal-spec/lakefile.toml`.
- **Zero Escape Hatches:** NEVER write `sorry` or `axiom` in any `.lean` file.
- **Unrepresentable `HardDelete`:** `FileSafetyKernel` operation types MUST only represent reversible operations (`move | rename | archive`).
- **Contract Compliance:** Match the exact `stdin`/`stdout` JSON contracts defined in `docs/TOOLS_SPEC.md` Section 4.

## Iterative Verification Loop (Max 5 Cycles)

1. **Inspect Contract:** Read `docs/TOOLS_SPEC.md` and existing files under `formal-spec/`.
2. **Author / Refine Kernel & Proofs:**
   - Implement pure data types, fail-closed decision functions, JSON parser/serializer, and formal soundness theorems (`ALLOW` implies all safety invariants hold; `GROUNDED` implies search executed, subject matched, non-empty subset citations, and score >= threshold).
3. **Build & Verify (Windows PowerShell):**
   - Run `lake build` inside `formal-spec/`.
   - If `lake build` fails, read exact compiler diagnostics, refine proofs/types, and retry — **maximum 5 self-correction loops**.
   - If still failing after 5 loops, STOP and report the blocking proof obligation to the user.
4. **Run Master Gate:**
   - Run `.\scripts\verify.ps1` from repository root and confirm Exit Code 0 (`arch_guard.py` confirms zero `mathlib`/`sorry`/`axiom` and `lake build` passes).
