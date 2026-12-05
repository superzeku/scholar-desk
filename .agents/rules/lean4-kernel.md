---
trigger: glob
globs: "**/*.lean, **/lakefile.lean, **/lakefile.toml"
---
# Lean 4 Formal Safety Kernel Rules

## 1. Pure Lean 4 Core Only
- `formal-spec/` MUST depend ONLY on Pure Lean 4 Core (`Init` / `Std` bundled with Lean 4).
- NEVER add `mathlib` to `lakefile.lean` or `lakefile.toml`.
- Keep build times fast and deterministic on Windows 11 with < 2.0 GB CPU RAM.

## 2. Zero Escape Hatches
- NEVER use `sorry` or `axiom` anywhere in `formal-spec/**/*.lean`.
- Every safety theorem MUST be completely proven (e.g., via `decide`, `simp`, `cases`, `omega`, or structural induction).

## 3. Unrepresentable `HardDelete`
- In `FileSafetyKernel`, the operation inductive type MUST ONLY define safe reversible constructors (`move | rename | archive`).
- `HardDelete` MUST NOT exist as a constructor, string branch, or fallback case.

## 4. Fail-Closed Contracts & Verification
- Both `FileSafetyKernel` and `GroundingKernel` MUST conform strictly to the `stdin`/`stdout` JSON contracts in `docs/TOOLS_SPEC.md`.
- Any malformed JSON input or unsatisfied precondition MUST evaluate to `BLOCK` / `REFUSED` (fail-closed).
- Verify every edit by running `lake build` inside `formal-spec/` and confirming Exit Code 0 via `.\scripts\verify.ps1`.
