---
trigger: always_on
---
# Workspace Autonomy & Safety Guardrails

These rules enforce strict workspace boundaries, zero-deletion safety, and smooth autonomous execution for ScholarDesk.

## 1. Workspace Boundary (Hard Rule)
- **Allowed write scope:** ONLY inside `D:\Code\AI\scholar-desk` (`core/`, `desktop-ui/`, `scripts/`, `docs/`, `tests/`, `.agent/`).
- **Read-only external scope:** `D:\StudyVault\vault` and `D:\StudyVault\vault\inbox` are **STRICTLY READ-ONLY** for E2E verification.
  - NEVER move, rename, modify, create, or delete any file or folder there.
  - NEVER invoke `/triage/execute` (Commit) against real user vault paths.
- **Forbidden paths:** NEVER modify or delete anything outside `D:\Code\AI\scholar-desk`.

## 2. Zero-Deletion Policy (Hard Rule)
- NEVER run destructive filesystem commands (`Remove-Item`, `rm`, `del`, `rmdir`, `erase`, `Format-Volume`, or `shutil.rmtree` outside `%TEMP%` test fixtures).
- NEVER run destructive Git commands (`git reset --hard`, `git clean -fd`, `git checkout -- .`, `git push --force`).

## 3. Autonomous Execution (Do NOT Pause Repeatedly)
Proceed directly without pausing repeatedly until all verification gates pass for:
- Editing code and tests in `core/` and `desktop-ui/`.
- Running `pytest`, `ruff`, `npx tsc --noEmit`, `npm run build`, `cargo test`, `cargo check`, `.\scripts\verify.ps1`, `.\scripts\build_desktop.ps1`, `graphify update .`, `git status`, and `git diff`.
- Running read-only E2E checks on `127.0.0.1`.

## 4. Mandatory Confirmation Required
Always pause and ask the user BEFORE:
- Modifying `formal-spec/`.
- Installing new external packages (`pip install`, `npm install`, `cargo add`).
- Deleting any tracked file in the repository.
- Running `git push`.

## 5. Mandatory Bugfix TDD, Typecheck/Lint & UI Visual Verification
For ALL current and future bugfixes, feature updates, and UI changes:
1. **Test-First Bugfix (Red -> Green -> Regression):** Before fixing any bug or behavior defect, FIRST write a failing automated test reproducing the exact bug and run it to PROVE it fails (Red). Only THEN implement the fix in production code. Afterward, re-run the new test plus the existing test suite to PROVE the bug is gone with zero regressions (Green).
2. **Immediate Typecheck & Lint:** Immediately after coding, run typechecking and linting (`ruff check` for Python, `npx tsc --noEmit` for TypeScript, `cargo check` for Rust) and fix all issues before proceeding.
3. **Visual UI Self-Check via Screenshots:** Whenever modifying UI/UX, styling, icons, or window chrome, capture and visually inspect screenshots of the rendered app/UI (e.g., via headless browser / desktop window capture saved only in `%TEMP%` or untracked scratch and cleaned up before finishing) to verify alignment, contrast, borders, and theme consistency with your own eyes before declaring done.
