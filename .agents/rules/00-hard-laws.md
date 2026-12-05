---
trigger: always_on
---
# ScholarDesk Hard Laws (Non-Negotiable)

## Law 1 — Mandatory Rule & Spec Check (No Read, No Act)
Before ANY file edit, file creation, config change, or mutating terminal command, you MUST verify you have actually read the relevant rule in `.agents/rules/` and spec section in `docs/` during the current session (NEVER rely on memory).

## Law 2 — 4-Line Pre-Flight Compliance Gate
Before executing ANY action above, print this exact 4-line block:
```text
[Rules Checked]: <exact rule filenames applied, e.g., 00-hard-laws.md, python-core.md>
[Spec Ref]: <exact file + section/table read, e.g., docs/SCHEMAS.md -> file_ops_log>
[Constraint Check]: Offline=PASS | VRAM<4GB=PASS | KV-Cache=PASS | No-HardDelete=PASS | PowerShell-only=PASS
[Verification Command]: .\scripts\verify.ps1 (plus specific test command)
```
If any check conflicts with the user request, STOP immediately and ask before acting.

## Law 3 — Mandatory Exit Gate
You are FORBIDDEN from reporting task completion until `.\scripts\verify.ps1` runs and exits with **Exit Code 0**.

## Platform, 4-Ring Harness & Hard Prohibitions
- **Windows PowerShell Only:** NEVER run Unix-only commands (`touch`, `rm -rf`, `export`, `chmod`); use native PowerShell cmdlets only.
- **4-Ring Harness:** Containment (Vault jail, SQLite `mode=ro` for RAG, unrepresentable `HardDelete`), Guides (`GEMINI.md`, `docs/*.md`), Sensors (`.\scripts\verify.ps1`), Permissions (HITL ONLY for `execute_verified_move`).
- **Hard Prohibitions:** NEVER use Docker Desktop for local dev, NEVER import cloud LLM SDKs (`openai`, `anthropic`, `google.genai`, `litellm`), NEVER call `os.remove`/`os.unlink`/`shutil.rmtree`/`.unlink(` in `core/src/` or `mcp-servers/`, and NEVER use `mathlib`/`sorry`/`axiom` in `formal-spec/`.
