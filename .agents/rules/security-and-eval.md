---
trigger: model_decision
description: Apply when implementing or reviewing RAG retrieval, LanceDB queries, grounding gates, citations, security boundaries, containment tests, or behavioral trace evaluations.
---
# Security, Grounding & Behavioral Eval Rules

## 1. Mandatory Subject Isolation in LanceDB
- Every query against LanceDB `document_chunks` MUST include a non-empty `subject` pre-filter (`WHERE subject = '...'`).
- Reject empty or missing `subject` at the schema/tool boundary (`SUBJECT_FILTER_REQUIRED`).
- NEVER mix chunks across subjects in a single study session.

## 2. Fail-Closed Grounding Gate & Citations
- Before emitting any `GroundedAnswer`, verify:
  1. `hybrid_search` executed in the current turn with the session's `subject`,
  2. Every factual claim has an inline `[filename - Page X]` citation,
  3. Every cited `chunk_id` is a strict subset of chunks retrieved in the current turn,
  4. Reranker score and confidence meet calibrated thresholds and Lean 4 `GroundingKernel` returns `GROUNDED`.
- On ANY failure or missing evidence, fail closed with `status = "REFUSED"` and a clear `refusal_reason`.

## 3. Ring-1 Negative Containment Testing
- Security boundaries (Vault path jail, SQLite `mode=ro`, unrepresentable `HardDelete`, approval token verification) MUST be verified with negative `pytest` tests proving failure at the OS/DB/code layer, never via LLM refusal text.

## 4. Behavioral Trace Evals & Per-Behavior Logging
- Evaluate full execution traces (e.g., `hybrid_search` before `GroundedAnswer`; `preview_move_diff` + `human_approved` before `execute_verified_move`), NOT final text alone.
- Always compute and display the **per-behavior breakdown table** (`citation_rate`, `search_before_answer_rate`, `refusal_accuracy`, `approval_before_move_rate`, `json_accuracy`, `avg_latency_ms`, `tokens_per_sec`, `peak_vram_mb`) and persist results to SQLite `eval_metrics`.
- Maintain the Human vs. Automated Gate Calibration Matrix until `false_pass_count` approaches `0`.
