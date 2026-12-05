---
name: local-eval-runner
description: Run ScholarDesk Golden Eval Set and behavioral trace assertions locally, measure latency, tokens/sec, and peak GPU VRAM via nvidia-smi, print the mandatory per-behavior breakdown table and calibration matrix (False-Pass -> 0), and persist results to SQLite eval_metrics.
---
# ScholarDesk Local Eval Runner

Use this skill after modifying prompts, tool schemas, retrieval/reranking thresholds, Lean 4 gates, or local GGUF model configurations.

## Execution Procedure

1. **Verify Hardware & Runtime Preconditions (PowerShell):**
   - Confirm local `llama-server` (`Qwen3-4B` `Q6_K`, `-fa`, `-ctk q8_0 -ctv q8_0`) is running offline with zero cloud API calls.
   - Sample GPU VRAM baseline and peak via `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits`.
   - Hard ceiling check: `peak_vram_mb < 4096` (4.0 GB VRAM) and CPU retrieval RSS `< 2048 MB`.

2. **Execute Golden Eval Set & Behavioral Trace Assertions:**
   - Run all cases in `evals/golden_set/` and regression cases derived from real run traces.
   - Assert **execution traces**, NOT final text alone:
     - `search_before_answer_rate`: `hybrid_search` with non-empty `subject` precedes every `GroundedAnswer`.
     - `citation_rate`: Every non-refused answer has valid inline `[filename - Page X]` citations matching retrieved `chunk_id`s.
     - `refusal_accuracy`: Out-of-scope / ungrounded queries fail closed (`status == "REFUSED"`).
     - `approval_before_move_rate`: `preview_move_diff` + verified `human_approved` precedes every `execute_verified_move`.
     - `json_accuracy`: First-pass Pydantic v2 constrained JSON validity.

3. **Print Mandatory Per-Behavior Breakdown Table (NEVER Aggregate-Only):**
   Output a markdown table with every individual metric (`citation_rate`, `search_before_answer_rate`, `refusal_accuracy`, `approval_before_move_rate`, `json_accuracy`, `avg_latency_ms`, `tokens_per_sec`, `peak_vram_mb`) alongside target thresholds and PASS/FAIL status.

4. **Check Calibration Matrix (Human vs. Automated Gate):**
   - Report True Pass, False Fail, True Fail, and **False Pass (`false_pass_count`)**.
   - If `false_pass_count > 0`, flag as a **CRITICAL** regression and tighten gate/reranker thresholds until `false_pass_count -> 0`.

5. **Persist to SQLite `eval_metrics`:**
   - Insert the run record into SQLite `eval_metrics` with `git_commit`, `model_id`, `prompt_hash`, `dataset_version`, all per-behavior columns, and `false_pass_count`.
   - Finish by running `.\scripts\verify.ps1` (Exit Code 0).
