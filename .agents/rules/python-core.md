---
trigger: glob
globs: "**/*.py"
---
# Python Core & MCP Server Rules

## 1. Language, Typing & Validation
- Target **Python 3.11+** with `from __future__ import annotations` and strict type hints on all functions, methods, and return values.
- Use **Pydantic v2** (`ConfigDict(extra="forbid")`) for all structured I/O (`TriageProposal`, `GroundedAnswer`, MCP payloads, and Lean 4 JSON contracts).
- Decode all local `Qwen3-4B` structured outputs via constrained JSON (GBNF / Pydantic) and validate externally before acting.

## 2. Offline & Hardware Discipline
- NEVER import cloud LLM SDKs (`openai`, `anthropic`, `google.genai`, `litellm`) or emit network telemetry.
- Local inference MUST target `llama-server` (`Qwen3-4B` `Q6_K`, `-fa`, `-ctk q8_0 -ctv q8_0`) with a 5-minute idle unload timer (< 4.0 GB VRAM).
- Local embeddings/reranking MUST run on CPU (`Qwen3-Embedding-0.6B` ONNX Runtime AVX-VNNI + `FlashRank`, < 2.0 GB RAM).

## 3. SQLite WAL & Least-Privilege Access
- Every SQLite connection MUST enable `PRAGMA foreign_keys = ON;` (and `PRAGMA journal_mode = WAL;` on init).
- ALL RAG read flows (`rag_search_mcp`, citation verification, study history reads) MUST connect using a read-only URI: `sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)`.
- ONLY the verified `file_ops` transaction layer opens read-write for file mutations.

## 4. Atomic Rollback & No HardDelete
- NEVER call `os.remove`, `os.unlink`, `shutil.rmtree`, or `Path.unlink(` in `core/src/` or `mcp-servers/`.
- Enforce Vault path jail via `Path.resolve()` prefix check before any file read or move.
- Before executing any filesystem move/rename/archive, commit a `PENDING` row to `file_ops_log` first, verify `lean_verdict == "ALLOW"` and `human_approved == True`, execute the move, then mark `COMMITTED` (or `ROLLED_BACK` / `FAILED` on exception).

## 5. Layer 1 (KV-Cache) & Layer 2 (Hybrid Loop)
- Prompt assembly MUST follow `[Static System Prompt] -> [Fixed Tool Schemas (sort_keys=True)] -> [Append-only History] -> [Retrieved Docs/Tool Outputs] -> [Tail: Current Goal]`.
- NEVER place `datetime.now`, `time.time`, or `date.today` in `*system_prompt*` files.
- Compact old history with pointer-preserving summaries (`file_path`, `file_sha256`, `chunk_id`); NEVER raw-truncate.
- Always run the deterministic Python filter FIRST (`SHA-256` dedup + regex/course rules, 0 LLM calls) before entering the bounded agent loop (max 3 cycles), falling back to `NeedsManualReview` / `RefuseToAnswer`.
