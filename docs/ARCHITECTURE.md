# ScholarDesk Architecture Specification

**Status:** BINDING CONTRACT  
**CLI Entrypoint:** `sdesk` (`scholar-desk`)  
**Mode:** 100% Offline, Local-First Academic File Organizer & Grounded Study Companion

---

## 1. System Overview & Hardware Budget

ScholarDesk runs entirely on a single Windows 11 laptop without Docker Desktop, cloud APIs, or external network calls.

### 1.1 Target Hardware Profile
- **OS & Shell:** Windows 11, PowerShell 7+ / Windows PowerShell 5.1 (native PowerShell commands only; zero Unix-only commands).
- **CPU & RAM:** Intel Core i7-13620H (AVX-VNNI), 16 GB DDR5 RAM.
- **GPU:** NVIDIA RTX 5060 Laptop GPU (8 GB GDDR7 VRAM, 45W TDP).

### 1.2 Resource Budgets (Hard Ceilings)

| Subsystem | Allocation Ceiling | Components & Runtime Flags |
|---|---|---|
| **GPU (Inference)** | **< 4.0 GB VRAM** | Local `llama-server` serving `Qwen3-4B` (`Q6_K`, ~3.3 GB VRAM) with `-fa` (Flash Attention), `-ctk q8_0 -ctv q8_0` (8-bit KV cache), GBNF/Pydantic constrained JSON decoding, and **Idle Unload** after 5 minutes of inactivity. |
| **CPU (Retrieval & State)** | **< 2.0 GB RAM** | `Qwen3-Embedding-0.6B` (ONNX Runtime, AVX-VNNI), `FlashRank` cross-encoder reranker, SQLite (WAL mode), LanceDB (embedded), and Pure Lean 4 Core verifier binary. |
| **UI Shell** | Minimal footprint | Tauri + React 19 + TypeScript thin presentation shell; zero business logic or direct filesystem mutation. |

---

## 2. System Data Flow

```mermaid
flowchart TD
    User["User (CLI sdesk or Tauri UI)"] --> Layer2Det["Layer 2a: Deterministic Python Filter (SHA-256 & Rules)"]
    Layer2Det -->|Known Case: 0 LLM Calls| Proposal["TriageProposal (JSON)"]
    Layer2Det -->|Ambiguous Case| ContextAsm["Layer 1: KV-Cache Safe Context Assembler"]
    ContextAsm --> Llama["Local llama-server (Qwen3-4B Q6_K, <4GB VRAM)"]
    Llama --> MCP["stdio MCP Servers (file_ops_mcp / rag_search_mcp)"]
    MCP --> Store["Embedded Stores (SQLite WAL + LanceDB)"]
    MCP --> LoopCheck["Layer 2b: Bounded Loop (Max 3 Cycles) + Pydantic"]
    LoopCheck -->|Exhausted / Low Confidence| Fallback["Fixed Python Fallback (NeedsManualReview)"]
    LoopCheck --> LeanGate["Layer 3: Fail-Closed Gate + Lean 4 Verifier"]
    Proposal --> LeanGate
    LeanGate -->|Invalid / Ungrounded| Block["BlockMutation / RefuseToAnswer"]
    LeanGate -->|Verified File Op| Hitl["Ring 4: Human Approval Diff"]
    Hitl -->|Approved| Exec["file_ops_mcp execute_verified_move (Atomic Rollback Log)"]
    LeanGate -->|Verified Study Answer| Answer["GroundedAnswer with Citations"]
```

---

## 3. Module Boundaries

| Directory | Responsibility | Strict Prohibitions |
|---|---|---|
| `core/src/` | Context assembler, deterministic filters, bounded agent loop, fail-closed gates, SQLite/LanceDB clients, `sdesk` CLI. | No cloud LLM imports, no `HardDelete` calls, no RAG write connections to SQLite. |
| `mcp-servers/` | `file_ops_mcp` and `rag_search_mcp` over `stdio` JSON-RPC with fixed, alphabetically sorted parameter schemas. | No `HardDelete` tool or OS deletion calls; no unjailed path traversal. |
| `formal-spec/` | Pure Lean 4 Core (`FileSafetyKernel`, `GroundingKernel`) compiled to native verifier CLI via `lake build`. | No `mathlib`, no `sorry`, no `axiom`. |
| `desktop-ui/` | Thin Tauri + React 19 + strict TypeScript UI rendering Before/After diffs and cited study answers. | No direct DB writes, no direct FS mutations, no unapproved execution. |
| `evals/` | Golden datasets, behavioral trace assertions, calibration matrices, VRAM/latency benchmarks. | Never report aggregate pass rate without per-behavior breakdown. |
| `scripts/` | Deterministic Ring-3 enforcement sensors (`arch_guard.py`, `verify.ps1`). | Must run offline in native PowerShell. |

---

## 4. Layer 1 — Context & KV-Cache Rules

To keep Time-to-First-Token (TTFT) low on a 45W Laptop GPU and maximize `llama-server` KV-cache prefix hits, every prompt MUST follow this exact five-segment ordering:

```text
[1. Static System Prompt]
  -> [2. Fixed Tool Schemas (alphabetically sorted JSON keys)]
    -> [3. Append-only History]
      -> [4. Retrieved Docs / Tool Outputs]
        -> [5. Tail: Current Goal]
```

### Mandatory KV-Cache Invariants
1. **Static Prefix Lock:** NEVER inject dynamic timestamps (`datetime.now`, `time.time`, `date.today`), random UUIDs, or session counters into Segment 1 or Segment 2.
2. **Immutable Tool Registry:** NEVER add, remove, or reorder tool definitions mid-session. All JSON schema keys MUST be sorted alphabetically (`sort_keys=True`).
3. **Append-Only History:** NEVER edit, rewrite, or delete prior messages in Segment 3.
4. **Pointer-Preserving Compaction (No Raw Truncation):** When context approaches budget limits, NEVER slice raw tokens off the middle or front. Compact older turns into a structured summary appended as a checkpoint while preserving exact `file_path`, `file_sha256`, and `chunk_id` pointers so evidence remains verifiable.

---

## 5. Layer 2 — Hybrid Loop Pattern

LLM inference is expensive and non-deterministic. ScholarDesk strictly minimizes LLM invocations via a three-stage hybrid loop:

1. **Stage A — Deterministic Python Filter FIRST (0 LLM Calls):**
   - Compute `SHA-256` hash of incoming file; immediately detect exact duplicates via SQLite `documents`.
   - Apply deterministic regex/extension/course-code rules (e.g., `CS101_Lecture04.pdf`, `Syllabus_*.pdf`) to produce a high-confidence `TriageProposal` with zero LLM calls.
2. **Stage B — Bounded Agent Loop (Max 3 Cycles):**
   - Invoked ONLY when Stage A cannot classify deterministically or when answering a study query.
   - Each cycle runs `Qwen3-4B` with GBNF/Pydantic constrained JSON decoding, calls read-only MCP tools as needed, and validates the candidate output against external **Pydantic v2** schemas and the **Lean 4** verifier.
   - Validation errors are fed back into Segment 4 as structured diagnostics for at most 3 total cycles.
3. **Stage C — Fixed Python Fallback:**
   - If 3 cycles exhaust without a verified output or confidence remains below threshold, exit the loop deterministically and return `NeedsManualReview` (for file triage) or `RefuseToAnswer` (for study Q&A).

---

## 6. Layer 3 — Fail-Closed Gate

No filesystem mutation or study answer is emitted directly from raw LLM output. Every candidate passes through a deterministic Fail-Closed Gate:

- **Mutation Gate (`BlockMutation`):**
  - Verifies destination path is strictly inside the configured Vault root (after `Path.resolve()`).
  - Verifies operation is strictly `Move`, `Rename`, or `Archive` (`HardDelete` is unrepresentable).
  - Verifies Lean 4 `FileSafetyKernel` verdict is `ALLOW` and `human_approved == true` for Ring-4 operations.
  - Any missing field, parse error, Lean 4 timeout/crash, or policy violation MUST return `BlockMutation`.
- **Grounding Gate (`RefuseToAnswer`):**
  - Verifies `hybrid_search` executed with an explicit `subject` filter before answer synthesis.
  - Verifies every factual claim carries at least one valid `[filename - Page X]` citation whose `chunk_id` exists in the retrieved context of the current turn.
  - Verifies reranker relevance score and grounding confidence exceed calibrated thresholds, and Lean 4 `GroundingKernel` returns `GROUNDED`.
  - Any failure or uncertainty MUST return `RefuseToAnswer` with an explicit explanation of missing evidence.

---

## 7. 3-Milestone Roadmap

| Milestone | Scope | Exit Gate |
|---|---|---|
| **M1: Safety Core & Vault Foundation** | SQLite WAL schema + `mode=ro` split, Lean 4 `FileSafetyKernel`, `file_ops_mcp` with atomic rollback log, deterministic Stage-A triage filter, Ring-1 negative containment tests. | `.\scripts\verify.ps1` Exit Code 0 + 100% Ring-1 negative test pass. |
| **M2: Offline Grounded Study Engine** | `Qwen3-Embedding-0.6B` ONNX pipeline, LanceDB `document_chunks` with mandatory `subject` filter, `FlashRank` reranker, `rag_search_mcp`, Lean 4 `GroundingKernel`, `llama-server` lifecycle with 5-min idle unload. | `.\scripts\verify.ps1` Exit Code 0 + Behavioral Trace Eval pass (`citation_rate`, `search_before_answer_rate`, `refusal_accuracy`). |
| **M3: Thin Tauri UI & Calibrated Evals** | React 19 + Tauri desktop shell with Ring-4 Before/After approval diff viewer, citation jump-to-page UI, full Golden Eval Suite with Calibration Matrix (`False-Pass -> 0`) persisted to `eval_metrics`. | `.\scripts\verify.ps1` Exit Code 0 + VRAM < 4.0 GB & RAM < 2.0 GB verified under load. |
