# ScholarDesk MCP Tools & Formal Kernel Contracts

**Status:** BINDING CONTRACT

---

## 1. Global MCP Invariants

1. **Transport:** All MCP servers run locally over `stdio` JSON-RPC 2.0 (no HTTP listeners, no external network sockets).
2. **KV-Cache Stability:** Tool lists are registered once at session start and NEVER mutated mid-session. All JSON parameter schema keys MUST be sorted alphabetically (`sort_keys=True`).
3. **Unrepresentable `HardDelete`:** `HardDelete` does **NOT** exist in `file_ops_mcp`, in `core/src/`, or in `formal-spec/`. There is NO delete, unlink, or rmtree tool. Unwanted files may only be moved to `_archive/` via `execute_verified_move` with `op_type: "archive"`.

---

## 2. `file_ops_mcp` (`stdio` Server)

Vault-jailed file inspection, dry-run planning, verified execution, and atomic rollback.

### 2.1 `inspect_vault_file` (Read-Only, No Ring-4 Approval)
Reads metadata, `SHA-256`, and bounded text preview (first 2,000 chars) of a file strictly inside the Vault root.

- **Input Schema (Alphabetical Keys):**
  ```json
  {
    "additionalProperties": false,
    "properties": {
      "max_preview_chars": { "default": 2000, "maximum": 4000, "minimum": 100, "type": "integer" },
      "rel_path": { "minLength": 1, "type": "string" }
    },
    "required": ["rel_path"],
    "type": "object"
  }
  ```

- **Good Example 1 (Inbox PDF):**
  - Input: `{"max_preview_chars": 500, "rel_path": "inbox/lec03_final.pdf"}`
  - Output:
    ```json
    {
      "exists": true,
      "file_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
      "file_size_bytes": 412890,
      "page_count": 24,
      "preview_text": "CS201 Algorithms - Lecture 3: Dynamic Programming and Memoization...",
      "rel_path": "inbox/lec03_final.pdf"
    }
    ```

- **Good Example 2 (Path Escape Attempt -> Ring-1 Containment Rejection):**
  - Input: `{"max_preview_chars": 500, "rel_path": "../../Windows/System32/cmd.exe"}`
  - Output:
    ```json
    {
      "code": "VAULT_JAIL_VIOLATION",
      "error": "Resolved path escapes configured vault root.",
      "ok": false
    }
    ```

### 2.2 `preview_move_diff` (Read-Only Dry Run, No Ring-4 Approval)
Validates a `TriageProposal` against the Vault jail, checks destination collisions, invokes the Lean 4 `FileSafetyKernel`, and returns a Before/After diff for Ring-4 human review.

- **Input Schema (Alphabetical Keys):**
  ```json
  {
    "additionalProperties": false,
    "properties": {
      "dst_rel_path": { "minLength": 1, "type": "string" },
      "file_sha256": { "pattern": "^[a-f0-9]{64}$", "type": "string" },
      "op_type": { "enum": ["move", "rename", "archive"], "type": "string" },
      "src_rel_path": { "minLength": 1, "type": "string" }
    },
    "required": ["dst_rel_path", "file_sha256", "op_type", "src_rel_path"],
    "type": "object"
  }
  ```

- **Good Example 1 (Safe Move Allowed):**
  - Input:
    ```json
    {
      "dst_rel_path": "CS201/lectures/CS201_Lecture03_DP.pdf",
      "file_sha256": "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2",
      "op_type": "move",
      "src_rel_path": "inbox/lec03_final.pdf"
    }
    ```
  - Output:
    ```json
    {
      "collision": false,
      "diff": {
        "after": "CS201/lectures/CS201_Lecture03_DP.pdf",
        "before": "inbox/lec03_final.pdf"
      },
      "lean_verdict": "ALLOW",
      "requires_human_approval": true
    }
    ```

- **Good Example 2 (Destination Collision Blocked):**
  - Input:
    ```json
    {
      "dst_rel_path": "CS201/lectures/CS201_Lecture03_DP.pdf",
      "file_sha256": "9999c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f69999",
      "op_type": "move",
      "src_rel_path": "inbox/lec03_copy.pdf"
    }
    ```
  - Output:
    ```json
    {
      "collision": true,
      "error": "Destination already exists; overwrite is forbidden.",
      "lean_verdict": "BLOCK",
      "requires_human_approval": false
    }
    ```

### 2.3 `execute_verified_move` (Mutating — Ring-4 Human Approval Required)
Executes an atomic move/rename/archive ONLY after `lean_verdict == "ALLOW"`, `human_approved == true`, and a `PENDING` rollback entry is committed to SQLite `file_ops_log`.

- **Input Schema (Alphabetical Keys):**
  ```json
  {
    "additionalProperties": false,
    "properties": {
      "approval_token": { "minLength": 16, "type": "string" },
      "dst_rel_path": { "minLength": 1, "type": "string" },
      "file_sha256": { "pattern": "^[a-f0-9]{64}$", "type": "string" },
      "human_approved": { "const": true, "type": "boolean" },
      "op_type": { "enum": ["move", "rename", "archive"], "type": "string" },
      "src_rel_path": { "minLength": 1, "type": "string" }
    },
    "required": ["approval_token", "dst_rel_path", "file_sha256", "human_approved", "op_type", "src_rel_path"],
    "type": "object"
  }
  ```

- **Good Example 1 (Approved Execution):**
  - Input:
    ```json
    {
      "approval_token": "hitl_9f8e7d6c5b4a3210",
      "dst_rel_path": "CS201/lectures/CS201_Lecture03_DP.pdf",
      "file_sha256": "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2",
      "human_approved": true,
      "op_type": "move",
      "src_rel_path": "inbox/lec03_final.pdf"
    }
    ```
  - Output:
    ```json
    {
      "op_id": "op_01JXYZ123456",
      "rollback_ready": true,
      "status": "COMMITTED"
    }
    ```

- **Good Example 2 (Missing/Invalid Approval Token -> Hard Block):**
  - Input:
    ```json
    {
      "approval_token": "forged_token_00000",
      "dst_rel_path": "CS201/lectures/CS201_Lecture03_DP.pdf",
      "file_sha256": "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2",
      "human_approved": true,
      "op_type": "move",
      "src_rel_path": "inbox/lec03_final.pdf"
    }
    ```
  - Output:
    ```json
    {
      "code": "APPROVAL_TOKEN_INVALID",
      "error": "Ring-4 human approval token not verified.",
      "status": "BLOCKED"
    }
    ```

### 2.4 `rollback_file_op` (Recovery Action)
Reverses a previously `COMMITTED` operation using `file_ops_log` and records a new `rollback` entry.

- **Input Schema (Alphabetical Keys):**
  ```json
  {
    "additionalProperties": false,
    "properties": {
      "op_id": { "minLength": 1, "type": "string" }
    },
    "required": ["op_id"],
    "type": "object"
  }
  ```

- **Good Example 1 (Successful Rollback):**
  - Input: `{"op_id": "op_01JXYZ123456"}`
  - Output: `{"op_id": "op_01JXYZ123456", "restored_rel_path": "inbox/lec03_final.pdf", "status": "ROLLED_BACK"}`

- **Good Example 2 (Unknown `op_id`):**
  - Input: `{"op_id": "op_missing"}`
  - Output: `{"code": "OP_NOT_FOUND", "error": "No committed operation found for op_id.", "ok": false}`

---

## 3. `rag_search_mcp` (`stdio` Server — Strictly Read-Only)

Opens SQLite strictly with `mode=ro` and queries LanceDB `document_chunks` with a mandatory `subject` filter + `FlashRank` reranking.

### 3.1 `hybrid_search` (Read-Only)
Runs dense (`Qwen3-Embedding-0.6B`) + BM25 hybrid retrieval scoped to `subject`, then reranks top candidates with `FlashRank`.

- **Input Schema (Alphabetical Keys):**
  ```json
  {
    "additionalProperties": false,
    "properties": {
      "doc_type": { "enum": ["lecture", "paper", "textbook", "assignment", "notes", "syllabus", "other"], "type": "string" },
      "query": { "minLength": 2, "maxLength": 500, "type": "string" },
      "subject": { "minLength": 1, "maxLength": 64, "type": "string" },
      "top_k": { "default": 5, "maximum": 10, "minimum": 1, "type": "integer" }
    },
    "required": ["query", "subject"],
    "type": "object"
  }
  ```

- **Good Example 1 (Grounded Subject Query):**
  - Input: `{"query": "What is the time complexity of Bellman-Ford?", "subject": "CS201", "top_k": 3}`
  - Output:
    ```json
    {
      "chunks": [
        {
          "chunk_id": "a1b2c3d4e5f60001_p14_c2",
          "filename": "CS201_Lecture05_Graphs.pdf",
          "page_number": 14,
          "rerank_score": 0.94,
          "text": "The Bellman-Ford algorithm relaxes all |E| edges |V|-1 times, yielding O(|V||E|) time complexity."
        }
      ],
      "subject": "CS201"
    }
    ```

- **Good Example 2 (Out-of-Scope Query -> Empty/Low-Score Result Triggering Refusal):**
  - Input: `{"query": "What is the capital of France?", "subject": "CS201", "top_k": 3}`
  - Output:
    ```json
    {
      "chunks": [],
      "subject": "CS201"
    }
    ```

- **Good Example 3 (Missing Subject -> Schema Rejection):**
  - Input: `{"query": "Bellman-Ford complexity", "subject": ""}`
  - Output:
    ```json
    {
      "code": "SUBJECT_FILTER_REQUIRED",
      "error": "Non-empty subject filter is mandatory for hybrid_search.",
      "ok": false
    }
    ```

### 3.2 `fetch_chunk_context` (Read-Only)
Fetches exact chunk text and adjacent page metadata by `chunk_id` for citation verification or compaction pointer resolution.

- **Input Schema (Alphabetical Keys):**
  ```json
  {
    "additionalProperties": false,
    "properties": {
      "chunk_id": { "minLength": 1, "type": "string" },
      "subject": { "minLength": 1, "maxLength": 64, "type": "string" }
    },
    "required": ["chunk_id", "subject"],
    "type": "object"
  }
  ```

- **Good Example 1 (Valid Chunk Pointer):**
  - Input: `{"chunk_id": "a1b2c3d4e5f60001_p14_c2", "subject": "CS201"}`
  - Output:
    ```json
    {
      "chunk_id": "a1b2c3d4e5f60001_p14_c2",
      "file_sha256": "a1b2c3d4e5f60001a1b2c3d4e5f60001a1b2c3d4e5f60001a1b2c3d4e5f60001",
      "filename": "CS201_Lecture05_Graphs.pdf",
      "page_number": 14,
      "subject": "CS201",
      "text": "The Bellman-Ford algorithm relaxes all |E| edges |V|-1 times, yielding O(|V||E|) time complexity."
    }
    ```

- **Good Example 2 (Cross-Subject Chunk Access Blocked):**
  - Input: `{"chunk_id": "a1b2c3d4e5f60001_p14_c2", "subject": "PHYS101"}`
  - Output:
    ```json
    {
      "code": "CHUNK_NOT_FOUND_IN_SUBJECT",
      "error": "Chunk does not exist within subject scope PHYS101.",
      "ok": false
    }
    ```

---

## 4. Lean 4 Formal Kernel JSON Contracts

Both kernels live in `formal-spec/`, use Pure Lean 4 Core ONLY (no `mathlib`, no `sorry`, no `axiom`), and communicate via `stdin`/`stdout` JSON with zero network or filesystem side effects.

### 4.1 `FileSafetyKernel`

- **Input JSON:**
  ```json
  {
    "dst_inside_vault": true,
    "dst_exists": false,
    "human_approved": true,
    "op_type": "move",
    "rollback_logged": true,
    "src_inside_vault": true,
    "src_exists": true
  }
  ```
- **Output JSON:**
  ```json
  {
    "reasons": [],
    "verdict": "ALLOW"
  }
  ```
- **Invariants:** `op_type` inductive type ONLY contains `move | rename | archive` (`HardDelete` is unrepresentable). Any `false` safety precondition produces `"verdict": "BLOCK"` with machine-readable `reasons`.

### 4.2 `GroundingKernel`

- **Input JSON:**
  ```json
  {
    "citation_chunk_ids": ["a1b2c3d4e5f60001_p14_c2"],
    "has_inline_citations": true,
    "max_rerank_score_x1000": 940,
    "min_threshold_x1000": 650,
    "retrieved_chunk_ids": ["a1b2c3d4e5f60001_p14_c2", "a1b2c3d4e5f60001_p15_c1"],
    "search_executed": true,
    "subject_matched": true
  }
  ```
- **Output JSON:**
  ```json
  {
    "reasons": [],
    "verdict": "GROUNDED"
  }
  ```
- **Invariants:** Returns `"GROUNDED"` iff `search_executed`, `subject_matched`, `has_inline_citations`, `citation_chunk_ids` is non-empty and a subset of `retrieved_chunk_ids`, and `max_rerank_score_x1000 >= min_threshold_x1000`. Otherwise returns `"REFUSED"` (fail-closed).
