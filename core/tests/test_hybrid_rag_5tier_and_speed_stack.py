"""RED -> GREEN TDD tests for ScholarDesk 5-Tier Hybrid RAG & 4-Layer Speed Stack.

Covers:
Part A — 5-Tier Hybrid RAG Pipeline:
  1. Tier 1: query_normalizer.py `search_keywords` (3-5 cap, 0 extra LLM calls, [] for Zone 3 / fallback)
  2. Tier 2: Structure-aware chunking (intact Markdown tables & fenced code blocks, section overlap only on split,
     contextual breadcrumbs `[File: <filename> | Page/Slide: <loc> | Section: <heading>]`)
  3. Tier 3: Dual retrieval (Accented + Unaccented FTS5 with weighted normalized_query OR search_keywords;
     Multilingual vector fed ONLY normalized_query + E5 query:/passage: prefixes)
  4. Tier 4: Weighted RRF fusion (k=60, default w_vec=0.6, w_bm25=0.4)
  5. Tier 5: Reranker strictly scoring normalized_query (never search_keywords) + early refusal threshold

Part B — 4-Layer Speed & Responsiveness Stack:
  1. Semantic Cache (`semantic_cache` table, cosine >= 0.94 hit < 100ms, `cached: True`,
     invalidation on vault_index_version bump, skipped for multi-turn follow-ups)
  2. CAG (`cache_prompt: true` on multi-turn & streaming llama-server requests)
  3. SSE Streaming (`POST /ask/stream`: fast-path `event: sources` -> `event: token` -> `event: done`,
     SQLite session persistence, idle-token timeout replacing rigid total timeout)
"""

from __future__ import annotations

import json
import math
import socket
import threading
import time
import urllib.request
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from scholardesk.chat_store import ChatSessionStore
from scholardesk.db import (
    connect_ro,
    init_db,
)
from scholardesk.ingestion import (
    chunk_pages,
)
from scholardesk.llm_runtime import LlamaRuntimeError, LlamaServerClient
from scholardesk.local_api import create_local_api_server
from scholardesk.qa_engine import GroundedQAEngine, GroundingGate
from scholardesk.query_normalizer import QUERY_NORMALIZER_GBNF, normalize_query
from scholardesk.rag_schemas import DocumentChunk, RetrievalHit
from scholardesk.reranker import (
    LexicalOverlapReranker,
    build_best_available_reranker,
)
from scholardesk.retrieval import (
    DEFAULT_RRF_K,
    DeterministicHashEmbedder,
    HybridRetriever,
    rrf_fuse,
    strip_vietnamese_diacritics,
)


def _closed_loopback_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


class _StreamingMockLlama:
    """Loopback mock llama-server supporting both JSON and OpenAI SSE streaming."""

    def __init__(
        self,
        *,
        json_replies: list[str] | None = None,
        stream_tokens: list[str] | None = None,
        token_delay_seconds: float = 0.01,
        pre_first_token_delay: float = 0.0,
        stall_after_token_idx: int | None = None,
        stall_seconds: float = 0.0,
    ) -> None:
        self._json_replies = list(json_replies or ['{"ok": true}'])
        self._stream_tokens = list(stream_tokens or ["Hello ", "world!"])
        self._token_delay = token_delay_seconds
        self._pre_first_token_delay = pre_first_token_delay
        self._stall_after_idx = stall_after_token_idx
        self._stall_seconds = stall_seconds
        self.requests: list[dict[str, Any]] = []
        self._json_idx = 0
        self._lock = threading.Lock()
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self) -> None:  # noqa: N802
                raw = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                parsed = json.loads(self.rfile.read(length).decode("utf-8"))
                with parent._lock:
                    parent.requests.append(parsed)

                if parsed.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if parent._pre_first_token_delay > 0:
                        time.sleep(parent._pre_first_token_delay)
                    try:
                        for idx, tok in enumerate(parent._stream_tokens):
                            if parent._stall_after_idx is not None and idx == parent._stall_after_idx:
                                time.sleep(parent._stall_seconds)
                            if parent._token_delay > 0:
                                time.sleep(parent._token_delay)
                            chunk_obj = {
                                "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}]
                            }
                            line = f"data: {json.dumps(chunk_obj, ensure_ascii=False)}\n\n".encode()
                            self.wfile.write(line)
                            self.wfile.flush()
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except OSError:
                        pass
                    self.close_connection = True
                    return

                with parent._lock:
                    reply = parent._json_replies[min(parent._json_idx, len(parent._json_replies) - 1)]
                    parent._json_idx += 1
                body = {"choices": [{"index": 0, "message": {"role": "assistant", "content": reply}}]}
                raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()
                self.close_connection = True

            def log_message(self, format: str, *args: object) -> None:
                return None

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._srv.daemon_threads = True
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._srv.server_address
        return f"http://{host}:{port}"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._thread.join(timeout=2.0)


@contextmanager
def _running_streaming_llama(**kwargs: Any) -> Iterator[_StreamingMockLlama]:
    srv = _StreamingMockLlama(**kwargs)
    srv.start()
    try:
        yield srv
    finally:
        srv.stop()


def _read_sse_events(
    url: str,
    payload: dict[str, Any],
    *,
    timeout: float = 15.0,
) -> list[tuple[str, dict[str, Any], float]]:
    """POST to an SSE endpoint and collect `(event_name, parsed_data, monotonic_ts)` triples."""
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url=url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    events: list[tuple[str, dict[str, Any], float]] = []
    with opener.open(req, timeout=timeout) as resp:
        assert "text/event-stream" in str(resp.headers.get("Content-Type", "")).lower()
        current_event = "message"
        data_lines: list[str] = []
        for raw_line in resp:
            line = raw_line.decode("utf-8").rstrip("\r\n")
            if not line:
                if data_lines:
                    joined = "\n".join(data_lines)
                    events.append((current_event, json.loads(joined), time.perf_counter()))
                    current_event = "message"
                    data_lines = []
                continue
            if line.startswith("event:"):
                current_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((current_event, json.loads("\n".join(data_lines)), time.perf_counter()))
    return events


# ---------------------------------------------------------------------------
# PART A — Tier 1: Bilingual & Synonym Keyword Expansion (`query_normalizer.py`)
# ---------------------------------------------------------------------------


def test_tier1_normalizer_returns_capped_search_keywords_in_single_llm_call() -> None:
    assert "search_keywords" in QUERY_NORMALIZER_GBNF

    # Mock LLM returns 7 keywords -> must be strictly capped at <= 5, deduplicated, in 1 LLM call.
    llm_reply = json.dumps(
        {
            "normalized_question": "Thuật toán quy hoạch động (Dynamic Programming) có nhược điểm gì?",
            "web_search_query": "quy hoạch động dynamic programming nhược điểm",
            "search_keywords": [
                "Dynamic Programming",
                "DP",
                "nhược điểm",
                "disadvantages",
                "limitations",
                "memory overhead",
                "extra_overflow_term",
            ],
        },
        ensure_ascii=False,
    )
    with _running_streaming_llama(json_replies=[llm_reply]) as mock_llm:
        res = normalize_query("quy hoach dong co nhuoc diem gi", llm_url=mock_llm.base_url)

    assert len(mock_llm.requests) == 1  # Zero extra LLM round-trips
    assert 3 <= len(res.search_keywords) <= 5
    assert "Dynamic Programming" in res.search_keywords
    assert "DP" in res.search_keywords
    assert "extra_overflow_term" not in res.search_keywords


def test_tier1_normalizer_allows_empty_keywords_for_zone3_and_layer1_fallback() -> None:
    # Casual / Zone 3 greeting returning []
    casual_reply = json.dumps(
        {
            "normalized_question": "Xin chào, bạn có thể giúp tôi học bài không?",
            "web_search_query": "xin chào trợ lý học tập",
            "search_keywords": [],
        },
        ensure_ascii=False,
    )
    with _running_streaming_llama(json_replies=[casual_reply]) as mock_llm:
        res_casual = normalize_query("xin chao", llm_url=mock_llm.base_url)
    assert res_casual.search_keywords == []

    # Layer 1 fast-path bypass (0 LLM calls) -> search_keywords == []
    clear_q = "Explain how the Bellman-Ford algorithm detects negative weight cycles in directed graphs?"
    with _running_streaming_llama(json_replies=[casual_reply]) as mock_llm:
        res_fast = normalize_query(clear_q, llm_url=mock_llm.base_url)
    assert res_fast.rewrite_llm_called is False
    assert res_fast.search_keywords == []

    # Offline / timeout Layer 1 fallback -> search_keywords == [] gracefully
    res_offline = normalize_query("quy hoach dong la gi", llm_url=_closed_loopback_url(), timeout_seconds=0.3)
    assert res_offline.search_keywords == []


# ---------------------------------------------------------------------------
# PART A — Tier 2: Structure-Aware Chunking & Contextual Breadcrumbs
# ---------------------------------------------------------------------------


def test_tier2_structure_aware_chunking_preserves_tables_code_and_breadcrumbs() -> None:
    md_doc = """# Introduction to Dynamic Programming

Dynamic programming solves problems by breaking them into overlapping subproblems and storing results.

## Complexity Comparison Table

| Algorithm | Time Complexity | Space Complexity | Handles Negative Edges |
| --- | --- | --- | --- |
| Dijkstra | O((V + E) log V) | O(V) | No |
| Bellman-Ford | O(V * E) | O(V) | Yes |
| Floyd-Warshall | O(V^3) | O(V^2) | Yes |
| Johnson | O(V^2 log V + VE) | O(V^2) | Yes |

## Implementation Example

Below is a reference bottom-up dynamic programming implementation:

```python
def knapsack_dp(weights: list[int], values: list[int], capacity: int) -> int:
    n = len(weights)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for w in range(capacity + 1):
            dp[i][w] = dp[i - 1][w]
            if weights[i - 1] <= w:
                dp[i][w] = max(dp[i][w], dp[i - 1][w - weights[i - 1]] + values[i - 1])
    return dp[n][capacity]
```

## Disadvantages and Limitations

Dynamic programming suffers from high memory usage (state table overhead) and state-space explosion.
"""
    chunks = chunk_pages(
        [(1, md_doc)],
        file_sha256="a" * 64,
        rel_path="CS201/notes/dp_guide.md",
        subject="CS201",
        doc_type="notes",
        chunk_size=360,
        chunk_overlap=45,
    )

    assert len(chunks) >= 3

    # Every chunk MUST have the compact contextual breadcrumb header
    for ch in chunks:
        first_line = ch.text.splitlines()[0]
        assert first_line.startswith("[File: dp_guide.md | Page/Slide: ")
        assert " | Section: " in first_line
        assert first_line.endswith("]")

    # The entire Markdown table MUST remain intact in ONE chunk (never split mid-table)
    table_chunks = [c for c in chunks if "| Dijkstra |" in c.text]
    assert len(table_chunks) == 1
    assert "| Algorithm | Time Complexity |" in table_chunks[0].text
    assert "| Johnson | O(V^2 log V + VE) |" in table_chunks[0].text
    assert "Section: Complexity Comparison Table" in table_chunks[0].text

    # The entire fenced code block MUST remain intact in ONE chunk (never split mid-block)
    code_chunks = [c for c in chunks if "def knapsack_dp(" in c.text]
    assert len(code_chunks) == 1
    assert "return dp[n][capacity]" in code_chunks[0].text
    assert code_chunks[0].text.count("```") >= 2
    assert "Section: Implementation Example" in code_chunks[0].text

    # PPTX slides use Slide X in contextual breadcrumb
    pptx_chunks = chunk_pages(
        [
            (1, "Dynamic Programming Overview\nCore properties: optimal substructure."),
            (2, "Disadvantages of DP\nHigh memory consumption and curse of dimensionality."),
        ],
        file_sha256="b" * 64,
        rel_path="CS201/lectures/CS201_DP.pptx",
        subject="CS201",
        doc_type="lecture",
    )
    assert len(pptx_chunks) == 2
    assert pptx_chunks[0].text.startswith("[File: CS201_DP.pptx | Page/Slide: Slide 1 | Section: ")
    assert pptx_chunks[1].text.startswith("[File: CS201_DP.pptx | Page/Slide: Slide 2 | Section: ")


# ---------------------------------------------------------------------------
# PART A — Tier 3, 4, 5: Dual FTS5 + Multilingual Vector + Weighted RRF + Reranker
# ---------------------------------------------------------------------------


class _SpyEmbedder(DeterministicHashEmbedder):
    """Records every text passed to `embed_query` to verify search_keywords NEVER enter Vector branch."""

    def __init__(self, dim: int = 64) -> None:
        super().__init__(dim=dim)
        self.recorded_queries: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.recorded_queries.append(text)
        return super().embed_query(text)


class _SpyReranker(LexicalOverlapReranker):
    """Records the exact query passed to `rerank` to verify search_keywords NEVER enter Cross-Encoder."""

    def __init__(self) -> None:
        self.recorded_queries: list[str] = []
        self.recorded_candidate_counts: list[int] = []

    def rerank(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
        top_k: int = 5,
    ) -> list[RetrievalHit]:
        self.recorded_queries.append(query)
        self.recorded_candidate_counts.append(len(hits))
        return super().rerank(query, hits, top_k=top_k)


def test_tier3_tier4_unaccented_vi_hits_english_slide_via_fts5_and_weighted_rrf(tmp_path: Path) -> None:
    assert strip_vietnamese_diacritics("Quy hoạch động có nhược điểm gì?") == "quy hoach dong co nhuoc diem gi?"

    # Weighted RRF math verification (k=60, w_vec=0.6, w_bm25=0.4)
    fused = rrf_fuse([["doc_v", "doc_both"], ["doc_b", "doc_both"]], k=DEFAULT_RRF_K, weights=[0.6, 0.4])
    score_map = dict(fused)
    assert fused[0][0] == "doc_both"
    assert math.isclose(score_map["doc_both"], (0.6 + 0.4) / 62.0, rel_tol=1e-9)
    assert math.isclose(score_map["doc_v"], 0.6 / 61.0, rel_tol=1e-9)
    assert math.isclose(score_map["doc_b"], 0.4 / 61.0, rel_tol=1e-9)

    # Dual retrieval test: unaccented Vietnamese query hitting English slide content
    spy_embedder = _SpyEmbedder(dim=64)
    spy_reranker = _SpyReranker()
    retriever = HybridRetriever(
        lancedb_dir=tmp_path / "lancedb",
        embedder=spy_embedder,
        w_vec=0.6,
        w_bm25=0.4,
    )
    chunks = [
        DocumentChunk(
            chunk_id="a" * 16 + "_p2_c0",
            file_sha256="a" * 64,
            rel_path="CS201/CS201_DP_Slides.pptx",
            filename="CS201_DP_Slides.pptx",
            subject="CS201",
            doc_type="lecture",
            page_number=2,
            page_start=2,
            page_end=2,
            chunk_index=0,
            char_offset=0,
            text=(
                "[File: CS201_DP_Slides.pptx | Page/Slide: Slide 2 | Section: Disadvantages of DP]\n"
                "Disadvantages of Dynamic Programming (DP): high memory overhead for memoization tables, "
                "curse of dimensionality when state space grows exponentially."
            ),
        ),
        DocumentChunk(
            chunk_id="b" * 16 + "_p1_c0",
            file_sha256="b" * 64,
            rel_path="CS201/CS201_Graphs.pdf",
            filename="CS201_Graphs.pdf",
            subject="CS201",
            doc_type="lecture",
            page_number=1,
            page_start=1,
            page_end=1,
            chunk_index=0,
            char_offset=0,
            text=(
                "[File: CS201_Graphs.pdf | Page/Slide: Page 1 | Section: Breadth-First Search]\n"
                "Breadth-First Search explores vertices level by level using a FIFO queue."
            ),
        ),
    ]
    retriever.index_chunks(chunks)

    # Unaccented Vietnamese normalized query + bilingual search_keywords
    norm_q = "quy hoach dong co nhuoc diem gi"
    keywords = ["Dynamic Programming", "DP", "disadvantages", "memory overhead"]
    hits = retriever.search(
        norm_q,
        subject="CS201",
        top_k=3,
        search_keywords=keywords,
        reranker=spy_reranker,
    )

    assert hits
    assert hits[0].filename == "CS201_DP_Slides.pptx"
    assert hits[0].bm25_score > 0.0

    # Strict Tier 3 & Tier 5 Isolation Laws:
    # Vector embedder MUST receive ONLY normalized_query (NEVER search_keywords)
    assert spy_embedder.recorded_queries == [norm_q]
    # Reranker MUST receive ONLY normalized_query (NEVER search_keywords)
    assert spy_reranker.recorded_queries == [norm_q]


def test_tier5_reranker_early_refusal_below_threshold_skips_llm(tmp_path: Path) -> None:
    # Graceful degradation when ONNX reranker dir is absent
    fallback_reranker = build_best_available_reranker(models_dir=tmp_path / "nonexistent_models")
    assert isinstance(fallback_reranker, LexicalOverlapReranker)

    class _LowScoreRetriever:
        def search(self, query: str, *, subject: str, top_k: int = 5) -> list[RetrievalHit]:
            return [
                RetrievalHit(
                    chunk_id="c" * 16 + "_p1_c0",
                    file_sha256="c" * 64,
                    rel_path="CS201/noise.pdf",
                    filename="noise.pdf",
                    subject=subject,
                    doc_type="lecture",
                    page_number=1,
                    page_start=1,
                    page_end=1,
                    text="Completely unrelated thermodynamics content.",
                    vector_score=0.12,
                    bm25_score=0.0,
                    rrf_score=0.015,
                    rerank_score=0.18,  # Below 0.35 early refusal threshold
                )
            ]

    with _running_streaming_llama(json_replies=["SHOULD NOT BE CALLED"]) as mock_llm:
        gate = GroundingGate(min_rerank_threshold=0.35)
        engine = GroundedQAEngine(
            retriever=_LowScoreRetriever(),
            llm_url=mock_llm.base_url,
            gate=gate,
        )
        res = engine.ask("What is quantum entanglement?", subject="CS201", mode="strict")

    assert res.answer.status == "REFUSED"
    assert res.trace.cycles_used == 0
    assert len(mock_llm.requests) == 0  # Short-circuited before feeding noise to LLM!


# ---------------------------------------------------------------------------
# PART B — Layer 1: Semantic Cache (SQLite + Vector + Invalidation + Follow-up Skip)
# ---------------------------------------------------------------------------


def test_partb_semantic_cache_hit_fast_invalidation_and_multiturn_skip(tmp_path: Path) -> None:
    vault_root = tmp_path / "vault"
    (vault_root / "CS201").mkdir(parents=True, exist_ok=True)
    note = vault_root / "CS201" / "dp_notes.md"
    note.write_text(
        "# Dynamic Programming\n\nDynamic Programming eliminates redundant subproblem computation "
        "by storing intermediate results in a memoization table.\n",
        encoding="utf-8",
    )
    db_path = init_db(tmp_path / "state" / "scholardesk.db")
    lancedb_dir = tmp_path / "state" / "lancedb"

    grounded_reply = json.dumps(
        {
            "answer_markdown": (
                "Dynamic Programming stores intermediate results in a memoization table "
                "[dp_notes.md - Page 1]."
            ),
            "citations": [
                {
                    "chunk_id": "placeholder",
                    "filename": "dp_notes.md",
                    "page_end": 1,
                    "page_number": 1,
                    "page_start": 1,
                    "quote_span": "Dynamic Programming eliminates redundant subproblem computation",
                    "rel_path": "CS201/dp_notes.md",
                }
            ],
            "confidence": 0.92,
            "refusal_reason": None,
            "status": "GROUNDED",
            "subject": "CS201",
        },
        ensure_ascii=False,
    )

    with _running_streaming_llama(json_replies=[grounded_reply]) as mock_llm:
        server = create_local_api_server(
            host="127.0.0.1",
            port=0,
            vault_root=vault_root,
            db_path=db_path,
            lancedb_dir=lancedb_dir,
            llm_url=mock_llm.base_url,
            min_threshold_x1000=300,
            allow_web_fetch=False,
        )
        # Index document synchronously
        from scholardesk.local_api import IndexRequest

        server._run_index_pipeline(IndexRequest(async_mode=False), job_id="idx_test", raise_on_error=True)

        # Patch mock_llm reply with actual indexed chunk_id
        hits = server.retriever.search("Dynamic Programming memoization", subject="CS201", top_k=1)
        assert hits
        real_cid = hits[0].chunk_id
        mock_llm._json_replies = [grounded_reply.replace("placeholder", real_cid)]

        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # 1. Cold query -> populates semantic_cache
            req1 = urllib.request.Request(
                url=f"{server.base_url}/ask",
                data=json.dumps(
                    {
                        "question": "How does Dynamic Programming use a memoization table?",
                        "subject": "CS201",
                        "mode": "strict",
                        "agentic": False,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req1, timeout=15.0) as r1:
                body1 = json.loads(r1.read().decode("utf-8"))
            assert body1["answer"]["status"] == "GROUNDED"
            assert body1.get("cached", False) is False
            calls_after_cold = len(mock_llm.requests)
            assert calls_after_cold >= 1

            # Verify semantic_cache table schema in SQLite (strictly via connect_ro)
            conn = connect_ro(db_path)
            try:
                cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(semantic_cache);").fetchall()}
                assert {
                    "query_hash",
                    "normalized_query",
                    "query_embedding",
                    "vault_index_version",
                    "zone",
                    "response_payload",
                    "sources_json",
                    "created_at",
                }.issubset(cols)
                row_cnt = int(conn.execute("SELECT COUNT(*) FROM semantic_cache").fetchone()[0])
                assert row_cnt >= 1
            finally:
                conn.close()

            # 2. Repeat query (or slight whitespace/punctuation paraphrase) -> Semantic Cache hit < 100ms, 0 LLM calls
            t0 = time.perf_counter()
            req2 = urllib.request.Request(
                url=f"{server.base_url}/ask",
                data=json.dumps(
                    {
                        "question": "How does Dynamic Programming use a memoization table???",
                        "subject": "CS201",
                        "mode": "strict",
                        "agentic": False,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req2, timeout=15.0) as r2:
                body2 = json.loads(r2.read().decode("utf-8"))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert body2.get("cached") is True
            assert body2.get("cache_hit") is True
            assert elapsed_ms < 100.0
            assert len(mock_llm.requests) == calls_after_cold  # 0 extra LLM calls!

            # 3. Context-dependent multi-turn follow-up MUST skip Semantic Cache
            req_followup = urllib.request.Request(
                url=f"{server.base_url}/ask",
                data=json.dumps(
                    {
                        "question": "How does Dynamic Programming use a memoization table?",
                        "subject": "CS201",
                        "mode": "strict",
                        "agentic": False,
                        "history": [
                            {
                                "question": "Explain DP",
                                "answer": "Dynamic Programming breaks problems into subproblems.",
                            }
                        ],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req_followup, timeout=15.0) as r_fu:
                body_fu = json.loads(r_fu.read().decode("utf-8"))
            assert body_fu.get("cached", False) is False
            assert len(mock_llm.requests) > calls_after_cold

            # 4. Bump vault_index_version -> invalidates Semantic Cache automatically
            calls_before_bump = len(mock_llm.requests)
            server.bump_vault_index_epoch()
            req3 = urllib.request.Request(
                url=f"{server.base_url}/ask",
                data=json.dumps(
                    {
                        "question": "How does Dynamic Programming use a memoization table?",
                        "subject": "CS201",
                        "mode": "strict",
                        "agentic": False,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req3, timeout=15.0) as r3:
                body3 = json.loads(r3.read().decode("utf-8"))
            assert body3.get("cached", False) is False
            assert len(mock_llm.requests) > calls_before_bump
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# PART B — Layer 2 & 3: CAG (`cache_prompt`), SSE Streaming, Fast-Path Sources & Idle Timeout
# ---------------------------------------------------------------------------


def test_partb_stream_text_sends_cache_prompt_and_enforces_idle_token_timeout() -> None:
    # 1. Steady stream whose total duration > idle_timeout succeeds because gap between tokens < idle_timeout
    with _running_streaming_llama(
        stream_tokens=["Part 1 ", "Part 2 ", "Part 3 ", "Part 4"],
        token_delay_seconds=0.06,
    ) as mock_llm:
        client = LlamaServerClient(base_url=mock_llm.base_url)
        collected = list(
            client.stream_text(
                system_prompt="Static academic system prompt.",
                user_prompt="Follow-up question",
                history=[("user", "Initial question"), ("assistant", "Initial answer")],
                idle_timeout_seconds=0.25,
                max_tokens=2048,
            )
        )
        assert "".join(collected) == "Part 1 Part 2 Part 3 Part 4"
        assert len(mock_llm.requests) == 1
        assert mock_llm.requests[0]["cache_prompt"] is True
        assert mock_llm.requests[0]["stream"] is True
        assert mock_llm.requests[0]["max_tokens"] == 2048

    # 2. Stalled stream exceeding idle_timeout_seconds aborts promptly with LlamaRuntimeError
    with _running_streaming_llama(
        stream_tokens=["First ", "Second "],
        token_delay_seconds=0.01,
        stall_after_token_idx=1,
        stall_seconds=1.5,
    ) as stalled_llm:
        client = LlamaServerClient(base_url=stalled_llm.base_url)
        t0 = time.perf_counter()
        with pytest.raises(LlamaRuntimeError):
            list(
                client.stream_text(
                    system_prompt="Static prompt",
                    user_prompt="Question",
                    idle_timeout_seconds=0.25,
                )
            )
        elapsed = time.perf_counter() - t0
        assert elapsed < 1.1


def test_partb_sse_endpoint_emits_fast_path_sources_tokens_done_and_persists_session(tmp_path: Path) -> None:
    vault_root = tmp_path / "vault"
    (vault_root / "CS201").mkdir(parents=True, exist_ok=True)
    note = vault_root / "CS201" / "bellman_ford.md"
    note.write_text(
        "# Bellman-Ford Algorithm\n\n"
        "Bellman-Ford relaxes all edges V-1 times and detects negative weight cycles in O(VE) time.\n",
        encoding="utf-8",
    )
    db_path = init_db(tmp_path / "state" / "scholardesk.db")
    lancedb_dir = tmp_path / "state" / "lancedb"

    # Mock LLM waits 0.25s before emitting first token so we can verify `event: sources` arrives BEFORE tokens!
    stream_tokens = [
        "Bellman-Ford relaxes all edges V-1 times ",
        "with O(VE) complexity ",
        "[bellman_ford.md - Page 1].",
    ]
    with _running_streaming_llama(
        stream_tokens=stream_tokens,
        pre_first_token_delay=0.25,
        token_delay_seconds=0.02,
    ) as mock_llm:
        server = create_local_api_server(
            host="127.0.0.1",
            port=0,
            vault_root=vault_root,
            db_path=db_path,
            lancedb_dir=lancedb_dir,
            llm_url=mock_llm.base_url,
            min_threshold_x1000=300,
            allow_web_fetch=False,
        )
        from scholardesk.local_api import IndexRequest

        server._run_index_pipeline(IndexRequest(async_mode=False), job_id="idx_sse", raise_on_error=True)

        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            events = _read_sse_events(
                f"{server.base_url}/ask/stream",
                {
                    "question": "What is the time complexity of Bellman-Ford algorithm?",
                    "subject": "CS201",
                    "mode": "strict",
                    "agentic": False,
                },
            )
            names = [ev[0] for ev in events]
            assert names[0] == "sources"
            assert "token" in names
            assert names[-1] == "done"

            sources_ev, sources_data, sources_ts = events[0]
            first_tok_idx = names.index("token")
            first_tok_ts = events[first_tok_idx][2]

            # Fast-Path UI check: `event: sources` arrives well before first LLM token
            assert (first_tok_ts - sources_ts) >= 0.15
            assert len(sources_data["sources"]) >= 1
            assert sources_data["sources"][0]["filename"] == "bellman_ford.md"

            # Reconstructed streamed tokens match final answer
            streamed_text = "".join(data["delta"] for name, data, _ in events if name == "token")
            assert "O(VE)" in streamed_text

            done_payload = events[-1][1]
            assert done_payload["ok"] is True
            assert done_payload["answer"]["status"] == "GROUNDED"
            assert done_payload["session_id"] is not None

            # Verify SQLite chat session persistence after `event: done`
            chat_store = ChatSessionStore(db_path)
            msgs = chat_store.get_messages(done_payload["session_id"])
            assert len(msgs) == 2
            assert msgs[0].role == "user"
            assert msgs[1].role == "assistant"
            assert "O(VE)" in msgs[1].content
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
