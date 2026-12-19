"""Deterministic unit & integration tests for Stage 5: Bounded Agentic RAG.

Covers all 6 required scenarios (0 network downloads, 100% loopback/offline):
1. Fast-path routing (single-concept question -> mode='fast', iterations=1, 0 planner LLM calls)
2. Multi-part decomposition & chunk deduplication (comparative/multi-part -> mode='agentic',
   <= 3 sub-queries, duplicate chunk_id keeps highest score)
3. Corrective retry triggering + hard <= 2 round cap (empty/weak round 1 -> rewrite + round 2,
   never exceeds 2 retrieval rounds even when round 2 is still empty)
4. Malformed LLM JSON & offline LLM safe fallback during planning/rewriting (never crashes)
5. Strict LeanGroundingVerifier enforcement / fail-closed REFUSED on hallucinated citation or weak score
6. POST /ask HTTP integration returning `agent_trace` (default agentic=True and agentic=False)
"""

from __future__ import annotations

import json
import socket
import threading
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from scholardesk.agentic_rag import (
    MAX_RETRIEVAL_ROUNDS,
    MAX_SUB_QUERIES,
    BoundedAgenticRetriever,
    classify_query_route,
    deduplicate_hits,
)
from scholardesk.db import init_db
from scholardesk.llm_runtime import LlamaServerClient
from scholardesk.local_api import create_local_api_server
from scholardesk.qa_engine import GroundedQAEngine, GroundingGate
from scholardesk.rag_schemas import DocumentChunk, RetrievalHit
from scholardesk.reranker import (
    DEFAULT_LIVE_GROUNDING_THRESHOLD_X1000,
    LeanGroundingVerifier,
    LexicalOverlapReranker,
)
from scholardesk.retrieval import DeterministicHashEmbedder, HybridRetriever


def _make_hit(
    chunk_id: str,
    *,
    subject: str = "CS201",
    rel_path: str = "CS201/lectures/CS201_Graphs.pdf",
    filename: str = "CS201_Graphs.pdf",
    page_start: int = 1,
    page_end: int = 1,
    text: str = "Dijkstra uses a min-priority queue for non-negative edge weights.",
    rrf_score: float = 0.032,
    rerank_score: float | None = 0.85,
) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk_id,
        file_sha256="a" * 64,
        rel_path=rel_path,
        filename=filename,
        subject=subject,
        doc_type="lecture",
        page_number=page_start,
        page_start=page_start,
        page_end=page_end,
        text=text,
        vector_score=0.75,
        bm25_score=2.5,
        rrf_score=rrf_score,
        rerank_score=rerank_score,
    )


class _ScriptedRetriever:
    """Deterministic fake retriever recording every (query, subject, top_k) call."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[tuple[str, str, int]] = []

    def search(self, query: str, *, subject: str, top_k: int = 5) -> list[RetrievalHit]:
        self.calls.append((query, subject, top_k))
        return list(self._handler(query, subject, top_k, len(self.calls)))


class _MockLoopbackLLM:
    """In-process 127.0.0.1 mock llama-server returning scripted completion contents."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.payloads: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                with parent._lock:
                    idx = len(parent.payloads)
                    parent.payloads.append(payload)
                content = parent._responses[min(idx, len(parent._responses) - 1)]
                body = json.dumps(
                    {"choices": [{"index": 0, "message": {"role": "assistant", "content": content}}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return None

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=3.0)


@contextmanager
def _running_mock_llm(responses: list[str]) -> Iterator[_MockLoopbackLLM]:
    srv = _MockLoopbackLLM(responses)
    srv.start()
    try:
        yield srv
    finally:
        srv.stop()


def _closed_loopback_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    return f"http://127.0.0.1:{port}"


# ---------------------------------------------------------------------------
# 1. Fast-Path Routing
# ---------------------------------------------------------------------------


def test_fast_path_routing_single_concept_uses_one_round_and_zero_planner_calls() -> None:
    mode, _note = classify_query_route("Thuật toán Dijkstra là gì?")
    assert mode == "fast"

    hit = _make_hit("c_dijkstra_1", rerank_score=0.91)
    retriever = _ScriptedRetriever(lambda q, s, k, n: [hit])

    with _running_mock_llm(['{"sub_queries": ["should not be called"]}']) as llm:
        client = LlamaServerClient(base_url=llm.base_url)
        orchestrator = BoundedAgenticRetriever(retriever=retriever, client=client)
        result = orchestrator.retrieve("Thuật toán Dijkstra là gì?", subject="CS201", top_k=5)

        assert result.agent_trace.mode == "fast"
        assert result.agent_trace.iterations == 1
        assert result.agent_trace.rewritten is False
        assert len(result.hits) == 1
        assert result.hits[0].chunk_id == "c_dijkstra_1"
        assert len(retriever.calls) == 1
        assert len(llm.payloads) == 0
        assert [s.step_type for s in result.agent_trace.steps] == ["route", "retrieve", "evaluate"]


# ---------------------------------------------------------------------------
# 2. Multi-Part Decomposition & Chunk Deduplication
# ---------------------------------------------------------------------------


def test_agentic_decomposition_caps_subqueries_and_deduplicates_by_highest_score() -> None:
    question = "So sánh thuật toán Dijkstra và Bellman-Ford về độ phức tạp?"
    mode, _note = classify_query_route(question)
    assert mode == "agentic"

    # Scripted planner returns 3 sub-queries (bilingual expansion).
    planner_json = json.dumps(
        {
            "sub_queries": [
                "Dijkstra shortest path time complexity",
                "Bellman-Ford negative weights complexity",
                "So sánh Dijkstra Bellman-Ford",
            ]
        }
    )

    def _search(query: str, subject: str, top_k: int, call_num: int) -> list[RetrievalHit]:
        assert subject == "CS201"
        if call_num == 1:
            return [
                _make_hit("shared_chunk", rrf_score=0.020, rerank_score=0.60),
                _make_hit("dijkstra_chunk", rrf_score=0.030, rerank_score=0.82),
            ]
        if call_num == 2:
            return [
                # Duplicate chunk_id with higher rerank_score -> must win deduplication!
                _make_hit("shared_chunk", rrf_score=0.035, rerank_score=0.94),
                _make_hit("bellman_chunk", rrf_score=0.028, rerank_score=0.79),
            ]
        return [_make_hit("shared_chunk", rrf_score=0.015, rerank_score=0.50)]

    retriever = _ScriptedRetriever(_search)
    with _running_mock_llm([planner_json]) as llm:
        client = LlamaServerClient(base_url=llm.base_url)
        orchestrator = BoundedAgenticRetriever(retriever=retriever, client=client)
        result = orchestrator.retrieve(question, subject="CS201", top_k=5)

        assert result.agent_trace.mode == "agentic"
        assert result.agent_trace.iterations == 1
        assert result.agent_trace.rewritten is False
        assert len(retriever.calls) <= MAX_SUB_QUERIES
        assert len(retriever.calls) == 3

        ids = [h.chunk_id for h in result.hits]
        assert ids == ["shared_chunk", "dijkstra_chunk", "bellman_chunk"]
        assert result.hits[0].rerank_score == 0.94
        assert [s.step_type for s in result.agent_trace.steps] == [
            "route",
            "decompose",
            "retrieve",
            "evaluate",
        ]


def test_deduplicate_hits_unit_keeps_highest_score() -> None:
    low = _make_hit("dup_1", rrf_score=0.01, rerank_score=0.40)
    high = _make_hit("dup_1", rrf_score=0.03, rerank_score=0.88)
    other = _make_hit("other_2", rrf_score=0.02, rerank_score=0.70)
    merged = deduplicate_hits([[low, other], [high]], top_k=5)
    assert [h.chunk_id for h in merged] == ["dup_1", "other_2"]
    assert merged[0].rerank_score == 0.88


# ---------------------------------------------------------------------------
# 3. Corrective Retry Triggering + Hard <= 2 Round Cap
# ---------------------------------------------------------------------------


def test_corrective_retry_recovers_on_round_2_and_caps_at_max_2_rounds() -> None:
    rewrite_json = json.dumps({"sub_queries": ["priority queue shortest path relaxation"]})
    recovered_hit = _make_hit("recovered_1", rrf_score=0.031, rerank_score=0.86)

    def _search_recover(query: str, subject: str, top_k: int, call_num: int) -> list[RetrievalHit]:
        if call_num == 1:
            return []  # Round 1 yields 0 chunks -> triggers rewrite
        return [recovered_hit]

    retriever = _ScriptedRetriever(_search_recover)
    with _running_mock_llm([rewrite_json]) as llm:
        client = LlamaServerClient(base_url=llm.base_url)
        orchestrator = BoundedAgenticRetriever(retriever=retriever, client=client)
        result = orchestrator.retrieve("Giải thích hàng đợi ưu tiên?", subject="CS201", top_k=5)

        assert result.agent_trace.iterations == 2
        assert result.agent_trace.rewritten is True
        assert [h.chunk_id for h in result.hits] == ["recovered_1"]
        assert [s.step_type for s in result.agent_trace.steps] == [
            "route",
            "retrieve",
            "evaluate",
            "rewrite",
            "retrieve",
            "evaluate",
        ]

    # Even if round 2 STILL returns 0 hits, hard cap MUST stop at MAX_RETRIEVAL_ROUNDS == 2.
    empty_retriever = _ScriptedRetriever(lambda q, s, k, n: [])
    with _running_mock_llm([rewrite_json]) as llm2:
        client2 = LlamaServerClient(base_url=llm2.base_url)
        orchestrator2 = BoundedAgenticRetriever(retriever=empty_retriever, client=client2)
        result2 = orchestrator2.retrieve("Chủ đề không có trong tài liệu?", subject="CS201", top_k=5)

        assert result2.agent_trace.iterations == MAX_RETRIEVAL_ROUNDS
        assert result2.agent_trace.rewritten is True
        assert result2.hits == []
        assert len(empty_retriever.calls) == 2


# ---------------------------------------------------------------------------
# 4. Malformed LLM JSON & Offline LLM Safe Fallback
# ---------------------------------------------------------------------------


def test_malformed_json_and_offline_llm_fallback_safely_without_raising() -> None:
    hit = _make_hit("fallback_chunk", rrf_score=0.03, rerank_score=0.81)
    question = "Compare BFS and DFS traversal strategies?"

    # Case A: Malformed JSON from local LLM during planning
    retriever_a = _ScriptedRetriever(lambda q, s, k, n: [hit])
    with _running_mock_llm(["{not valid json at all!!!"]) as bad_llm:
        client = LlamaServerClient(base_url=bad_llm.base_url)
        orchestrator = BoundedAgenticRetriever(retriever=retriever_a, client=client)
        res_a = orchestrator.retrieve(question, subject="CS201", top_k=5)

        assert res_a.agent_trace.mode == "agentic"
        assert res_a.agent_trace.iterations == 1
        assert len(res_a.hits) == 1
        assert len(retriever_a.calls) >= 1

    # Case B: Completely offline local LLM during planning + rewriting
    retriever_b = _ScriptedRetriever(lambda q, s, k, n: [])
    offline_client = LlamaServerClient(base_url=_closed_loopback_url(), timeout_seconds=1.0)
    orchestrator_b = BoundedAgenticRetriever(retriever=retriever_b, client=offline_client)
    res_b = orchestrator_b.retrieve(question, subject="CS201", top_k=5)

    assert res_b.agent_trace.mode == "agentic"
    assert res_b.agent_trace.iterations == MAX_RETRIEVAL_ROUNDS
    assert res_b.agent_trace.rewritten is True
    assert res_b.hits == []


# ---------------------------------------------------------------------------
# 5. Strict LeanGroundingVerifier Enforcement / Fail-Closed REFUSED
# ---------------------------------------------------------------------------


def test_agentic_qa_enforces_lean_grounding_verifier_and_fails_closed_on_hallucination() -> None:
    hit = _make_hit(
        "aaaaaaaaaaaaaaaa_p1_c0",
        rel_path="CS201/lectures/CS201_Graphs.pdf",
        filename="CS201_Graphs.pdf",
        page_start=1,
        page_end=1,
        rrf_score=0.033,
        rerank_score=0.92,
    )
    retriever = _ScriptedRetriever(lambda q, s, k, n: [hit])

    # Hallucinated chunk_id in LLM synthesis output -> MUST fail-closed to REFUSED!
    hallucinated_answer = json.dumps(
        {
            "answer_markdown": "Dijkstra runs in O(E log V) [CS201_Graphs.pdf - Page 1].",
            "citations": [
                {
                    "chunk_id": "hallucinated_chunk_999",
                    "filename": "CS201_Graphs.pdf",
                    "rel_path": "CS201/lectures/CS201_Graphs.pdf",
                    "page_number": 1,
                    "page_start": 1,
                    "page_end": 1,
                    "quote_span": "Dijkstra uses a min-priority queue",
                }
            ],
            "confidence": 0.9,
            "refusal_reason": None,
            "status": "GROUNDED",
            "subject": "CS201",
        }
    )

    lean_verifier = LeanGroundingVerifier(min_threshold_x1000=650)
    gate = GroundingGate(external_verifier=lean_verifier)

    with _running_mock_llm([hallucinated_answer]) as llm:
        engine = GroundedQAEngine(
            retriever=retriever,
            llm_url=llm.base_url,
            gate=gate,
            max_cycles=1,
        )
        result = engine.ask("Dijkstra là gì?", subject="CS201", agentic=True)

        assert result.answer.status == "REFUSED"
        assert result.answer.citations == []
        assert result.answer.refusal_reason is not None
        assert result.agent_trace is not None
        assert result.agent_trace.mode == "fast"
        assert "hybrid_search" in result.trace.events
        assert result.trace.events.index("hybrid_search") < result.trace.events.index("llm_complete")


# ---------------------------------------------------------------------------
# 6. POST /ask HTTP Integration Returning `agent_trace`
# ---------------------------------------------------------------------------


def _http_post_json(url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=15.0) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


def test_local_api_post_ask_returns_agent_trace_over_http(tmp_path: Path) -> None:
    vault_root = tmp_path / "vault"
    vault_root.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "data" / "scholardesk.db"
    lancedb_dir = tmp_path / "data" / "lancedb"
    init_db(db_path)

    retriever = HybridRetriever(lancedb_dir=lancedb_dir, embedder=DeterministicHashEmbedder())
    chunk = DocumentChunk(
        chunk_id="cccccccccccccccc_p1_c0",
        file_sha256="c" * 64,
        rel_path="CS201/CS201_Graphs.txt",
        filename="CS201_Graphs.txt",
        subject="CS201",
        doc_type="lecture",
        page_number=1,
        page_start=1,
        page_end=1,
        chunk_index=0,
        char_offset=0,
        text="Dijkstra shortest path algorithm uses a min-priority queue for non-negative edge weights.",
    )
    retriever.index_chunks([chunk])

    grounded_json = json.dumps(
        {
            "answer_markdown": (
                "Dijkstra shortest path algorithm uses a min-priority queue "
                "[CS201_Graphs.txt - Page 1]."
            ),
            "citations": [
                {
                    "chunk_id": chunk.chunk_id,
                    "filename": chunk.filename,
                    "rel_path": chunk.rel_path,
                    "page_number": 1,
                    "page_start": 1,
                    "page_end": 1,
                    "quote_span": "Dijkstra shortest path algorithm uses a min-priority queue",
                }
            ],
            "confidence": 0.93,
            "refusal_reason": None,
            "status": "GROUNDED",
            "subject": "CS201",
        }
    )

    with _running_mock_llm([grounded_json]) as llm:
        server = create_local_api_server(
            host="127.0.0.1",
            port=0,
            vault_root=vault_root,
            db_path=db_path,
            lancedb_dir=lancedb_dir,
            llm_url=llm.base_url,
            embedder=DeterministicHashEmbedder(),
            reranker=LexicalOverlapReranker(),
            min_threshold_x1000=100,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address
            api_base = f"http://{host}:{port}"

            # Default POST /ask has agentic=True and returns structured agent_trace
            status, body = _http_post_json(
                f"{api_base}/ask",
                {
                    "question": "Dijkstra shortest path priority queue?",
                    "subject": "CS201",
                    "top_k": 5,
                },
            )
            assert status == 200
            assert body["ok"] is True
            assert body["answer"]["status"] == "GROUNDED"
            assert body["agent_trace"] is not None
            assert body["agent_trace"]["mode"] == "fast"
            assert body["agent_trace"]["iterations"] == 1
            assert len(body["agent_trace"]["steps"]) >= 3

            # Explicit agentic=False returns agent_trace=None (backwards-compatible)
            status2, body2 = _http_post_json(
                f"{api_base}/ask",
                {
                    "question": "Dijkstra shortest path priority queue?",
                    "subject": "CS201",
                    "top_k": 5,
                    "agentic": False,
                },
            )
            assert status2 == 200
            assert body2["ok"] is True
            assert body2["agent_trace"] is None
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3.0)


# ---------------------------------------------------------------------------
# 7. Threshold Alignment, Pre-Synthesis Short-Circuit & Retrieval Reuse/Cache
# ---------------------------------------------------------------------------


def test_threshold_alignment_triggers_corrective_retry_when_round1_below_grounding_threshold() -> None:
    """Hits scoring 0.596 against min_threshold_x1000=650 MUST trigger rewrite instead of false pass."""
    weak_hit = _make_hit(
        "vn_dp_weak",
        rel_path="algorithms/quy-hoach-dong.doc",
        filename="quy-hoach-dong.doc",
        rrf_score=0.032,
        rerank_score=0.596,
    )
    strong_hit = _make_hit(
        "vn_dp_strong",
        rel_path="algorithms/quy-hoach-dong.doc",
        filename="quy-hoach-dong.doc",
        rrf_score=0.033,
        rerank_score=0.84,
    )

    def _search(query: str, subject: str, top_k: int, call_num: int) -> list[RetrievalHit]:
        return [weak_hit] if call_num == 1 else [strong_hit]

    retriever = _ScriptedRetriever(_search)
    rewrite_json = json.dumps({"sub_queries": ["dynamic programming quy hoach dong optimal substructure"]})

    with _running_mock_llm([rewrite_json]) as llm:
        client = LlamaServerClient(base_url=llm.base_url)
        orchestrator = BoundedAgenticRetriever(
            retriever=retriever,
            client=client,
            min_threshold_x1000=650,
        )
        result = orchestrator.retrieve("Quy hoạch động là gì?", subject="algorithms", top_k=5)

        assert result.agent_trace.iterations == 2
        assert result.agent_trace.rewritten is True
        assert result.hits[0].chunk_id == "vn_dp_strong"
        assert [s.step_type for s in result.agent_trace.steps] == [
            "route",
            "retrieve",
            "evaluate",
            "rewrite",
            "retrieve",
            "evaluate",
        ]


def test_score_below_threshold_short_circuits_before_llm_synthesis() -> None:
    """When retrieved hits remain below Lean threshold, 0 synthesis LLM calls are made."""
    weak_hit = _make_hit(
        "weak_only_1",
        rel_path="algorithms/quy-hoach-dong.doc",
        filename="quy-hoach-dong.doc",
        rrf_score=0.031,
        rerank_score=0.35,
    )
    retriever = _ScriptedRetriever(lambda q, s, k, n: [weak_hit])
    lean_verifier = LeanGroundingVerifier(min_threshold_x1000=DEFAULT_LIVE_GROUNDING_THRESHOLD_X1000)
    gate = GroundingGate(external_verifier=lean_verifier)

    # First call (if agentic=True) is only the rewrite call; synthesis MUST NEVER be invoked!
    rewrite_json = json.dumps({"sub_queries": ["broadened dynamic programming query"]})
    with _running_mock_llm([rewrite_json]) as llm:
        # 1) Non-agentic path: strictly 0 LLM calls total
        engine_direct = GroundedQAEngine(
            retriever=retriever,
            llm_url=llm.base_url,
            gate=gate,
            max_cycles=3,
        )
        res_direct = engine_direct.ask("Quy hoạch động là gì?", subject="algorithms", agentic=False)
        assert res_direct.answer.status == "REFUSED"
        assert res_direct.trace.cycles_used == 0
        assert "llm_complete" not in res_direct.trace.events
        assert res_direct.answer.refusal_reason is not None
        assert "SCORE_BELOW_THRESHOLD" in res_direct.answer.refusal_reason
        assert len(llm.payloads) == 0

        # 2) Agentic path: 1 rewrite LLM call allowed, 0 synthesis LLM calls, transparent verify step
        res_agentic = engine_direct.ask("Quy hoạch động là gì?", subject="algorithms", agentic=True)
        assert res_agentic.answer.status == "REFUSED"
        assert res_agentic.trace.cycles_used == 0
        assert "llm_complete" not in res_agentic.trace.events
        assert res_agentic.answer.refusal_reason is not None
        assert "SCORE_BELOW_THRESHOLD" in res_agentic.answer.refusal_reason
        assert len(llm.payloads) == 1  # Only rewrite call; 0 synthesis calls
        assert res_agentic.agent_trace is not None
        assert res_agentic.agent_trace.rewritten is True
        assert res_agentic.agent_trace.steps[-1].step_type == "verify"


def test_calibrated_live_threshold_accepts_bilingual_hits_around_0_55() -> None:
    """Calibrated live threshold (450/1000) allows valid Vietnamese/bilingual ~0.55-0.60 hits."""
    assert DEFAULT_LIVE_GROUNDING_THRESHOLD_X1000 == 450
    vn_hit = _make_hit(
        "vn_dp_valid",
        rel_path="algorithms/quy-hoach-dong.doc",
        filename="quy-hoach-dong.doc",
        rrf_score=0.032,
        rerank_score=0.556,
    )
    verifier = LeanGroundingVerifier(min_threshold_x1000=DEFAULT_LIVE_GROUNDING_THRESHOLD_X1000)
    gate = GroundingGate(external_verifier=verifier)
    ok, _top, reason = gate.check_retrieval([vn_hit])
    assert ok is True
    assert reason is None


def test_hybrid_retriever_query_embedding_lru_cache_and_persistent_table_reuse(tmp_path: Path) -> None:
    """Verify query embedding LRU cache hits, persistent table handle reuse, and warm_up()."""

    class _CountingEmbedder(DeterministicHashEmbedder):
        def __init__(self) -> None:
            super().__init__()
            self.query_calls = 0

        def embed_query(self, text: str) -> list[float]:
            self.query_calls += 1
            return super().embed_query(text)

    embedder = _CountingEmbedder()
    retriever = HybridRetriever(
        lancedb_dir=tmp_path / "lancedb",
        embedder=embedder,
        embedding_cache_size=32,
    )
    chunk = DocumentChunk(
        chunk_id="dddddddddddddddd_p1_c0",
        file_sha256="d" * 64,
        rel_path="algorithms/quy-hoach-dong.doc",
        filename="quy-hoach-dong.doc",
        subject="algorithms",
        doc_type="lecture",
        page_number=1,
        page_start=1,
        page_end=1,
        chunk_index=0,
        char_offset=0,
        text="Quy hoạch động (Dynamic Programming) chia bài toán thành các bài toán con gối nhau.",
    )
    retriever.index_chunks([chunk])

    warmup_report = retriever.warm_up(reranker=LexicalOverlapReranker())
    assert warmup_report["table_loaded"] is True
    assert warmup_report["bm25_warmed"] is True
    assert warmup_report["embedder_warmed"] is True
    assert warmup_report["reranker_warmed"] is True

    table_before = retriever._open_table_if_exists()
    calls_before = embedder.query_calls

    hits1 = retriever.search("Quy hoạch động là gì?", subject="algorithms", top_k=5)
    hits2 = retriever.search("  Quy   hoạch động là gì?  ", subject="algorithms", top_k=5)
    table_after = retriever._open_table_if_exists()

    assert len(hits1) == 1
    assert len(hits2) == 1
    assert hits1[0].chunk_id == hits2[0].chunk_id
    # Persistent LanceDB table handle reused (exact same object identity)
    assert table_before is table_after
    # Repeated normalized query hit the in-memory LRU cache (only 1 embed_query call)
    assert embedder.query_calls - calls_before == 1
    cache_info = retriever.embedding_cache_info()
    assert cache_info["hits"] >= 1
    assert cache_info["misses"] >= 1
    assert cache_info["size"] >= 1
