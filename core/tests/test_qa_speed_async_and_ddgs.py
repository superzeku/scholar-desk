"""Phase 0 TDD tests for Q&A upgrades:
1. Unlimited web lookup (> 5 consecutive searches never hit a 5/5 quota cap).
2. Auto Web-First (ddgs) -> Local Qwen Offline Fallback in Zone 3 (while Zone 1 stays Lean 4 Fail-Closed).
3. Async background Q&A job API (POST /ask async_mode=True & POST /ask/jobs -> 202,
   GET /ask/status/{job_id} & GET /ask/jobs/{job_id}, POST /ask/cancel/{job_id}, concurrent /health < 1s).
4. Vault-versioned Q&A cache (< 50 ms repeat hit + auto-invalidation on Vault index update)
   and single-pass citation formatting guard (prevents wasted retries while keeping Fail-Closed).
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from scholardesk.db import init_db
from scholardesk.local_api import create_local_api_server
from scholardesk.qa_engine import GroundedQAEngine
from scholardesk.qa_system_prompt import build_qa_user_prompt
from scholardesk.rag_schemas import DocumentChunk
from scholardesk.retrieval import DeterministicHashEmbedder, HybridRetriever
from scholardesk.web_fetch import WebFetchClient, WebOfflineError


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, Any]]:
    data: bytes | None = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


class _ControllableMockLlama:
    """Loopback mock llama-server tracking call count, payloads, and optional artificial delay."""

    def __init__(self, responses: list[str], *, delay_seconds: float = 0.0) -> None:
        self._responses = list(responses)
        self._delay_seconds = delay_seconds
        self.payloads: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                raw = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw_in = self.rfile.read(length)
                parsed = json.loads(raw_in.decode("utf-8"))
                if parent._delay_seconds > 0:
                    time.sleep(parent._delay_seconds)
                with parent._lock:
                    idx = len(parent.payloads)
                    parent.payloads.append(parsed)
                content = parent._responses[min(idx, len(parent._responses) - 1)]
                body = {"choices": [{"index": 0, "message": {"role": "assistant", "content": content}}]}
                raw_out = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw_out)))
                self.end_headers()
                self.wfile.write(raw_out)

            def log_message(self, format: str, *args: object) -> None:
                return None

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._srv.daemon_threads = True
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._srv.server_address
        return f"http://{host}:{port}"

    @property
    def call_count(self) -> int:
        with self._lock:
            return len(self.payloads)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._thread.join(timeout=2.0)


@contextmanager
def _running_mock_llama(responses: list[str], *, delay_seconds: float = 0.0) -> Iterator[_ControllableMockLlama]:
    srv = _ControllableMockLlama(responses, delay_seconds=delay_seconds)
    srv.start()
    try:
        yield srv
    finally:
        srv.stop()


@contextmanager
def _running_api(
    tmp_path: Path,
    *,
    llm_url: str,
    allow_web_fetch: bool = True,
    web_fetcher: WebFetchClient | None = None,
) -> Iterator[tuple[Any, str, Path, Path]]:
    vault_root = tmp_path / "vault"
    vault_root.mkdir(parents=True, exist_ok=True)
    (vault_root / "_archive").mkdir(exist_ok=True)
    db_path = init_db(tmp_path / "state" / "scholardesk.db")
    lancedb_dir = tmp_path / "state" / "lancedb"

    server = create_local_api_server(
        host="127.0.0.1",
        port=0,
        vault_root=vault_root,
        db_path=db_path,
        lancedb_dir=lancedb_dir,
        llm_url=llm_url,
        min_threshold_x1000=450,
        allow_web_fetch=allow_web_fetch,
        web_fetcher=web_fetcher,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, server.base_url, vault_root, db_path
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 1. Unlimited Web Lookup (No 5/5 Cap)
# ---------------------------------------------------------------------------


def test_unlimited_web_lookup_exceeds_5_calls_without_quota_error(tmp_path: Path) -> None:
    """Calling web search 8 consecutive times in the same session MUST NOT hit any 5/5 limit."""
    calls: list[str] = []

    def _fake_ddgs(query: str, max_results: int, timeout_seconds: float) -> list[dict[str, Any]]:
        assert timeout_seconds <= 4.0
        calls.append(query)
        return [
            {
                "title": f"Result for {query}",
                "href": f"https://en.wikipedia.org/wiki/Item_{len(calls)}",
                "body": f"Verified summary snippet #{len(calls)} for {query}.",
            }
        ][:max_results]

    client = WebFetchClient(enabled=True, ddgs_search_fn=_fake_ddgs)
    for idx in range(1, 9):
        sources, remaining, clean_q = client.fetch(
            sanitized_query=f"Bellman Ford shortest path iteration {idx}",
            confirmed=True,
            session_id="sess-unlimited",
        )
        assert len(sources) == 1
        assert remaining is None
        assert "Bellman" in clean_q

    assert len(calls) == 8

    # Also verify HTTP POST /web/supplement succeeds 8 times in one session with 0 HTTP 429 errors
    with _running_mock_llama(["Tóm tắt ngắn gọn từ kết quả tìm kiếm Web."]) as mock_llm:
        with _running_api(tmp_path, llm_url=mock_llm.base_url, allow_web_fetch=True, web_fetcher=client) as (
            _srv,
            base_url,
            _vault_root,
            _db_path,
        ):
            for idx in range(1, 9):
                status, body = _http_json(
                    f"{base_url}/web/supplement",
                    method="POST",
                    payload={
                        "sanitized_query": f"Dijkstra graph algorithm {idx}",
                        "confirmed": True,
                        "session_id": "sess-http-unlimited",
                        "question": f"Dijkstra graph algorithm {idx}",
                        "missing_aspects": [],
                    },
                )
                assert status == 200, f"Unexpected status {status} on call #{idx}: {body}"
                assert body["label"] == "WEB_EXTERNAL_UNVERIFIED"
                assert body["remaining_quota"] is None


# ---------------------------------------------------------------------------
# 2. Automatic Web-First (ddgs) -> Local Qwen Offline Fallback in Zone 3
# ---------------------------------------------------------------------------


def test_auto_web_first_resolves_zone3_when_online_and_vault_insufficient(tmp_path: Path) -> None:
    """When Vault evidence is missing in hybrid mode, Zone 3 auto-runs ddgs without manual second request."""
    ddgs_queries: list[str] = []

    def _fake_ddgs_online(query: str, max_results: int, timeout_seconds: float) -> list[dict[str, Any]]:
        assert timeout_seconds <= 4.0
        ddgs_queries.append(query)
        return [
            {
                "title": "Attention Is All You Need",
                "href": "https://arxiv.org/abs/1706.03762",
                "body": "The Transformer relies entirely on self-attention mechanisms.",
            },
            {
                "title": "Transformer (deep learning)",
                "href": "https://en.wikipedia.org/wiki/Transformer_(deep_learning)",
                "body": "Introduced by Vaswani et al. in 2017 for sequence modeling.",
            },
        ][:max_results]

    fetcher = WebFetchClient(enabled=True, ddgs_search_fn=_fake_ddgs_online)

    with _running_mock_llama(["Transformer sử dụng cơ chế self-attention [arxiv.org]."]) as mock_llm:
        with _running_api(tmp_path, llm_url=mock_llm.base_url, allow_web_fetch=True, web_fetcher=fetcher) as (
            _srv,
            base_url,
            _vault_root,
            _db_path,
        ):
            # Strict mode MUST NOT call ddgs or Zone 3
            st_strict, body_strict = _http_json(
                f"{base_url}/ask",
                method="POST",
                payload={"question": "Transformer self-attention là gì?", "mode": "strict", "agentic": False},
            )
            assert st_strict == 200
            assert body_strict["answer"]["status"] == "REFUSED"
            assert body_strict["zone3_source"] == "none"
            assert body_strict["web_supplement"] is None
            assert ddgs_queries == []

            # Hybrid mode MUST preserve Zone 1 Lean 4 REFUSED AND automatically populate Zone 3 from ddgs
            st_hybrid, body_hybrid = _http_json(
                f"{base_url}/ask",
                method="POST",
                payload={"question": "Transformer self-attention là gì?", "mode": "hybrid", "agentic": False},
            )
            assert st_hybrid == 200
            assert body_hybrid["answer"]["status"] == "REFUSED"
            assert body_hybrid["zone3_source"] == "web"
            assert body_hybrid["web_supplement"] is not None
            assert body_hybrid["web_supplement"]["label"] == "WEB_EXTERNAL_UNVERIFIED"
            assert len(body_hybrid["web_supplement"]["sources"]) == 2
            assert body_hybrid["local_supplement"] is None
            assert len(ddgs_queries) == 1


def test_auto_offline_fallback_switches_zone3_to_local_qwen_without_extra_click(tmp_path: Path) -> None:
    """When ddgs raises network/timeout error, Zone 3 automatically falls back to Local AI (Qwen)."""

    def _fake_ddgs_offline(query: str, max_results: int, timeout_seconds: float) -> list[dict[str, Any]]:
        raise WebOfflineError("Simulated DNS failure / offline network")

    fetcher = WebFetchClient(enabled=True, ddgs_search_fn=_fake_ddgs_offline)

    fallback_reply = "Giải thích offline từ Qwen: Quicksort có độ phức tạp trung bình O(n log n)."
    with _running_mock_llama([fallback_reply]) as mock_llm:
        with _running_api(tmp_path, llm_url=mock_llm.base_url, allow_web_fetch=True, web_fetcher=fetcher) as (
            _srv,
            base_url,
            _vault_root,
            _db_path,
        ):
            status, body = _http_json(
                f"{base_url}/ask",
                method="POST",
                payload={"question": "Quicksort hoạt động như thế nào?", "mode": "hybrid", "agentic": False},
            )
            assert status == 200
            assert body["answer"]["status"] == "REFUSED"
            assert body["zone3_source"] == "local_offline_fallback"
            assert body["web_supplement"] is None
            assert body["local_supplement"] is not None
            assert body["local_supplement"]["label"] == "UNVERIFIED_LOCAL_AI"
            assert "Quicksort" in body["local_supplement"]["text"]
            assert body["zone3_fallback_reason"] is not None


# ---------------------------------------------------------------------------
# 3. Async Background Q&A Job API (202 Immediate + Polling + Concurrent /health)
# ---------------------------------------------------------------------------


def test_async_ask_job_returns_202_runs_in_background_and_delivers_result(tmp_path: Path) -> None:
    """POST /ask (async_mode=True) & GET /ask/status/{job_id} / GET /ask/jobs/{job_id} run off-thread."""

    def _fake_ddgs(query: str, max_results: int, timeout_seconds: float) -> list[dict[str, Any]]:
        return [{"title": "Graph Theory", "href": "https://en.wikipedia.org/wiki/Graph_theory", "body": "Graphs."}]

    fetcher = WebFetchClient(enabled=True, ddgs_search_fn=_fake_ddgs)

    with _running_mock_llama(["Bản tóm tắt từ Web cho Graph Theory."], delay_seconds=0.35) as mock_llm:
        with _running_api(tmp_path, llm_url=mock_llm.base_url, allow_web_fetch=True, web_fetcher=fetcher) as (
            _srv,
            base_url,
            _vault_root,
            _db_path,
        ):
            t0 = time.perf_counter()
            status, start_body = _http_json(
                f"{base_url}/ask",
                method="POST",
                payload={
                    "question": "Graph theory là gì?",
                    "mode": "hybrid",
                    "agentic": False,
                    "async_mode": True,
                },
            )
            submit_ms = (time.perf_counter() - t0) * 1000.0
            assert status == 202
            assert submit_ms < 500.0
            job_id = start_body["job_id"]
            assert isinstance(job_id, str) and job_id.startswith("ask_")
            assert start_body["status"] in ("queued", "running")

            # While background job is running, /health MUST respond in < 1s
            h_t0 = time.perf_counter()
            h_status, h_body = _http_json(f"{base_url}/health", method="GET")
            h_ms = (time.perf_counter() - h_t0) * 1000.0
            assert h_status == 200
            assert h_body["ok"] is True
            assert h_ms < 1000.0

            # Poll GET /ask/status/{job_id} and alias GET /ask/jobs/{job_id} until done
            deadline = time.perf_counter() + 10.0
            final_snap: dict[str, Any] = {}
            while time.perf_counter() < deadline:
                s_code, snap = _http_json(f"{base_url}/ask/status/{job_id}", method="GET")
                assert s_code == 200
                final_snap = snap
                if snap["status"] in ("done", "error", "cancelled"):
                    break
                time.sleep(0.05)

            assert final_snap["status"] == "done"
            assert final_snap["running"] is False
            assert final_snap["result"] is not None
            assert final_snap["result"]["zone3_source"] == "web"

            # Verify alias GET /ask/jobs/{job_id} still returns the completed result later
            alias_code, alias_snap = _http_json(f"{base_url}/ask/jobs/{job_id}", method="GET")
            assert alias_code == 200
            assert alias_snap["status"] == "done"
            assert alias_snap["result"]["zone3_source"] == "web"


# ---------------------------------------------------------------------------
# 4. Vault-Versioned Q&A Cache (< 50 ms Repeat Hit + Auto-Invalidation)
#    & Citation Formatting Guard (Prevents Avoidable Retry Cycles)
# ---------------------------------------------------------------------------


def test_qa_cache_hits_under_50ms_and_invalidates_on_vault_index_change(tmp_path: Path) -> None:
    """Repeat normalized query hits Q&A cache in < 50ms (0 LLM calls) and invalidates when Vault updates."""
    doc_sha = "a" * 64
    chunk = DocumentChunk(
        chunk_id="aaaaaaaaaaaaaaaa_p1_c0",
        file_sha256=doc_sha,
        rel_path="CS201/bellman_ford.md",
        filename="bellman_ford.md",
        subject="CS201",
        doc_type="notes",
        page_number=1,
        page_start=1,
        page_end=1,
        chunk_index=0,
        char_offset=0,
        text="Bellman-Ford computes shortest paths with negative edge weights in O(VE) time.",
    )
    grounded_json = json.dumps(
        {
            "answer_markdown": "Bellman-Ford runs in O(VE) time [bellman_ford.md - Page 1].",
            "citations": [
                {
                    "chunk_id": chunk.chunk_id,
                    "filename": chunk.filename,
                    "rel_path": chunk.rel_path,
                    "page_number": 1,
                    "page_start": 1,
                    "page_end": 1,
                    "quote_span": "Bellman-Ford computes shortest paths with negative edge weights",
                }
            ],
            "confidence": 0.92,
            "refusal_reason": None,
            "status": "GROUNDED",
            "subject": "CS201",
        }
    )

    with _running_mock_llama([grounded_json], delay_seconds=0.12) as mock_llm:
        with _running_api(tmp_path, llm_url=mock_llm.base_url, allow_web_fetch=False) as (
            srv,
            base_url,
            vault_root,
            _db_path,
        ):
            srv.retriever.index_chunks([chunk])

            # Cold request
            t_cold0 = time.perf_counter()
            st1, body1 = _http_json(
                f"{base_url}/ask",
                method="POST",
                payload={"question": "Bellman-Ford complexity?", "subject": "CS201", "agentic": False},
            )
            cold_ms = (time.perf_counter() - t_cold0) * 1000.0
            assert st1 == 200
            assert body1["answer"]["status"] == "GROUNDED"
            assert body1["cache_hit"] is False
            assert mock_llm.call_count == 1
            assert cold_ms >= 100.0

            # Warm normalized repeat request (different casing/whitespace) -> MUST hit cache < 50 ms
            t_hit0 = time.perf_counter()
            st2, body2 = _http_json(
                f"{base_url}/ask",
                method="POST",
                payload={"question": "  bellman-ford   COMPLEXITY? ", "subject": "CS201", "agentic": False},
            )
            hit_ms = (time.perf_counter() - t_hit0) * 1000.0
            assert st2 == 200
            assert body2["answer"]["status"] == "GROUNDED"
            assert body2["cache_hit"] is True
            assert hit_ms < 50.0, f"Expected cached Q&A hit < 50 ms, got {hit_ms:.2f} ms"
            assert mock_llm.call_count == 1

            # Update Vault via POST /index -> MUST auto-invalidate cache
            new_doc = vault_root / "CS201" / "dijkstra_notes.md"
            new_doc.parent.mkdir(parents=True, exist_ok=True)
            new_doc.write_text("# Dijkstra\nDijkstra finds shortest paths with non-negative weights.", encoding="utf-8")
            idx_st, idx_body = _http_json(
                f"{base_url}/index",
                method="POST",
                payload={"async_mode": False},
            )
            assert idx_st == 200
            assert idx_body["indexed_count"] >= 1

            st3, body3 = _http_json(
                f"{base_url}/ask",
                method="POST",
                payload={"question": "Bellman-Ford complexity?", "subject": "CS201", "agentic": False},
            )
            assert st3 == 200
            assert body3["cache_hit"] is False
            assert mock_llm.call_count == 2


def test_citation_formatting_guard_avoids_wasted_retries_on_harmless_variants(tmp_path: Path) -> None:
    """Vietnamese 'Trang X' / comma / lead-in colon variants normalize on Cycle 1 without wasting retries."""
    vault_root = tmp_path / "vault"
    vault_root.mkdir(parents=True, exist_ok=True)
    retriever = HybridRetriever(
        lancedb_dir=tmp_path / "state" / "lancedb",
        vault_root=vault_root,
        embedder=DeterministicHashEmbedder(dim=128),
    )
    chunk = DocumentChunk(
        chunk_id="cccccccccccccccc_p7_c0",
        file_sha256="c" * 64,
        rel_path="CS201/lectures/CS201_Graphs.pdf",
        filename="CS201_Graphs.pdf",
        subject="CS201",
        doc_type="lecture",
        page_number=7,
        page_start=7,
        page_end=7,
        chunk_index=0,
        char_offset=0,
        text="Bellman-Ford relaxes all edges |V|-1 times to detect negative weight cycles.",
    )
    retriever.index_chunks([chunk])

    # Prompt MUST include exact copyable `citation_tag` in [RETRIEVED_CHUNKS]
    hits = retriever.search("Bellman-Ford", subject="CS201", top_k=3)
    user_prompt = build_qa_user_prompt(subject="CS201", question="Bellman-Ford?", hits=hits)
    assert '"citation_tag": "[CS201_Graphs.pdf - Page 7]"' in user_prompt

    # Model writes lead-in paragraph ending with ':' + Vietnamese '[CS201_Graphs.pdf - Trang 7]'
    vietnamese_variant_payload = json.dumps(
        {
            "answer_markdown": (
                "Dựa trên tài liệu đã truy xuất, thuật toán hoạt động như sau:\n\n"
                "- Bellman-Ford lặp nới lỏng tất cả các cạnh |V|-1 lần để phát hiện chu trình âm "
                "[CS201_Graphs.pdf - Trang 7]."
            ),
            "citations": [
                {
                    "chunk_id": chunk.chunk_id,
                    "filename": chunk.filename,
                    "rel_path": chunk.rel_path,
                    "page_number": 7,
                    "page_start": 7,
                    "page_end": 7,
                    "quote_span": "Bellman-Ford relaxes all edges |V|-1 times",
                }
            ],
            "confidence": 0.90,
            "refusal_reason": None,
            "status": "GROUNDED",
            "subject": "CS201",
        },
        ensure_ascii=False,
    )

    with _running_mock_llama([vietnamese_variant_payload]) as mock_llm:
        engine = GroundedQAEngine(retriever=retriever, llm_url=mock_llm.base_url)
        result = engine.ask("Bellman-Ford hoạt động thế nào?", subject="CS201")

    assert result.answer.status == "GROUNDED"
    assert result.trace.cycles_used == 1
    assert mock_llm.call_count == 1
    assert mock_llm.payloads[0]["cache_prompt"] is True
    assert "[CS201_Graphs.pdf - Page 7]" in result.answer.answer_markdown


def test_ddgs_region_selection_avoids_invalid_wt_wikipedia_host() -> None:
    """Regression: ddgs Wikipedia engine splits region on '-'; NEVER emit invalid 'wt-wt'."""
    from scholardesk.web_fetch import _select_ddgs_region

    en_region = _select_ddgs_region("QuickSort average complexity")
    vi_region = _select_ddgs_region("Thuật toán tìm đường đi ngắn nhất")

    assert en_region == "us-en"
    assert vi_region == "vn-vi"
    assert en_region.split("-")[1] != "wt"
    assert vi_region.split("-")[1] != "wt"
