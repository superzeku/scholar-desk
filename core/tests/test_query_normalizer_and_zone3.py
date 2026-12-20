"""Phase 0 (RED -> GREEN) tests for the 4-part precision & speed upgrade:
1. 2-layer Smart Input Preprocessor (`query_normalizer.py`):
   - Typo / missing-diacritics correction & disambiguation (`quy hoach dong co diem yeu gi`)
   - Ultra-short prompt expansion (`katakana`, `DP`)
   - Fast-path skip (< 5ms, 0 LLM calls) for already clear, punctuated queries (> 5 words)
   - Graceful Layer-1 degradation when llama-server is offline, times out, or emits invalid JSON
   - Privacy invariant: `web_search_query` NEVER leaks Vault filenames, local paths, or PII
2. Non-blocking executor shutdown & bounded wall-clock timeouts in `web_fetch.py` + per-stage telemetry.
3. Intent-preserving outbound search queries + Zone 3 anti-misattribution prompt in `qa_engine.py`.
4. `/ask` HTTP metadata exposure (`raw_question`, `normalized_question`, `query_rewritten`,
   `normalize_ms`, `stage_timings`).
"""

from __future__ import annotations

import json
import socket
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
from scholardesk.qa_engine import WEB_SUMMARY_SYSTEM_PROMPT, summarize_web_sources_locally
from scholardesk.query_normalizer import normalize_query
from scholardesk.rag_schemas import WebSource
from scholardesk.web_fetch import (
    MAX_OUTBOUND_KEYWORDS,
    MAX_OUTBOUND_QUERY_CHARS,
    WebFetchClient,
    fetch_clean_pages,
    sanitize_outbound_query,
)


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


def _closed_loopback_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


class _MockLlamaSequenceServer:
    """Loopback mock llama-server returning scripted replies with optional delay."""

    def __init__(self, replies: list[str], *, delay_seconds: float = 0.0) -> None:
        self._replies = list(replies)
        self._delay = delay_seconds
        self.requests: list[dict[str, Any]] = []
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
                parsed = json.loads(self.rfile.read(length).decode("utf-8"))
                if parent._delay > 0:
                    time.sleep(parent._delay)
                with parent._lock:
                    idx = len(parent.requests)
                    parent.requests.append(parsed)
                reply = parent._replies[min(idx, len(parent._replies) - 1)]
                body = {"choices": [{"index": 0, "message": {"role": "assistant", "content": reply}}]}
                raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except OSError:
                    pass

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
def _running_mock_llama(replies: list[str], *, delay_seconds: float = 0.0) -> Iterator[_MockLlamaSequenceServer]:
    srv = _MockLlamaSequenceServer(replies, delay_seconds=delay_seconds)
    srv.start()
    try:
        yield srv
    finally:
        srv.stop()


# ---------------------------------------------------------------------------
# 1. Smart Input Preprocessor (`query_normalizer.py`)
# ---------------------------------------------------------------------------


def test_query_normalizer_rewrites_unaccented_vietnamese_and_disambiguates_dp() -> None:
    llm_json = json.dumps(
        {
            "normalized_question": "Thuật toán quy hoạch động (Dynamic Programming) có điểm yếu gì?",
            "web_search_query": "quy hoạch động dynamic programming điểm yếu nhược điểm",
        },
        ensure_ascii=False,
    )
    raw = "quy hoach dong co diem yeu gi"
    with _running_mock_llama([llm_json]) as mock_llm:
        res = normalize_query(raw, llm_url=mock_llm.base_url)

    assert res.raw_question == raw
    assert res.query_rewritten is True
    assert res.rewrite_llm_called is True
    assert "Dynamic Programming" in res.normalized_question
    assert "điểm yếu" in res.normalized_question.lower()
    assert "điểm yếu" in res.web_search_query.lower()
    assert len(mock_llm.requests) == 1
    assert mock_llm.requests[0]["max_tokens"] <= 96
    assert mock_llm.requests[0]["temperature"] == 0.0


def test_query_normalizer_expands_ultra_short_prompts() -> None:
    katakana_json = json.dumps(
        {
            "normalized_question": "Liệt kê bảng chữ cái Katakana tiếng Nhật và cách đọc cơ bản?",
            "web_search_query": "bảng chữ cái katakana tiếng nhật cách đọc",
        },
        ensure_ascii=False,
    )
    dp_json = json.dumps(
        {
            "normalized_question": (
                "Giải thích thuật toán quy hoạch động (Dynamic Programming) là gì "
                "và các đặc trưng cơ bản?"
            ),
            "web_search_query": "thuật toán quy hoạch động dynamic programming cơ bản",
        },
        ensure_ascii=False,
    )
    with _running_mock_llama([katakana_json, dp_json]) as mock_llm:
        r_kata = normalize_query("katakana", llm_url=mock_llm.base_url)
        r_dp = normalize_query("DP", llm_url=mock_llm.base_url)

    assert r_kata.raw_question == "katakana"
    assert r_kata.query_rewritten is True
    assert r_kata.rewrite_llm_called is True
    assert "Katakana" in r_kata.normalized_question
    assert "katakana" in r_kata.web_search_query.lower()

    assert r_dp.raw_question == "DP"
    assert r_dp.query_rewritten is True
    assert r_dp.rewrite_llm_called is True
    assert "Dynamic Programming" in r_dp.normalized_question
    assert len(mock_llm.requests) == 2


def test_query_normalizer_fast_path_skips_llm_on_clear_query() -> None:
    clear_vi = "Thuật toán quy hoạch động (Dynamic Programming) có những điểm yếu nào trong thực tế?"
    clear_en = "Explain how the Bellman-Ford algorithm detects negative weight cycles in directed graphs?"
    with _running_mock_llama(['{"normalized_question":"x","web_search_query":"x"}']) as mock_llm:
        res_vi = normalize_query(clear_vi, llm_url=mock_llm.base_url)
        res_en = normalize_query(clear_en, llm_url=mock_llm.base_url)

    assert res_vi.raw_question == clear_vi
    assert res_vi.rewrite_llm_called is False
    assert res_vi.query_rewritten is False
    assert res_vi.normalize_ms < 5

    assert res_en.raw_question == clear_en
    assert res_en.rewrite_llm_called is False
    assert res_en.query_rewritten is False
    assert res_en.normalize_ms < 5
    assert len(mock_llm.requests) == 0


def test_query_normalizer_degrades_gracefully_when_llm_offline_timeout_or_bad_json() -> None:
    # 1. Offline loopback port
    offline_res = normalize_query("DP", llm_url=_closed_loopback_url(), timeout_seconds=0.5)
    assert offline_res.raw_question == "DP"
    assert "Dynamic Programming" in offline_res.normalized_question
    assert len(offline_res.web_search_query) >= 2

    # 2. Slow server exceeding timeout
    with _running_mock_llama(['{"normalized_question":"ok","web_search_query":"ok"}'], delay_seconds=1.2) as slow_llm:
        t0 = time.perf_counter()
        timeout_res = normalize_query("katakana", llm_url=slow_llm.base_url, timeout_seconds=0.35)
        elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    assert timeout_res.raw_question == "katakana"
    assert "katakana" in timeout_res.normalized_question.lower()

    # 3. Malformed / non-JSON response
    with _running_mock_llama(["not valid json {{{ !!!"]) as bad_llm:
        bad_res = normalize_query("quy hoach dong co diem yeu gi", llm_url=bad_llm.base_url)
    assert bad_res.raw_question == "quy hoach dong co diem yeu gi"
    assert bad_res.normalized_question.strip() != ""
    assert bad_res.web_search_query.strip() != ""


def test_query_normalizer_web_search_query_never_leaks_vault_paths_or_filenames() -> None:
    leaky_llm_json = json.dumps(
        {
            "normalized_question": "Giải thích thuật toán quy hoạch động (Dynamic Programming) và điểm yếu.",
            "web_search_query": r"D:\StudyVault\vault\CS201_Secret_Notes.pdf quy hoạch động điểm yếu alice@uni.edu.vn",
        },
        ensure_ascii=False,
    )
    raw = r"quy hoach dong trong D:\StudyVault\vault\CS201_Secret_Notes.pdf co diem yeu gi"
    with _running_mock_llama([leaky_llm_json]) as mock_llm:
        res = normalize_query(raw, llm_url=mock_llm.base_url)

    lower_q = res.web_search_query.lower()
    assert "studyvault" not in lower_q
    assert "cs201_secret_notes" not in lower_q
    assert ".pdf" not in lower_q
    assert "d:\\" not in lower_q
    assert "@" not in lower_q
    assert "vault" not in lower_q


# ---------------------------------------------------------------------------
# 2. Non-Blocking Shutdown & Bounded Wall-Clock Budget in `web_fetch.py`
# ---------------------------------------------------------------------------


def test_fetch_clean_pages_non_blocking_shutdown_on_hung_url() -> None:
    sources = [
        WebSource(
            title="Fast Page 1",
            domain="example.org",
            url="https://example.org/fast1",
            snippet="Fast snippet 1",
        ),
        WebSource(
            title="Hung Page",
            domain="slow.example.org",
            url="https://slow.example.org/hang",
            snippet="Fallback snippet for hung page",
        ),
        WebSource(
            title="Fast Page 2",
            domain="example.net",
            url="https://example.net/fast2",
            snippet="Fast snippet 2",
        ),
    ]
    release_hung = threading.Event()

    def _fetch_with_one_hang(url: str, timeout: float, max_bytes: int) -> tuple[str, bytes]:
        if "slow.example.org" in url:
            # Simulate a socket/TLS read ignoring timeout and hanging for 10 seconds
            release_hung.wait(timeout=10.0)
            return "text/html", b"<html><body><article><p>Too late</p></article></body></html>"
        time.sleep(0.05)
        body = (
            b"<html><body><article><h1>Dynamic Programming Limitations</h1>"
            b"<p>Dynamic programming requires significant memory to store the DP state table and "
            b"designing the state transition recurrence can be challenging for high-dimensional problems.</p>"
            b"</article></body></html>"
        )
        return "text/html; charset=utf-8", body

    try:
        t0 = time.perf_counter()
        enriched, deep_count = fetch_clean_pages(
            sources,
            overall_budget_seconds=1.5,
            fetch_fn=_fetch_with_one_hang,
            use_cache=False,
        )
        elapsed = time.perf_counter() - t0
    finally:
        release_hung.set()

    assert elapsed <= 4.5, f"fetch_clean_pages blocked on hung thread! Took {elapsed:.2f}s"
    assert elapsed < 2.4, f"Expected return near 1.5s budget, took {elapsed:.2f}s"
    assert deep_count == 2
    assert enriched[0].deep_fetched is True
    assert enriched[1].deep_fetched is False
    assert enriched[1].snippet == "Fallback snippet for hung page"
    assert enriched[2].deep_fetched is True


def test_web_fetch_client_reports_per_stage_timings_and_bounds_legacy_fallback() -> None:
    def _fake_ddgs(query: str, max_results: int, timeout_seconds: float) -> list[dict[str, Any]]:
        time.sleep(0.03)
        return [
            {
                "title": "DP Limitations",
                "href": "https://example.org/dp-limitations",
                "body": "Memory overhead and state-space explosion are key disadvantages of DP.",
            }
        ]

    def _fake_page(url: str, timeout: float, max_bytes: int) -> tuple[str, bytes]:
        time.sleep(0.03)
        html = (
            b"<html><body><article><h1>DP Limitations</h1>"
            b"<p>Dynamic programming suffers from high memory usage (state table overhead) "
            b"and curse of dimensionality when state variables grow.</p></article></body></html>"
        )
        return "text/html", html

    client = WebFetchClient(enabled=True, ddgs_search_fn=_fake_ddgs, page_fetch_fn=_fake_page)
    sources, clean_query, timings = client.search_auto_with_timings(
        question="thuật toán quy hoạch động (dynamic programming) có điểm yếu gì",
        session_id="sess-timing",
    )

    assert len(sources) == 1
    assert "yếu" in clean_query.lower() or "điểm yếu" in clean_query.lower()
    assert isinstance(timings["search_ms"], int) and timings["search_ms"] >= 0
    assert isinstance(timings["deep_fetch_ms"], int) and timings["deep_fetch_ms"] >= 0


# ---------------------------------------------------------------------------
# 3. Intent-Preserving Search & Anti-Misattribution Zone 3 Prompt
# ---------------------------------------------------------------------------


def test_sanitize_outbound_query_preserves_aspect_and_comparative_intent_words() -> None:
    cases = [
        ("thuật toán quy hoạch động (dynamic programming) có điểm yếu gì", ["điểm", "yếu"]),
        ("thuật toán quy hoạch động có những nhược điểm và hạn chế nào", ["nhược", "hạn", "chế"]),
        ("so sánh ưu điểm và nhược điểm của thuật toán tham lam vs quy hoạch động", ["so", "sánh", "ưu"]),
        (
            "what are the major disadvantages and limitations of dynamic programming algorithms",
            ["disadvantages", "limitations"],
        ),
    ]
    for query, expected_tokens in cases:
        sanitized = sanitize_outbound_query(query)
        words = sanitized.split()
        assert 1 <= len(words) <= MAX_OUTBOUND_KEYWORDS
        assert len(sanitized) <= MAX_OUTBOUND_QUERY_CHARS
        lower = sanitized.casefold()
        for tok in expected_tokens:
            assert tok in lower, f"Expected intent word {tok!r} preserved in {sanitized!r} (from {query!r})"


def test_zone3_web_prompt_forbids_misattributing_contrasting_concept_flaws() -> None:
    sys_lower = WEB_SUMMARY_SYSTEM_PROMPT.lower()
    assert "recursion" in sys_lower or "contrasting" in sys_lower or "baseline" in sys_lower
    assert "misattribut" in sys_lower or "attribute" in sys_lower
    assert "domain knowledge" in sys_lower or "verified" in sys_lower

    generic_wiki_source = [
        WebSource(
            title="Quy hoạch động – Wikipedia tiếng Việt",
            domain="vi.wikipedia.org",
            url="https://vi.wikipedia.org/wiki/Quy_hoach_dong",
            snippet="Tính số Fibonacci bằng đệ quy ngây thơ sẽ tính lặp lại nhiều lần cùng một bài toán con.",
            content=(
                "Quy hoạch động là kỹ thuật giải bài toán bằng cách lưu kết quả bài toán con. "
                "Nếu dùng đệ quy ngây thơ để tính Fibonacci, hàm sẽ tính đi tính lại cùng một giá trị rất nhiều lần."
            ),
            deep_fetched=True,
        )
    ]
    with _running_mock_llama(["- Tốn bộ nhớ lưu bảng trạng thái\n- Khó thiết kế công thức truy hồi"]) as mock_llm:
        summarize_web_sources_locally(
            question="Thuật toán quy hoạch động (Dynamic Programming) có điểm yếu gì?",
            missing_aspects=[],
            sources=generic_wiki_source,
            llm_url=mock_llm.base_url,
        )
    assert len(mock_llm.requests) == 1
    sys_msg = mock_llm.requests[0]["messages"][0]["content"].lower()
    user_msg = mock_llm.requests[0]["messages"][1]["content"].lower()
    assert "untrusted_web_evidence" in sys_msg
    assert "đệ quy" in user_msg or "đối lập" in user_msg or "khái niệm" in user_msg or "nhầm" in user_msg


# ---------------------------------------------------------------------------
# 4. End-to-End `/ask` Response Metadata (`raw_question`, `normalized_question`, `stage_timings`)
# ---------------------------------------------------------------------------


def test_local_api_ask_exposes_normalizer_metadata_and_stage_timings(tmp_path: Path) -> None:
    vault_root = tmp_path / "vault"
    vault_root.mkdir(parents=True, exist_ok=True)
    (vault_root / "_archive").mkdir(exist_ok=True)
    db_path = init_db(tmp_path / "state" / "scholardesk.db")
    lancedb_dir = tmp_path / "state" / "lancedb"

    rewrite_reply = json.dumps(
        {
            "normalized_question": "Thuật toán quy hoạch động (Dynamic Programming) có điểm yếu gì?",
            "web_search_query": "quy hoạch động dynamic programming điểm yếu nhược điểm",
        },
        ensure_ascii=False,
    )
    synthesis_reply = (
        "- **Tốn bộ nhớ (Memory overhead):** Cần lưu bảng trạng thái (DP table) [1].\n"
        "- **Khó xác định trạng thái và công thức truy hồi:** Đòi hỏi cấu trúc con tối ưu."
    )

    seen_web_queries: list[str] = []

    def _fake_ddgs(query: str, max_results: int, timeout_seconds: float) -> list[dict[str, Any]]:
        seen_web_queries.append(query)
        return [
            {
                "title": "Dynamic Programming Disadvantages",
                "href": "https://example.org/dp-weaknesses",
                "body": "DP consumes extra memory for memoization tables and state transitions can be hard to design.",
            }
        ]

    fetcher = WebFetchClient(enabled=True, ddgs_search_fn=_fake_ddgs, deep_fetch=False)

    with _running_mock_llama([rewrite_reply, synthesis_reply]) as mock_llm:
        server = create_local_api_server(
            host="127.0.0.1",
            port=0,
            vault_root=vault_root,
            db_path=db_path,
            lancedb_dir=lancedb_dir,
            llm_url=mock_llm.base_url,
            min_threshold_x1000=450,
            allow_web_fetch=True,
            web_fetcher=fetcher,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            raw_q = "quy hoach dong co diem yeu gi"
            status, body = _http_json(
                f"{server.base_url}/ask",
                method="POST",
                payload={"question": raw_q, "mode": "hybrid", "agentic": True},
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    assert status == 200
    assert body["raw_question"] == raw_q
    assert body["normalized_question"] == "Thuật toán quy hoạch động (Dynamic Programming) có điểm yếu gì?"
    assert body["query_rewritten"] is True
    assert isinstance(body["normalize_ms"], int) and body["normalize_ms"] >= 0
    assert isinstance(body["stage_timings"], dict)
    for key in ("normalize_ms", "vault_ms", "search_ms", "deep_fetch_ms", "llm_ms"):
        assert key in body["stage_timings"], f"Missing stage timing key {key}"
        assert isinstance(body["stage_timings"][key], int) and body["stage_timings"][key] >= 0
    assert body["zone3_source"] == "web"
    assert body["web_supplement"] is not None
    assert isinstance(body["web_supplement"]["search_ms"], int)
    assert isinstance(body["web_supplement"]["deep_fetch_ms"], int)
    assert isinstance(body["web_supplement"]["llm_ms"], int)
    assert len(seen_web_queries) == 1
    assert "yếu" in seen_web_queries[0].lower()
