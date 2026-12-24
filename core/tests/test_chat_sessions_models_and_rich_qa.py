"""Phase 0 (RED -> GREEN) TDD tests for the 3-part ScholarDesk upgrade:

1. Hardware-Aware Multi-Model Selector & Catalog (`model_catalog.py` + `GET /models/catalog`):
   - Returns 3 Qwen2.5 GGUF presets (`qwen2.5-3b`, `qwen2.5-7b`, `qwen2.5-14b`) with sizes,
     RAM/VRAM requirements, local installed status, active status, and recommendation.
   - Deterministic `recommend_model_tier(ram_gb, gpu_vram_gb)`:
     - 8 GB RAM / no dGPU -> `qwen2.5-3b`
     - 16 GB RAM or GPU >= 6 GB VRAM (e.g., RTX 5060 8 GB) -> `qwen2.5-7b`
     - >= 24 GB RAM and GPU >= 12 GB VRAM -> `qwen2.5-14b`
2. Rich Instructional Zone 3 Synthesis & 90s Timeout (`qa_engine.py`, `query_normalizer.py`, `web_fetch.py`):
   - `DEFAULT_ZONE3_MAX_TOKENS >= 2048` and `DEFAULT_ZONE3_TIMEOUT_SECONDS >= 90.0`
   - Normalizer stays <= 2.5s and web deep-fetch overall budget stays <= 3.5s
   - Zone 3 prompts explicitly adapt depth to intent (complete Markdown tables for teaching/listing
     requests such as "dạy tôi", "hướng dẫn", "liệt kê bảng", without truncating alphabets/lists).
3. Persistent Multi-Turn Chat Sessions & Context Memory (`chat_store.py` + `/chat/sessions` + `/ask`):
   - Full SQLite CRUD lifecycle (create -> append -> list DESC -> reload fresh store -> rename -> delete cascade)
   - Ring-1 read-only SQLite isolation (`connect_ro`) on read paths
   - Bounded sliding-window memory (up to 6 turns / ~2000 chars + rolling summary)
   - Follow-up context continuity into BOTH `normalize_query(...)` and `qa_engine` synthesis,
     with strict session isolation (zero cross-session leakage for a new session).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from scholardesk.chat_store import ChatSessionStore
from scholardesk.db import init_db
from scholardesk.local_api import create_local_api_server
from scholardesk.model_catalog import (
    HardwareProfile,
    build_model_catalog,
    recommend_model_tier,
)
from scholardesk.qa_engine import (
    DEFAULT_ZONE3_MAX_TOKENS,
    DEFAULT_ZONE3_TIMEOUT_SECONDS,
    LOCAL_SUPPLEMENT_SYSTEM_PROMPT,
    WEB_SUMMARY_SYSTEM_PROMPT,
    generate_local_unverified_supplement,
    summarize_web_sources_locally,
)
from scholardesk.query_normalizer import (
    DEFAULT_NORMALIZER_TIMEOUT_SECONDS,
    normalize_query,
)
from scholardesk.rag_schemas import WebSource
from scholardesk.reranker import DEFAULT_LIVE_GROUNDING_THRESHOLD_X1000
from scholardesk.web_fetch import (
    DEEP_FETCH_OVERALL_BUDGET_SECONDS,
    WebFetchClient,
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
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


class _RecordingMockLlama:
    """Loopback mock llama-server returning scripted replies and capturing every request."""

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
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
                self.wfile.write(raw)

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
def _running_mock_llama(replies: list[str]) -> Iterator[_RecordingMockLlama]:
    srv = _RecordingMockLlama(replies)
    srv.start()
    try:
        yield srv
    finally:
        srv.stop()


@contextmanager
def _running_api(
    tmp_path: Path,
    *,
    llm_url: str = "http://127.0.0.1:8080",
    web_fetcher: WebFetchClient | None = None,
    models_dir: Path | None = None,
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
        min_threshold_x1000=DEFAULT_LIVE_GROUNDING_THRESHOLD_X1000,
        web_fetcher=web_fetcher,
        models_dir=models_dir,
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
# 1. Hardware-Aware Multi-Model Catalog & Tier Recommendation
# ---------------------------------------------------------------------------


def test_recommend_model_tier_hardware_matrix() -> None:
    # 8 GB RAM / no dGPU -> qwen2.5-3b
    assert recommend_model_tier(8.0, None) == "qwen2.5-3b"
    assert recommend_model_tier(8.0, 0.0) == "qwen2.5-3b"
    assert recommend_model_tier(12.0, 4.0) == "qwen2.5-3b"

    # 16 GB RAM or GPU >= 6 GB VRAM (e.g., RTX 5060 8 GB) -> qwen2.5-7b
    assert recommend_model_tier(16.0, None) == "qwen2.5-7b"
    assert recommend_model_tier(15.6, 8.0) == "qwen2.5-7b"
    assert recommend_model_tier(16.0, 8.0) == "qwen2.5-7b"
    assert recommend_model_tier(8.0, 6.0) == "qwen2.5-7b"
    assert recommend_model_tier(24.0, 8.0) == "qwen2.5-7b"

    # >= 24 GB RAM and GPU >= 12 GB VRAM -> qwen2.5-14b
    assert recommend_model_tier(24.0, 12.0) == "qwen2.5-14b"
    assert recommend_model_tier(32.0, 16.0) == "qwen2.5-14b"


def test_models_catalog_endpoint_lists_three_presets_installed_and_recommended(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    # Create fake installed 7B GGUF file (mixed case filename as on HuggingFace bartowski)
    installed_7b = models_dir / "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    installed_7b.write_bytes(b"GGUF-mock-7b")

    catalog = build_model_catalog(
        models_dir=models_dir,
        active_model_path=str(installed_7b),
        hardware=HardwareProfile(
            ram_gb=16.0,
            gpu_detected=True,
            gpu_name="NVIDIA GeForce RTX 5060 Laptop GPU",
            gpu_vram_gb=8.0,
        ),
    )
    assert catalog.recommended_model_id == "qwen2.5-7b"
    assert [m.id for m in catalog.models] == ["qwen2.5-3b", "qwen2.5-7b", "qwen2.5-14b"]

    by_id = {m.id: m for m in catalog.models}
    assert by_id["qwen2.5-3b"].size_gb == 2.1
    assert by_id["qwen2.5-3b"].min_ram_gb == 8
    assert by_id["qwen2.5-3b"].installed is False
    assert by_id["qwen2.5-3b"].recommended is False

    assert by_id["qwen2.5-7b"].size_gb == 4.7
    assert by_id["qwen2.5-7b"].min_ram_gb == 16
    assert by_id["qwen2.5-7b"].min_vram_gb == 6
    assert by_id["qwen2.5-7b"].installed is True
    assert by_id["qwen2.5-7b"].active is True
    assert by_id["qwen2.5-7b"].recommended is True
    assert by_id["qwen2.5-7b"].local_path is not None
    assert Path(by_id["qwen2.5-7b"].local_path).name == "Qwen2.5-7B-Instruct-Q4_K_M.gguf"

    assert by_id["qwen2.5-14b"].size_gb == 9.0
    assert by_id["qwen2.5-14b"].min_ram_gb == 24
    assert by_id["qwen2.5-14b"].min_vram_gb == 12
    assert by_id["qwen2.5-14b"].installed is False

    # Verify HTTP endpoint GET /models/catalog returns all 3 presets cleanly
    with _running_api(tmp_path, models_dir=models_dir) as (_srv, base_url, _vault, _db):
        status, body = _http_json(f"{base_url}/models/catalog")
        assert status == 200
        assert body["ok"] is True
        assert len(body["models"]) == 3
        assert [m["id"] for m in body["models"]] == ["qwen2.5-3b", "qwen2.5-7b", "qwen2.5-14b"]
        assert body["recommended_model_id"] in {"qwen2.5-3b", "qwen2.5-7b", "qwen2.5-14b"}
        assert "hardware" in body and body["hardware"]["ram_gb"] > 0
        m7 = next(m for m in body["models"] if m["id"] == "qwen2.5-7b")
        assert m7["installed"] is True


# ---------------------------------------------------------------------------
# 2. Rich Instructional Zone 3 Synthesis & 90s Timeout Discipline
# ---------------------------------------------------------------------------


def test_zone3_rich_instructional_tokens_timeout_and_prompt_depth() -> None:
    # Budget invariants: rich Zone 3 synthesis, fast normalizer & web fetch
    assert DEFAULT_ZONE3_MAX_TOKENS >= 2048
    assert DEFAULT_ZONE3_TIMEOUT_SECONDS >= 90.0
    assert DEFAULT_NORMALIZER_TIMEOUT_SECONDS <= 2.5
    assert DEEP_FETCH_OVERALL_BUDGET_SECONDS <= 3.5

    # System prompts must adapt depth to teaching/listing prompts and forbid truncating tables
    local_sys = LOCAL_SUPPLEMENT_SYSTEM_PROMPT.lower()
    web_sys = WEB_SUMMARY_SYSTEM_PROMPT.lower()
    for sys_prompt in (local_sys, web_sys):
        assert "markdown table" in sys_prompt or "markdown tables" in sys_prompt
        assert "never truncate" in sys_prompt or "complete" in sys_prompt
        assert "teach" in sys_prompt or "instructional" in sys_prompt or "learning" in sys_prompt

    # Verify teaching/listing query sends max_tokens >= 2048 and explicit completeness guidance
    sources = [
        WebSource(
            title="Bảng chữ cái tiếng Nhật - Hiragana & Katakana",
            domain="example.edu",
            url="https://example.edu/japanese-alphabet",
            snippet="Tiếng Nhật gồm Hiragana (46 ký tự), Katakana (46 ký tự) và Kanji.",
        )
    ]
    with _running_mock_llama(["| Hàng | a | i | u | e | o |\n|---|---|---|---|---|---|"]) as mock_llm:
        summarize_web_sources_locally(
            question="dạy tôi về bảng chữ cái tiếng Nhật",
            missing_aspects=[],
            sources=sources,
            llm_url=mock_llm.base_url,
        )
        generate_local_unverified_supplement(
            question="dạy tôi về bảng chữ cái tiếng Nhật",
            missing_aspects=[],
            llm_url=mock_llm.base_url,
        )

    assert len(mock_llm.requests) == 2
    for req in mock_llm.requests:
        assert req["max_tokens"] >= 2048
        assert req.get("repeat_penalty", 0) >= 1.05
        user_msg = req["messages"][-1]["content"].lower()
        assert "bảng" in user_msg or "table" in user_msg
        assert "đầy đủ" in user_msg or "complete" in user_msg


# ---------------------------------------------------------------------------
# 3. Persistent Multi-Turn Chat Sessions & Context Memory Continuity
# ---------------------------------------------------------------------------


def test_chat_store_sqlite_crud_persistence_rename_delete_cascade_and_memory(tmp_path: Path) -> None:
    db_path = init_db(tmp_path / "scholardesk.db")
    store = ChatSessionStore(db_path)

    # Create two sessions
    s1 = store.create_session(title="Tiếng Nhật cơ bản", subject="all")
    s2 = store.create_session(title="Thuật toán DP", subject="all")
    assert s1.id != s2.id

    # Append turns to s1 (so s1 becomes most recently updated)
    store.record_turn(
        s1.id,
        raw_question="dạy tôi về bảng chữ cái tiếng Nhật",
        normalized_question="dạy tôi về bảng chữ cái tiếng Nhật",
        assistant_content="Tiếng Nhật có 2 bảng ngữ âm chính: Hiragana (46 ký tự) và Katakana (46 ký tự).",
        response_payload={"ok": True, "zone3_source": "web"},
    )

    listed = store.list_sessions()
    assert [s.id for s in listed] == [s1.id, s2.id]

    # Reload via a brand-new ChatSessionStore instance (proves SQLite persistence)
    fresh_store = ChatSessionStore(db_path)
    reloaded_msgs = fresh_store.get_messages(s1.id)
    assert len(reloaded_msgs) == 2
    assert reloaded_msgs[0].role == "user"
    assert reloaded_msgs[0].raw_question == "dạy tôi về bảng chữ cái tiếng Nhật"
    assert reloaded_msgs[1].role == "assistant"
    assert "Hiragana" in reloaded_msgs[1].content
    assert reloaded_msgs[1].response == {"ok": True, "zone3_source": "web"}

    # Rename session
    renamed = fresh_store.rename_session(s1.id, "Học Hiragana & Katakana")
    assert renamed is not None
    assert renamed.title == "Học Hiragana & Katakana"
    assert fresh_store.get_session(s1.id) is not None
    assert fresh_store.get_session(s1.id).title == "Học Hiragana & Katakana"  # type: ignore[union-attr]

    # Sliding window + rolling summary when history exceeds 6 turns
    for idx in range(1, 9):
        fresh_store.record_turn(
            s1.id,
            raw_question=f"Câu hỏi tiếp theo số {idx} về cách viết Hiragana hàng {idx}",
            normalized_question=f"Câu hỏi tiếp theo số {idx} về cách viết Hiragana hàng {idx}",
            assistant_content=f"Giải thích chi tiết số {idx} cho bảng Hiragana và Katakana " + ("x" * 180),
        )
    memory = fresh_store.build_memory(s1.id, max_turns=6, max_chars=2000)
    assert len(memory.recent_turns) <= 12
    assert memory.total_chars <= 2200
    assert memory.rolling_summary.strip() != ""
    assert "Hiragana" in memory.rolling_summary or "tiếng Nhật" in memory.rolling_summary

    # Delete s1 -> cascades chat_messages cleanly while preserving s2
    assert fresh_store.delete_session(s1.id) is True
    assert fresh_store.delete_session(s1.id) is False
    assert fresh_store.get_session(s1.id) is None

    conn = sqlite3.connect(str(db_path))
    try:
        remaining_s1_msgs = conn.execute(
            "SELECT COUNT(*) FROM chat_messages WHERE session_id = ?",
            (s1.id,),
        ).fetchone()[0]
        assert remaining_s1_msgs == 0
    finally:
        conn.close()
    assert fresh_store.get_session(s2.id) is not None


def test_chat_sessions_http_crud_and_followup_context_continuity_with_isolation(tmp_path: Path) -> None:
    # Replies scripted for:
    # 1) Turn 1 local Zone 3 supplement (web disabled for deterministic offline test)
    # 2) Turn 2 query_normalizer (resolving "2 bảng đó" -> Hiragana & Katakana)
    # 3) Turn 2 local Zone 3 supplement (receives Turn 1 conversation history!)
    # 4) Turn 1 in a BRAND NEW isolated session (receives ZERO Turn 1 history from session A!)
    scripted_replies = [
        "Tiếng Nhật có bảng Hiragana (46 chữ mềm) và Katakana (46 chữ cứng).",
        json.dumps(
            {
                "normalized_question": "Giải thích thêm về cách dùng của bảng Hiragana và Katakana tiếng Nhật?",
                "web_search_query": "cách dùng hiragana katakana tiếng nhật",
            },
            ensure_ascii=False,
        ),
        "Hiragana dùng cho từ thuần Nhật và trợ từ, còn Katakana dùng cho từ mượn ngoại lai.",
        "Bạn muốn giải thích thêm về 2 bảng nào? Hãy nêu rõ chủ đề.",
    ]

    offline_web = WebFetchClient(enabled=False)
    with _running_mock_llama(scripted_replies) as mock_llm:
        with _running_api(tmp_path, llm_url=mock_llm.base_url, web_fetcher=offline_web) as (
            _srv,
            base_url,
            _vault,
            _db,
        ):
            # 1. Create a chat session via POST /chat/sessions
            status, created = _http_json(
                f"{base_url}/chat/sessions",
                method="POST",
                payload={"title": "Đoạn chat mới"},
            )
            assert status == 201 or status == 200
            assert created["ok"] is True
            sess_a = created["session"]["id"]

            # 2. Turn 1 in session A
            status, turn1 = _http_json(
                f"{base_url}/ask",
                method="POST",
                payload={
                    "question": "dạy tôi về bảng chữ cái tiếng Nhật",
                    "mode": "hybrid",
                    "session_id": sess_a,
                },
            )
            assert status == 200
            assert turn1["session_id"] == sess_a
            assert turn1["local_supplement"] is not None
            assert "Hiragana" in turn1["local_supplement"]["text"]

            # Auto-titled from first question
            status, detail_a1 = _http_json(f"{base_url}/chat/sessions/{sess_a}")
            assert status == 200
            assert "tiếng Nhật" in detail_a1["session"]["title"]
            assert len(detail_a1["messages"]) == 2

            # 3. Turn 2 follow-up in SAME session A (without mentioning Hiragana/Katakana)
            status, turn2 = _http_json(
                f"{base_url}/ask",
                method="POST",
                payload={
                    "question": "giải thích thêm về cách dùng của 2 bảng đó",
                    "mode": "hybrid",
                    "session_id": sess_a,
                },
            )
            assert status == 200
            assert turn2["session_id"] == sess_a
            assert "Hiragana" in (turn2["normalized_question"] or "")

            # Inspect captured LLM calls (non-system messages only):
            # Request 1 (index 1) = query_normalizer for Turn 2 MUST contain Turn 1 context
            norm_req = mock_llm.requests[1]
            norm_payload_text = " ".join(m["content"] for m in norm_req["messages"][1:])
            assert "Hiragana" in norm_payload_text and "Katakana" in norm_payload_text

            # Request 2 (index 2) = Zone 3 synthesis for Turn 2 MUST receive Turn 1 history
            synth_req = mock_llm.requests[2]
            assert len(synth_req["messages"]) >= 4  # system + user1 + assistant1 + user2
            synth_payload_text = " ".join(m["content"] for m in synth_req["messages"][1:])
            assert "Hiragana" in synth_payload_text and "Katakana" in synth_payload_text

            # 4. Turn 1 in a BRAND-NEW session B (session_id omitted -> auto-created) MUST have ZERO leakage from A
            status, turn_b = _http_json(
                f"{base_url}/ask",
                method="POST",
                payload={
                    "question": "giải thích thêm về cách dùng của 2 bảng đó",
                    "mode": "hybrid",
                },
            )
            assert status == 200
            sess_b = turn_b["session_id"]
            assert sess_b is not None and sess_b != sess_a
            last_req = mock_llm.requests[-1]
            assert len(last_req["messages"]) == 2  # Strictly [system, user] — zero leaked turns
            last_req_text = " ".join(m["content"] for m in last_req["messages"][1:])
            assert "Hiragana" not in last_req_text
            assert "Katakana" not in last_req_text

            # 5. PATCH /chat/sessions/{id} rename + GET /chat/sessions list + DELETE /chat/sessions/{id}
            status, renamed = _http_json(
                f"{base_url}/chat/sessions/{sess_a}",
                method="PATCH",
                payload={"title": "Tiếng Nhật — Hiragana & Katakana"},
            )
            assert status == 200
            assert renamed["session"]["title"] == "Tiếng Nhật — Hiragana & Katakana"

            status, listed = _http_json(f"{base_url}/chat/sessions")
            assert status == 200
            assert len(listed["sessions"]) == 2

            status, deleted = _http_json(f"{base_url}/chat/sessions/{sess_a}", method="DELETE")
            assert status == 200
            assert deleted["deleted"] is True

            status, missing = _http_json(f"{base_url}/chat/sessions/{sess_a}")
            assert status == 404


def test_normalize_query_uses_history_for_coreference_even_when_llm_offline() -> None:
    history = [
        ("user", "dạy tôi về bảng chữ cái tiếng Nhật"),
        ("assistant", "Tiếng Nhật gồm bảng Hiragana (46 ký tự) và Katakana (46 ký tự)."),
    ]
    res = normalize_query(
        "giải thích thêm về cách dùng của 2 bảng đó",
        history=history,
        enable_llm=False,
    )
    assert res.query_rewritten is True
    assert "Hiragana" in res.normalized_question or "tiếng Nhật" in res.normalized_question
    assert "hiragana" in res.web_search_query.lower() or "katakana" in res.web_search_query.lower()


def test_hybrid_retriever_degrades_gracefully_when_bm25_branch_times_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cold BM25 build timeout on a large Vault MUST degrade to dense results instead of raising TimeoutError."""
    import time

    import scholardesk.retrieval as retrieval_mod
    from scholardesk.rag_schemas import DocumentChunk
    from scholardesk.retrieval import DeterministicHashEmbedder, HybridRetriever

    lancedb_dir = tmp_path / "lancedb"
    retriever = HybridRetriever(lancedb_dir=lancedb_dir, embedder=DeterministicHashEmbedder())
    chunk = DocumentChunk(
        chunk_id="0123456789abcdef_p1_c0",
        file_sha256="a" * 64,
        rel_path="notes/japanese.md",
        filename="japanese.md",
        subject="LANG101",
        doc_type="notes",
        page_number=1,
        page_start=1,
        page_end=1,
        chunk_index=0,
        char_offset=0,
        text="Japanese Hiragana and Katakana syllabary overview.",
    )
    retriever.index_chunks([chunk])

    def _slow_bm25(*_args: Any, **_kwargs: Any) -> Any:
        time.sleep(0.4)
        raise AssertionError("slow bm25 should have timed out first")

    monkeypatch.setattr(retrieval_mod, "DEFAULT_BRANCH_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(retriever, "_get_or_build_bm25", _slow_bm25)

    hits = retriever.search("Hiragana Katakana", subject="LANG101", top_k=3)
    assert len(hits) >= 1
    assert hits[0].chunk_id == "0123456789abcdef_p1_c0"
