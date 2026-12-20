"""Comprehensive offline tests for ScholarDesk v0.2.0:
- Outbound query sanitizer (paths, filenames, emails, <= 8 keywords, <= 80 chars)
- Isolated one-way web_fetch.py (disabled default, 5/session quota, allowlist, GET-only, offline handling)
- Dual-Mode POST /ask (strict Lean 4 GroundingKernel preserved in hybrid mode + missing_aspects)
- Opt-in POST /ask/supplement-local (UNVERIFIED_LOCAL_AI, never GROUNDED)
- HITL POST /web/preview (0 network calls) & POST /web/supplement (rejects confirmed=False)
- Save-to-Inbox POST /inbox/save-note (collision-free .md writing)
- End-to-end custom inbox_dir Organize (Dry-Run -> Approve -> Commit via Lean 4) -> Index -> Search
- arch_guard.py outbound HTTP isolation & GET-only enforcement
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from scholardesk.db import init_db
from scholardesk.local_api import create_local_api_server
from scholardesk.web_fetch import (
    MAX_OUTBOUND_KEYWORDS,
    MAX_OUTBOUND_QUERY_CHARS,
    MAX_WEB_FETCHES_PER_SESSION,
    DisallowedDomainError,
    UnsafeOutboundQueryError,
    WebConfirmationRequiredError,
    WebFetchClient,
    WebFetchDisabledError,
    WebQuotaExceededError,
    sanitize_outbound_query,
    validate_allowlisted_url,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ARCH_GUARD_SRC = REPO_ROOT / "scripts" / "arch_guard.py"


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data: bytes | None = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=15.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


@contextmanager
def _running_mock_llama(content: str) -> Iterator[str]:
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
            _ = self.rfile.read(length)
            body = {"choices": [{"index": 0, "message": {"role": "assistant", "content": content}}]}
            raw = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: object) -> None:
            return None

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.daemon_threads = True
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    host, port = srv.server_address
    try:
        yield f"http://{host}:{port}"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


@contextmanager
def _running_api(
    tmp_path: Path,
    *,
    llm_url: str = "http://127.0.0.1:8080",
    allow_web_fetch: bool = False,
    inbox_dir: Path | None = None,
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
        inbox_dir=inbox_dir,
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
# 1. Outbound Query Sanitizer Tests
# ---------------------------------------------------------------------------


def test_sanitize_outbound_query_strips_paths_filenames_emails_and_caps_limits() -> None:
    dirty = (
        r"Xem giúp file C:\Users\Alice\Vault\secret_notes.pdf và /home/bob/exam_2026.docx "
        r"gửi về alice.student@university.edu.vn mã số 2026123456 "
        r"về thuật toán Bellman-Ford shortest path dynamic programming graph relaxation "
        r"negative weight cycle complexity proof asymptotics extra trailing tokens"
    )
    sanitized = sanitize_outbound_query(dirty)

    assert "C:\\" not in sanitized
    assert "Users" not in sanitized
    assert "secret_notes" not in sanitized
    assert ".pdf" not in sanitized
    assert ".docx" not in sanitized
    assert "/home/bob" not in sanitized
    assert "alice.student" not in sanitized
    assert "@" not in sanitized
    assert "2026123456" not in sanitized

    words = sanitized.split()
    assert 1 <= len(words) <= MAX_OUTBOUND_KEYWORDS
    assert len(sanitized) <= MAX_OUTBOUND_QUERY_CHARS


def test_sanitize_outbound_query_rejects_empty_or_only_local_pii() -> None:
    with pytest.raises(UnsafeOutboundQueryError):
        sanitize_outbound_query(r"C:\Users\ADMIN\Desktop\file.pdf alice@example.com 987654321")
    with pytest.raises(UnsafeOutboundQueryError):
        sanitize_outbound_query("   ")


# ---------------------------------------------------------------------------
# 2. Isolated web_fetch.py Security Controls (Disabled, Quota, Allowlist, GET-only)
# ---------------------------------------------------------------------------


def test_web_fetch_disabled_by_default_and_blocks_disallowed_domains() -> None:
    client = WebFetchClient()
    assert client.enabled is False

    preview = client.preview(question="Dijkstra shortest path algorithm")
    assert preview.allowed is False
    assert "WEB_FETCH_DISABLED" in preview.reason

    with pytest.raises(WebFetchDisabledError):
        client.fetch(sanitized_query="Dijkstra algorithm", confirmed=True, session_id="s1")

    for bad_url in (
        "http://en.wikipedia.org/wiki/Dijkstra",
        "https://evil.example.com/exfil",
        "https://api.openai.com/v1/chat/completions",
        "https://user:pass@en.wikipedia.org/wiki/Test",
    ):
        with pytest.raises(DisallowedDomainError):
            validate_allowlisted_url(bad_url)

    assert validate_allowlisted_url("https://en.wikipedia.org/w/rest.php/v1/search/page?q=test").startswith("https://")
    assert validate_allowlisted_url("https://export.arxiv.org/api/query?search_query=all:test").startswith("https://")


def test_web_fetch_enforces_confirmation_and_5_per_session_quota() -> None:
    called_urls: list[str] = []

    def _fake_get(url: str, _timeout: float, _max_bytes: int) -> bytes:
        validate_allowlisted_url(url)
        called_urls.append(url)
        if "wikipedia.org" in url:
            return json.dumps(
                {
                    "pages": [
                        {
                            "title": "Dijkstra's algorithm",
                            "key": "Dijkstra%27s_algorithm",
                            "excerpt": "Finds shortest paths between nodes in a graph.",
                        }
                    ]
                }
            ).encode("utf-8")
        if "export.arxiv.org" in url:
            return (
                b'<?xml version="1.0" encoding="UTF-8"?>'
                b'<feed xmlns="http://www.w3.org/2005/Atom">'
                b"<entry>"
                b"<id>https://export.arxiv.org/abs/2401.00001</id>"
                b"<title>Shortest Paths Survey</title>"
                b"<summary>Analysis of Dijkstra and Bellman-Ford algorithms.</summary>"
                b"</entry>"
                b"</feed>"
            )
        return b"<html></html>"

    client = WebFetchClient(enabled=True, get_fn=_fake_get)

    # Preview MUST perform 0 network calls
    preview = client.preview(question="Dijkstra algorithm", session_id="sess-quota")
    assert preview.allowed is True
    assert preview.remaining_quota == MAX_WEB_FETCHES_PER_SESSION
    assert called_urls == []

    # Unconfirmed fetch MUST fail closed without consuming quota or making network calls
    with pytest.raises(WebConfirmationRequiredError):
        client.fetch(sanitized_query="Dijkstra algorithm", confirmed=False, session_id="sess-quota")
    assert called_urls == []
    assert client.quota.remaining("sess-quota") == MAX_WEB_FETCHES_PER_SESSION

    # Consume all 5 allowed fetches in session
    for expected_remaining in range(MAX_WEB_FETCHES_PER_SESSION - 1, -1, -1):
        sources, remaining, clean_q = client.fetch(
            sanitized_query="Dijkstra algorithm",
            confirmed=True,
            session_id="sess-quota",
        )
        assert len(sources) >= 2
        assert remaining == expected_remaining
        assert clean_q == "Dijkstra algorithm"

    # 6th fetch MUST be blocked with WEB_QUOTA_EXCEEDED
    with pytest.raises(WebQuotaExceededError):
        client.fetch(sanitized_query="Dijkstra algorithm", confirmed=True, session_id="sess-quota")

    # Separate session still has fresh quota
    assert client.quota.remaining("sess-other") == MAX_WEB_FETCHES_PER_SESSION


# ---------------------------------------------------------------------------
# 3. Dual-Mode POST /ask, Local Supplement, Web Preview/Supplement & Save-to-Inbox
# ---------------------------------------------------------------------------


def test_hybrid_ask_enforces_strict_lean4_and_supplements_work_safely(tmp_path: Path) -> None:
    network_calls: list[str] = []

    def _fake_get(url: str, _timeout: float, _max_bytes: int) -> bytes:
        validate_allowlisted_url(url)
        network_calls.append(url)
        if "wikipedia.org" in url:
            return json.dumps(
                {
                    "pages": [
                        {
                            "title": "Transformer (deep learning)",
                            "key": "Transformer",
                            "excerpt": "Self-attention architecture introduced in 2017.",
                        }
                    ]
                }
            ).encode("utf-8")
        if "export.arxiv.org" in url:
            return (
                b'<?xml version="1.0" encoding="UTF-8"?>'
                b'<feed xmlns="http://www.w3.org/2005/Atom">'
                b"<entry>"
                b"<id>https://export.arxiv.org/abs/1706.03762</id>"
                b"<title>Attention Is All You Need</title>"
                b"<summary>We propose the Transformer based solely on attention mechanisms.</summary>"
                b"</entry>"
                b"</feed>"
            )
        return b"<html></html>"

    fetcher = WebFetchClient(enabled=True, get_fn=_fake_get)
    custom_inbox = tmp_path / "my_inbox"

    with _running_mock_llama("Transformer sử dụng cơ chế self-attention để xử lý chuỗi song song.") as mock_llm:
        with _running_api(
            tmp_path,
            llm_url=mock_llm,
            allow_web_fetch=True,
            inbox_dir=custom_inbox,
            web_fetcher=fetcher,
        ) as (_srv, base_url, _vault_root, _db_path):
            # 1. Empty Vault -> POST /ask in hybrid mode MUST STILL REFUSE on Zone 1 (Lean 4 fail-closed)
            status, ask_body = _http_json(
                f"{base_url}/ask",
                method="POST",
                payload={
                    "question": "Transformer self-attention hoạt động như thế nào?",
                    "mode": "hybrid",
                    "agentic": False,
                },
            )
            assert status == 200
            assert ask_body["mode"] == "hybrid"
            assert ask_body["answer"]["status"] == "REFUSED"
            assert len(ask_body["missing_aspects"]) >= 1
            assert ask_body["can_use_local_supplement"] is True
            assert ask_body["can_use_web_supplement"] is True
            assert ask_body["remaining_web_quota"] == MAX_WEB_FETCHES_PER_SESSION
            assert network_calls == []

            # 2. Opt-in Local Qwen Unverified Supplement -> label MUST be UNVERIFIED_LOCAL_AI (never GROUNDED)
            status, local_body = _http_json(
                f"{base_url}/ask/supplement-local",
                method="POST",
                payload={
                    "question": "Transformer self-attention hoạt động như thế nào?",
                    "missing_aspects": ask_body["missing_aspects"],
                },
            )
            assert status == 200
            assert local_body["label"] == "UNVERIFIED_LOCAL_AI"
            assert local_body["label"] != "GROUNDED"
            assert "Transformer" in local_body["text"]
            assert "Cảnh báo" in local_body["warning"]
            assert network_calls == []

            # 3. POST /web/preview -> MUST perform 0 network calls
            status, prev_body = _http_json(
                f"{base_url}/web/preview",
                method="POST",
                payload={
                    "question": r"C:\Users\Me\notes.pdf Transformer self-attention",
                    "missing_aspects": ask_body["missing_aspects"],
                    "session_id": "s-hybrid",
                },
            )
            assert status == 200
            assert prev_body["allowed"] is True
            assert "C:\\" not in prev_body["sanitized_query"]
            assert ".pdf" not in prev_body["sanitized_query"]
            assert "Transformer" in prev_body["sanitized_query"]
            assert network_calls == []

            # 4. POST /web/supplement with confirmed=False -> MUST reject 403
            status, unconf_body = _http_json(
                f"{base_url}/web/supplement",
                method="POST",
                payload={
                    "sanitized_query": prev_body["sanitized_query"],
                    "confirmed": False,
                    "session_id": "s-hybrid",
                    "question": "Transformer self-attention",
                    "missing_aspects": ask_body["missing_aspects"],
                },
            )
            assert status == 403
            assert unconf_body["code"] == "WEB_CONFIRMATION_REQUIRED"
            assert network_calls == []

            # 5. POST /web/supplement with confirmed=True -> allowlisted GET + local summary
            status, web_body = _http_json(
                f"{base_url}/web/supplement",
                method="POST",
                payload={
                    "sanitized_query": prev_body["sanitized_query"],
                    "confirmed": True,
                    "session_id": "s-hybrid",
                    "question": "Transformer self-attention",
                    "missing_aspects": ask_body["missing_aspects"],
                },
            )
            assert status == 200
            assert web_body["label"] == "WEB_EXTERNAL_UNVERIFIED"
            assert len(web_body["sources"]) >= 2
            assert web_body["remaining_quota"] == MAX_WEB_FETCHES_PER_SESSION - 1
            assert len(network_calls) >= 2

            # 6. Save Web Summary to Inbox (.md) without overwriting on collision
            status1, save1 = _http_json(
                f"{base_url}/inbox/save-note",
                method="POST",
                payload={"title": "Transformer Notes", "content": "# First Note"},
            )
            status2, save2 = _http_json(
                f"{base_url}/inbox/save-note",
                method="POST",
                payload={"title": "Transformer Notes", "content": "# Second Note"},
            )
            assert status1 == 200
            assert status2 == 200
            assert save1["filename"].endswith(".md")
            assert save2["filename"].endswith(".md")
            assert save1["filename"] != save2["filename"]
            assert Path(save1["saved_path"]).read_text(encoding="utf-8") == "# First Note"
            assert Path(save2["saved_path"]).read_text(encoding="utf-8") == "# Second Note"


# ---------------------------------------------------------------------------
# 4. End-to-End Custom inbox_dir Organize (Dry-Run -> Commit via Lean 4) -> Index -> Search
# ---------------------------------------------------------------------------


def test_end_to_end_custom_inbox_organize_commit_and_vault_index(tmp_path: Path) -> None:
    custom_inbox = tmp_path / "external_custom_inbox"
    custom_inbox.mkdir(parents=True, exist_ok=True)
    sample_file = custom_inbox / "python_numpy_guide.md"
    sample_content = (
        "# Python & NumPy Lecture\n\n"
        "import numpy as np\n"
        "Vectorized NumPy broadcasting accelerates linear algebra matrix multiplication in Python."
    )
    sample_file.write_text(sample_content, encoding="utf-8")

    with _running_api(tmp_path, inbox_dir=custom_inbox) as (_srv, base_url, vault_root, _db_path):
        # Step 1: Dry-Run preview on custom external inbox_dir (MUST NOT mutate disk or compute SHA-256)
        status, preview_body = _http_json(
            f"{base_url}/triage/preview",
            method="POST",
            payload={
                "async_mode": False,
                "mode": "topic",
                "inbox_dir": str(custom_inbox),
                "rename": False,
                "use_llm": False,
            },
        )
        assert status == 200
        assert preview_body["ok"] is True
        assert len(preview_body["proposals"]) == 1
        prop = preview_body["proposals"][0]
        assert prop["topic_slug"] == "python"
        assert prop["dst_rel_path"] == "organized/python/python_numpy_guide.md"
        assert prop["file_sha256"] == ""
        assert prop["preview"]["lean_verdict"] == "ALLOW"
        assert not (vault_root / "organized" / "python" / "python_numpy_guide.md").exists()

        # Step 2: Approve (Ring-4 HITL -> computes SHA-256 on staging, issues single-use token)
        status, approve_body = _http_json(
            f"{base_url}/triage/approve",
            method="POST",
            payload={
                "src_rel_path": prop["src_rel_path"],
                "dst_rel_path": prop["dst_rel_path"],
                "file_sha256": prop["file_sha256"] or None,
                "op_type": prop["op_type"],
                "human_confirmed": True,
                "inbox_dir": str(custom_inbox),
                "external_source_rel_path": prop.get("external_source_rel_path"),
            },
        )
        assert status == 200
        token = approve_body["approval_token"]
        resolved_sha = approve_body["file_sha256"]
        assert len(token) >= 16
        assert len(resolved_sha) == 64

        # Step 3: Commit (Execute Verified Move via Lean 4 FileSafetyKernel)
        status, exec_body = _http_json(
            f"{base_url}/triage/execute",
            method="POST",
            payload={
                "approval_token": token,
                "src_rel_path": prop["src_rel_path"],
                "dst_rel_path": prop["dst_rel_path"],
                "file_sha256": resolved_sha,
                "human_approved": True,
                "op_type": prop["op_type"],
                "mode": "topic",
                "rename": False,
                "inbox_dir": str(custom_inbox),
            },
        )
        assert status == 200
        assert exec_body["result"]["status"] == "COMMITTED"
        moved_file = vault_root / "organized" / "python" / "python_numpy_guide.md"
        assert moved_file.is_file()
        # Non-destructive guarantee: original in external inbox is never deleted
        assert sample_file.is_file()

        # Step 4: Trigger Vault Indexing (POST /index in explicit sync mode)
        status, index_body = _http_json(
            f"{base_url}/index",
            method="POST",
            payload={"async_mode": False},
        )
        assert status == 200
        assert index_body["ok"] is True
        assert index_body["indexed_count"] >= 1
        assert index_body["chunks_written"] >= 1
        assert "python" in index_body["subjects"]
        assert isinstance(index_body["elapsed_ms"], int)

        # Step 5: Verify newly indexed document is immediately searchable & reflected in /health and /topics
        status, search_body = _http_json(
            f"{base_url}/search",
            method="POST",
            payload={"query": "NumPy broadcasting matrix multiplication", "subject": "python"},
        )
        assert status == 200
        assert len(search_body["hits"]) >= 1
        assert search_body["hits"][0]["filename"] == "python_numpy_guide.md"

        status, health_body = _http_json(f"{base_url}/health", method="GET")
        assert status == 200
        assert health_body["document_count"] >= 1
        assert health_body["chunk_count"] >= 1
        assert health_body["web_fetch_enabled"] is False


# ---------------------------------------------------------------------------
# 5. arch_guard.py Outbound HTTP Isolation & GET-Only Fault-Injection Checks
# ---------------------------------------------------------------------------


def test_arch_guard_blocks_external_http_outside_web_fetch_and_post_inside_web_fetch(
    tmp_path: Path,
) -> None:
    fake_repo = tmp_path / "repo"
    (fake_repo / "scripts").mkdir(parents=True)
    (fake_repo / "core" / "src" / "scholardesk").mkdir(parents=True)
    (fake_repo / "mcp-servers").mkdir(parents=True)
    (fake_repo / "formal-spec").mkdir(parents=True)
    shutil.copy2(ARCH_GUARD_SRC, fake_repo / "scripts" / "arch_guard.py")

    # Fault 1: `import requests` in non-web_fetch module -> MUST fail
    bad_mod = fake_repo / "core" / "src" / "scholardesk" / "rogue.py"
    bad_mod.write_text("import requests\n", encoding="utf-8")
    res1 = subprocess.run(
        [sys.executable, str(fake_repo / "scripts" / "arch_guard.py")],
        cwd=str(fake_repo),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res1.returncode != 0
    assert "OUTBOUND_HTTP_ISOLATION" in res1.stdout

    # Fault 2: HTTP POST inside web_fetch.py -> MUST fail
    bad_mod.write_text("x = 1\n", encoding="utf-8")
    bad_web = fake_repo / "core" / "src" / "scholardesk" / "web_fetch.py"
    bad_web.write_text(
        'import urllib.request\nreq = urllib.request.Request("https://en.wikipedia.org", method="POST")\n',
        encoding="utf-8",
    )
    res2 = subprocess.run(
        [sys.executable, str(fake_repo / "scripts" / "arch_guard.py")],
        cwd=str(fake_repo),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode != 0
    assert "WEB_FETCH_GET_ONLY" in res2.stdout
