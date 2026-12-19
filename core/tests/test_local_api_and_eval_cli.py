"""TDD tests for Slice 19: Loopback-Only Local API Bridge (`127.0.0.1`) & `sdesk eval`/`serve` CLI.

100% offline: uses ephemeral `127.0.0.1:0` sockets, `DeterministicHashEmbedder`,
`LexicalOverlapReranker`, compiled `grounding_kernel.exe` / `file_safety_kernel.exe`,
and a local in-process mock llama-server.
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

from scholardesk.cli import main as cli_main
from scholardesk.db import connect_ro, init_db
from scholardesk.eval_runner import persist_eval_run, run_eval_suite
from scholardesk.llm_runtime import LoopbackOnlyError
from scholardesk.local_api import (
    DEFAULT_API_HOST,
    DEFAULT_API_PORT,
    MAX_REQUEST_BODY_BYTES,
    create_local_api_server,
)
from scholardesk.rag_schemas import DocumentChunk
from scholardesk.retrieval import DeterministicHashEmbedder, HybridRetriever
from scholardesk.vault import compute_sha256


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    raw_body: bytes | None = None,
) -> tuple[int, dict[str, Any]]:
    """Send a loopback HTTP request bypassing any system proxy and decode JSON response."""
    data: bytes | None = None
    headers: dict[str, str] = {}
    if raw_body is not None:
        data = raw_body
        headers["Content-Type"] = "application/json"
    elif payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=10.0) as resp:
            status = int(resp.status)
            body = json.loads(resp.read().decode("utf-8"))
            return status, body
    except urllib.error.HTTPError as exc:
        body = json.loads(exc.read().decode("utf-8"))
        return int(exc.code), body


@contextmanager
def _running_mock_llama(response_payload: dict[str, Any]) -> Iterator[str]:
    """Start an ephemeral loopback mock llama-server returning a fixed JSON completion."""
    content_str = json.dumps(response_payload, sort_keys=True)

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = {
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content_str},
                    }
                ]
            }
            raw = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def _setup_workspace(tmp_path: Path) -> tuple[Path, Path, Path, DocumentChunk]:
    vault_root = tmp_path / "vault"
    vault_root.mkdir(parents=True, exist_ok=True)
    (vault_root / "inbox").mkdir(exist_ok=True)
    (vault_root / "_archive").mkdir(exist_ok=True)

    db_path = init_db(tmp_path / "state" / "scholardesk.db")
    lancedb_dir = tmp_path / "state" / "lancedb"

    sample_file = vault_root / "CS201" / "CS201_Lecture01.txt"
    sample_file.parent.mkdir(parents=True, exist_ok=True)
    text = (
        "Dijkstra shortest path algorithm uses a min-priority queue to relax graph edges "
        "in O((V + E) log V) time when all edge weights are non-negative."
    )
    sample_file.write_text(text, encoding="utf-8")
    file_sha = compute_sha256(sample_file)

    chunk = DocumentChunk(
        chunk_id=f"{file_sha[:16]}_p1_c0",
        file_sha256=file_sha,
        rel_path="CS201/CS201_Lecture01.txt",
        filename="CS201_Lecture01.txt",
        subject="CS201",
        doc_type="lecture",
        page_number=1,
        page_start=1,
        page_end=1,
        chunk_index=0,
        char_offset=0,
        text=text,
    )
    other_chunk = DocumentChunk(
        chunk_id="deadbeef12345678_p1_c0",
        file_sha256="b" * 64,
        rel_path="PHYS101/PHYS101_Lecture01.txt",
        filename="PHYS101_Lecture01.txt",
        subject="PHYS101",
        doc_type="lecture",
        page_number=1,
        page_start=1,
        page_end=1,
        chunk_index=0,
        char_offset=0,
        text="Newton second law relates net force to mass times acceleration.",
    )
    retriever = HybridRetriever(
        lancedb_dir=lancedb_dir,
        vault_root=vault_root,
        db_path=db_path,
        embedder=DeterministicHashEmbedder(),
    )
    retriever.index_chunks([chunk, other_chunk])
    return vault_root, db_path, lancedb_dir, chunk


@contextmanager
def _running_local_api(
    *,
    vault_root: Path,
    db_path: Path,
    lancedb_dir: Path,
    llm_url: str = "http://127.0.0.1:8080",
    min_threshold_x1000: int = 500,
) -> Iterator[tuple[Any, str]]:
    server = create_local_api_server(
        host="127.0.0.1",
        port=0,
        vault_root=vault_root,
        db_path=db_path,
        lancedb_dir=lancedb_dir,
        llm_url=llm_url,
        min_threshold_x1000=min_threshold_x1000,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, server.base_url
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Ring-1 Negative Containment Tests (Loopback, Subject, Strict Schema, No DELETE)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "forbidden_host",
    ["0.0.0.0", "::", "192.168.1.10", "example.com", "10.0.0.5", ""],
)
def test_ring1_local_api_rejects_non_loopback_host_before_bind(
    tmp_path: Path,
    forbidden_host: str,
) -> None:
    vault_root, db_path, lancedb_dir, _ = _setup_workspace(tmp_path)
    with pytest.raises(LoopbackOnlyError):
        create_local_api_server(
            host=forbidden_host,
            port=0,
            vault_root=vault_root,
            db_path=db_path,
            lancedb_dir=lancedb_dir,
        )


def test_ring1_local_api_rejects_non_loopback_llm_url_at_startup(tmp_path: Path) -> None:
    vault_root, db_path, lancedb_dir, _ = _setup_workspace(tmp_path)
    with pytest.raises(LoopbackOnlyError):
        create_local_api_server(
            host="127.0.0.1",
            port=0,
            vault_root=vault_root,
            db_path=db_path,
            lancedb_dir=lancedb_dir,
            llm_url="https://api.openai.com/v1",
        )


def test_ring1_search_and_ask_reject_blank_subject_extra_fields_and_bad_json(
    tmp_path: Path,
) -> None:
    vault_root, db_path, lancedb_dir, _ = _setup_workspace(tmp_path)
    with _running_local_api(
        vault_root=vault_root,
        db_path=db_path,
        lancedb_dir=lancedb_dir,
    ) as (_srv, base_url):
        # Blank/omitted subject on /search defaults to All-Vault ("all")
        status, body = _http_json(
            f"{base_url}/search",
            method="POST",
            payload={"query": "Dijkstra", "subject": "   "},
        )
        assert status == 200
        assert body["ok"] is True
        assert body["subject"] == "all"
        assert len(body["hits"]) >= 1

        # Conflicting subject and topic on /search rejected with 400
        status, body = _http_json(
            f"{base_url}/search",
            method="POST",
            payload={"query": "Dijkstra", "subject": "CS201", "topic": "MATH101"},
        )
        assert status == 400
        assert body["ok"] is False
        assert body["code"] == "INVALID_REQUEST"

        # Extra forbidden field on /search (Pydantic ConfigDict(extra="forbid"))
        status, body = _http_json(
            f"{base_url}/search",
            method="POST",
            payload={"query": "Dijkstra", "subject": "CS201", "unexpected": True},
        )
        assert status == 400
        assert body["ok"] is False
        assert body["code"] == "INVALID_REQUEST"

        # Extra forbidden field on /ask
        status, body = _http_json(
            f"{base_url}/ask",
            method="POST",
            payload={"question": "What is Dijkstra?", "subject": "CS201", "extra_key": 1},
        )
        assert status == 400
        assert body["ok"] is False
        assert body["code"] == "INVALID_REQUEST"

        # Malformed JSON returns 400 cleanly without stack trace
        status, body = _http_json(
            f"{base_url}/search",
            method="POST",
            raw_body=b"{not-valid-json",
        )
        assert status == 400
        assert body["ok"] is False
        assert body["code"] == "INVALID_JSON"
        assert "Traceback" not in json.dumps(body)

        # Non-loopback llm_url override on /ask rejected
        status, body = _http_json(
            f"{base_url}/ask",
            method="POST",
            payload={
                "question": "Explain Dijkstra",
                "subject": "CS201",
                "llm_url": "https://api.anthropic.com",
            },
        )
        assert status == 400
        assert body["ok"] is False
        assert body["code"] == "NON_LOOPBACK_ENDPOINT"

        # Oversized body rejected cleanly with 413
        oversized = b'{"query": "' + (b"a" * (MAX_REQUEST_BODY_BYTES + 128)) + b'", "subject": "CS201"}'
        status, body = _http_json(
            f"{base_url}/search",
            method="POST",
            raw_body=oversized,
        )
        assert status == 413
        assert body["ok"] is False
        assert body["code"] == "PAYLOAD_TOO_LARGE"

        # DELETE method is completely forbidden (unrepresentable HardDelete)
        status, body = _http_json(f"{base_url}/sessions/abc", method="DELETE")
        assert status == 405
        assert body["ok"] is False
        assert body["code"] == "METHOD_NOT_ALLOWED"


# ---------------------------------------------------------------------------
# Ephemeral 127.0.0.1:0 Roundtrip Tests: Health, Search, Ask, Sessions, Evals
# ---------------------------------------------------------------------------


def test_local_api_health_search_ask_sessions_and_evals_roundtrip(tmp_path: Path) -> None:
    vault_root, db_path, lancedb_dir, chunk = _setup_workspace(tmp_path)

    # Persist one eval run so GET /evals and GET /evals/latest return real data
    report = run_eval_suite()
    persisted_run_id = persist_eval_run(db_path, report)

    grounded_llm_payload = {
        "answer_markdown": (
            "Dijkstra shortest path algorithm uses a min-priority queue to relax edges in "
            "O((V + E) log V) time [CS201_Lecture01.txt - Page 1]."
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
        "confidence": 0.94,
        "refusal_reason": None,
        "status": "GROUNDED",
        "subject": "CS201",
    }

    with _running_mock_llama(grounded_llm_payload) as mock_llm_url:
        with _running_local_api(
            vault_root=vault_root,
            db_path=db_path,
            lancedb_dir=lancedb_dir,
            llm_url=mock_llm_url,
            min_threshold_x1000=500,
        ) as (_srv, base_url):
            # 1. GET /health
            status, health = _http_json(f"{base_url}/health")
            assert status == 200
            assert health["ok"] is True
            assert health["db_ready"] is True
            assert health["vault_ready"] is True
            assert health["lancedb_ready"] is True

            # 2. POST /search (subject-isolated + calibrated rerank_score)
            status, search_res = _http_json(
                f"{base_url}/search",
                method="POST",
                payload={"query": "Dijkstra min-priority queue", "subject": "CS201", "top_k": 3},
            )
            assert status == 200
            assert search_res["ok"] is True
            assert search_res["subject"] == "CS201"
            assert len(search_res["hits"]) >= 1
            assert all(h["subject"] == "CS201" for h in search_res["hits"])
            assert search_res["hits"][0]["rerank_score"] is not None

            # 3. POST /ask with compiled Lean GroundingKernel + session persistence
            status, ask_res = _http_json(
                f"{base_url}/ask",
                method="POST",
                payload={
                    "question": "How does Dijkstra shortest path algorithm relax graph edges?",
                    "subject": "CS201",
                    "save_session": True,
                },
            )
            assert status == 200
            assert ask_res["ok"] is True
            assert ask_res["answer"]["status"] == "GROUNDED"
            assert len(ask_res["answer"]["citations"]) == 1
            assert ask_res["answer"]["citations"][0]["chunk_id"] == chunk.chunk_id
            session_id = ask_res["session_id"]
            assert isinstance(session_id, str) and len(session_id) > 0

            # 4. GET /sessions & GET /sessions/<id> & GET /sessions/<id>/messages
            status, sessions_res = _http_json(f"{base_url}/sessions")
            assert status == 200
            assert sessions_res["ok"] is True
            assert any(s["session_id"] == session_id for s in sessions_res["sessions"])

            status, session_detail = _http_json(f"{base_url}/sessions/{session_id}")
            assert status == 200
            assert session_detail["ok"] is True
            assert session_detail["session"]["session_id"] == session_id
            assert len(session_detail["messages"]) == 2

            status, session_msgs = _http_json(f"{base_url}/sessions/{session_id}/messages")
            assert status == 200
            assert session_msgs["ok"] is True
            assert len(session_msgs["messages"]) == 2

            # Unknown session returns 404
            status, missing_sess = _http_json(f"{base_url}/sessions/does-not-exist")
            assert status == 404
            assert missing_sess["ok"] is False
            assert missing_sess["code"] == "SESSION_NOT_FOUND"

            # 5. GET /evals & GET /evals/latest
            status, evals_res = _http_json(f"{base_url}/evals")
            assert status == 200
            assert evals_res["ok"] is True
            assert len(evals_res["runs"]) == 1
            assert evals_res["runs"][0]["run_id"] == persisted_run_id

            status, latest_res = _http_json(f"{base_url}/evals/latest")
            assert status == 200
            assert latest_res["ok"] is True
            assert latest_res["latest"]["run_id"] == persisted_run_id


# ---------------------------------------------------------------------------
# Ring-4 HITL Triage Endpoints: Preview + Execute (Forged Token -> 403, Valid -> 200)
# ---------------------------------------------------------------------------


def test_local_api_triage_preview_and_ring4_execute_containment(tmp_path: Path) -> None:
    vault_root, db_path, lancedb_dir, _ = _setup_workspace(tmp_path)
    inbox_file = vault_root / "inbox" / "CS201_Homework01.txt"
    inbox_file.write_text("Homework 1 graph algorithms", encoding="utf-8")
    file_sha = compute_sha256(inbox_file)

    with _running_local_api(
        vault_root=vault_root,
        db_path=db_path,
        lancedb_dir=lancedb_dir,
    ) as (server, base_url):
        # 1. Preview returns ALLOW diff without moving file
        status, preview_res = _http_json(
            f"{base_url}/triage/preview",
            method="POST",
            payload={
                "src_rel_path": "inbox/CS201_Homework01.txt",
                "dst_rel_path": "CS201/Assignments/CS201_Homework01.txt",
                "file_sha256": file_sha,
                "op_type": "move",
            },
        )
        assert status == 200
        assert preview_res["ok"] is True
        assert preview_res["preview"]["lean_verdict"] == "ALLOW"
        assert inbox_file.is_file()

        # 2. Execute with forged token -> 403 APPROVAL_TOKEN_INVALID, Vault untouched
        status, forged_res = _http_json(
            f"{base_url}/triage/execute",
            method="POST",
            payload={
                "approval_token": "hitl_forged_token_000000000000",
                "src_rel_path": "inbox/CS201_Homework01.txt",
                "dst_rel_path": "CS201/Assignments/CS201_Homework01.txt",
                "file_sha256": file_sha,
                "human_approved": True,
                "op_type": "move",
            },
        )
        assert status == 403
        assert forged_res["ok"] is False
        assert forged_res["code"] == "APPROVAL_TOKEN_INVALID"
        assert inbox_file.is_file()

        # 3. Execute with human_approved=False -> 403 APPROVAL_TOKEN_INVALID
        status, unapproved_res = _http_json(
            f"{base_url}/triage/execute",
            method="POST",
            payload={
                "approval_token": "hitl_some_token_000000000000",
                "src_rel_path": "inbox/CS201_Homework01.txt",
                "dst_rel_path": "CS201/Assignments/CS201_Homework01.txt",
                "file_sha256": file_sha,
                "human_approved": False,
                "op_type": "move",
            },
        )
        assert status == 403
        assert unapproved_res["ok"] is False
        assert unapproved_res["code"] == "APPROVAL_TOKEN_INVALID"
        assert inbox_file.is_file()

        # 4. Valid host-issued Ring-4 token commits move and logs COMMITTED in file_ops_log
        valid_token = server.file_ops.approval_store.issue(
            file_sha256=file_sha,
            src_rel_path="inbox/CS201_Homework01.txt",
            dst_rel_path="CS201/Assignments/CS201_Homework01.txt",
            op_type="move",
        )
        status, exec_res = _http_json(
            f"{base_url}/triage/execute",
            method="POST",
            payload={
                "approval_token": valid_token,
                "src_rel_path": "inbox/CS201_Homework01.txt",
                "dst_rel_path": "CS201/Assignments/CS201_Homework01.txt",
                "file_sha256": file_sha,
                "human_approved": True,
                "op_type": "move",
            },
        )
        assert status == 200
        assert exec_res["ok"] is True
        assert exec_res["result"]["status"] == "COMMITTED"
        assert not inbox_file.exists()
        assert (vault_root / "CS201" / "Assignments" / "CS201_Homework01.txt").is_file()

        conn = connect_ro(db_path)
        try:
            row = conn.execute(
                "SELECT status, lean_verdict, human_approved FROM file_ops_log WHERE op_id = ?",
                (exec_res["result"]["op_id"],),
            ).fetchone()
            assert row is not None
            assert row["status"] == "COMMITTED"
            assert row["lean_verdict"] == "ALLOW"
            assert int(row["human_approved"]) == 1
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# CLI Tests: `sdesk eval` & `sdesk serve`
# ---------------------------------------------------------------------------


def test_cli_eval_default_persist_history_and_calibrate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = init_db(tmp_path / "scholardesk.db")
    vault_root = tmp_path / "vault"
    vault_root.mkdir()

    # 1. Default run with --persist
    rc = cli_main(
        [
            "eval",
            "--db",
            str(db_path),
            "--vault",
            str(vault_root),
            "--threshold",
            "650",
            "--persist",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert "citation_rate" in captured.out
    assert "search_before_answer_rate" in captured.out
    assert "approval_before_move_rate" in captured.out
    assert "False Pass: 0" in captured.out
    assert "Persisted eval run:" in captured.out

    # 2. Read-only --history inspection
    rc_hist = cli_main(["eval", "--db", str(db_path), "--history"])
    hist_out = capsys.readouterr()
    assert rc_hist == 0
    assert "v1.0.0" in hist_out.out

    # Verify DB row persisted
    conn = connect_ro(db_path)
    try:
        count = int(conn.execute("SELECT COUNT(*) FROM eval_metrics").fetchone()[0])
        assert count == 1
        # Ring-1 check: connect_ro cannot write
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM eval_metrics")
    finally:
        conn.close()

    # 3. Calibration sweep (--calibrate)
    rc_cal = cli_main(["eval", "--calibrate"])
    cal_out = capsys.readouterr()
    assert rc_cal == 0
    assert "Recommended threshold" in cal_out.out
    assert "650" in cal_out.out


def test_cli_eval_exits_nonzero_when_false_pass_occurs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # At threshold 0, adversarial_low_score can slip through if threshold is disabled -> verify non-zero exit
    rc = cli_main(["eval", "--threshold", "0"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "False Pass:" in captured.out


def test_cli_serve_rejects_non_loopback_host_and_llm_url(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = init_db(tmp_path / "scholardesk.db")
    vault_root = tmp_path / "vault"
    vault_root.mkdir()

    # Non-loopback bind host rejected before socket bind
    rc_host = cli_main(
        [
            "serve",
            "--host",
            "0.0.0.0",
            "--port",
            str(DEFAULT_API_PORT),
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
        ]
    )
    err_host = capsys.readouterr().err
    assert rc_host == 1
    assert "NON_LOOPBACK" in err_host

    # Non-loopback LLM URL rejected before socket bind
    rc_llm = cli_main(
        [
            "serve",
            "--host",
            DEFAULT_API_HOST,
            "--llm-url",
            "https://api.openai.com/v1",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
        ]
    )
    err_llm = capsys.readouterr().err
    assert rc_llm == 1
    assert "NON_LOOPBACK" in err_llm


def test_local_api_all_vault_search_and_grounded_ask_across_subjects(tmp_path: Path) -> None:
    vault_root, db_path, lancedb_dir, cs_chunk = _setup_workspace(tmp_path)

    # Add a second subject document into LanceDB so vault-wide search spans multiple subjects
    math_file = vault_root / "MATH101" / "MATH101_Eigen.txt"
    math_file.parent.mkdir(parents=True, exist_ok=True)
    math_text = "Spectral theorem states every real symmetric matrix has real eigenvalues and orthogonal eigenvectors."
    math_file.write_text(math_text, encoding="utf-8")
    math_sha = compute_sha256(math_file)
    math_chunk = DocumentChunk(
        chunk_id=f"{math_sha[:16]}_p1_c0",
        file_sha256=math_sha,
        rel_path="MATH101/MATH101_Eigen.txt",
        filename="MATH101_Eigen.txt",
        subject="MATH101",
        doc_type="lecture",
        page_number=1,
        page_start=1,
        page_end=1,
        chunk_index=0,
        char_offset=0,
        text=math_text,
    )
    retriever = HybridRetriever(
        lancedb_dir=lancedb_dir,
        vault_root=vault_root,
        db_path=db_path,
        embedder=DeterministicHashEmbedder(),
    )
    retriever.index_chunks([math_chunk])

    all_vault_llm_payload = {
        "answer_markdown": (
            "The spectral theorem guarantees real eigenvalues for symmetric matrices "
            "[MATH101_Eigen.txt - Page 1]."
        ),
        "citations": [
            {
                "chunk_id": math_chunk.chunk_id,
                "filename": math_chunk.filename,
                "page_end": math_chunk.page_end,
                "page_number": math_chunk.page_number,
                "page_start": math_chunk.page_start,
                "quote_span": "every real symmetric matrix has real eigenvalues",
                "rel_path": math_chunk.rel_path,
            }
        ],
        "confidence": 0.94,
        "refusal_reason": None,
        "status": "GROUNDED",
        "subject": "all",
    }

    with _running_mock_llama(all_vault_llm_payload) as mock_llm_url:
        with _running_local_api(
            vault_root=vault_root,
            db_path=db_path,
            lancedb_dir=lancedb_dir,
            llm_url=mock_llm_url,
            min_threshold_x1000=300,
        ) as (_srv, base_url):
            # Omitted subject -> searches entire vault and finds MATH101
            status, body = _http_json(
                f"{base_url}/search",
                method="POST",
                payload={"query": "spectral theorem eigenvalues", "top_k": 5},
            )
            assert status == 200
            assert body["subject"] == "all"
            assert any(h["chunk_id"] == math_chunk.chunk_id for h in body["hits"])

            # Explicit subject="CS201" -> still strictly isolated (no MATH101 leakage)
            status, body = _http_json(
                f"{base_url}/search",
                method="POST",
                payload={"query": "spectral theorem eigenvalues", "subject": "CS201", "top_k": 5},
            )
            assert status == 200
            assert body["subject"] == "CS201"
            assert all(h["subject"] == "CS201" for h in body["hits"])

            # Topic-free /ask -> passes Pydantic + Lean 4 GroundingKernel verification
            status, body = _http_json(
                f"{base_url}/ask",
                method="POST",
                payload={"question": "What does the spectral theorem state about symmetric matrices?"},
            )
            assert status == 200
            assert body["ok"] is True
            assert body["answer"]["status"] == "GROUNDED"
            assert body["answer"]["subject"] == "all"
            assert body["answer"]["citations"][0]["chunk_id"] == math_chunk.chunk_id
            assert cs_chunk.chunk_id != math_chunk.chunk_id


def test_local_api_strict_cors_allowlist_and_preflight(tmp_path: Path) -> None:
    vault_root, db_path, lancedb_dir, _ = _setup_workspace(tmp_path)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    with _running_local_api(
        vault_root=vault_root,
        db_path=db_path,
        lancedb_dir=lancedb_dir,
    ) as (_srv, base_url):
        # Allowed Vite dev origin preflight
        req_ok = urllib.request.Request(
            f"{base_url}/health",
            method="OPTIONS",
            headers={"Origin": "http://localhost:5173"},
        )
        with opener.open(req_ok, timeout=5.0) as resp:
            assert resp.status == 204
            assert resp.headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"
            assert resp.headers.get("Access-Control-Allow-Origin") != "*"

        # Allowed Tauri origin on GET
        req_tauri = urllib.request.Request(
            f"{base_url}/health",
            method="GET",
            headers={"Origin": "tauri://localhost"},
        )
        with opener.open(req_tauri, timeout=5.0) as resp:
            assert resp.status == 200
            assert resp.headers.get("Access-Control-Allow-Origin") == "tauri://localhost"

        # Disallowed external origin rejected on OPTIONS with 403
        req_bad = urllib.request.Request(
            f"{base_url}/health",
            method="OPTIONS",
            headers={"Origin": "https://evil.example.com"},
        )
        try:
            opener.open(req_bad, timeout=5.0)
            pytest.fail("Expected HTTP 403 for disallowed CORS origin")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403
            err_body = json.loads(exc.read().decode("utf-8"))
            assert err_body["code"] == "CORS_ORIGIN_FORBIDDEN"
            assert exc.headers.get("Access-Control-Allow-Origin") is None


def test_local_api_enriched_health_topics_index_approve_execute_undo_history(
    tmp_path: Path,
) -> None:
    vault_root, db_path, lancedb_dir, _ = _setup_workspace(tmp_path)
    inbox_file = vault_root / "inbox" / "neural_networks_notes.txt"
    inbox_file.parent.mkdir(parents=True, exist_ok=True)
    inbox_file.write_text("Backpropagation computes gradients for neural network weights.", encoding="utf-8")
    inbox_sha = compute_sha256(inbox_file)

    with _running_local_api(
        vault_root=vault_root,
        db_path=db_path,
        lancedb_dir=lancedb_dir,
    ) as (_srv, base_url):
        # 1. Enriched GET /health
        status, health = _http_json(f"{base_url}/health", method="GET")
        assert status == 200
        assert health["ok"] is True
        assert isinstance(health["llm_ready"], bool)
        assert health["llm_url"].startswith("http://127.0.0.1:")
        assert health["vault_root"] == str(vault_root.resolve())
        assert health["db_path"] == str(db_path.resolve())
        assert health["lancedb_dir"] == str(lancedb_dir.resolve())

        # 2. POST /index + GET /topics
        status, idx_res = _http_json(f"{base_url}/index", method="POST", payload={})
        assert status == 200
        assert idx_res["ok"] is True
        assert idx_res["indexed_count"] >= 1
        assert idx_res["total_chunks"] >= 1

        status, topics_res = _http_json(f"{base_url}/topics", method="GET")
        assert status == 200
        assert topics_res["ok"] is True
        assert "CS201" in topics_res["topics"]

        # 3. POST /triage/approve rejects human_confirmed=False
        dst_rel = "machine-learning/neural_networks_notes.txt"
        status, denied = _http_json(
            f"{base_url}/triage/approve",
            method="POST",
            payload={
                "src_rel_path": "inbox/neural_networks_notes.txt",
                "dst_rel_path": dst_rel,
                "file_sha256": inbox_sha,
                "op_type": "move",
                "human_confirmed": False,
            },
        )
        assert status == 403
        assert denied["code"] == "APPROVAL_REQUIRED"

        # 4. POST /triage/approve issues single-use token -> POST /triage/execute commits
        status, approved = _http_json(
            f"{base_url}/triage/approve",
            method="POST",
            payload={
                "src_rel_path": "inbox/neural_networks_notes.txt",
                "dst_rel_path": dst_rel,
                "file_sha256": inbox_sha,
                "op_type": "move",
                "human_confirmed": True,
            },
        )
        assert status == 200
        assert approved["ok"] is True
        token = approved["approval_token"]
        assert token.startswith("hitl_")

        status, exec_res = _http_json(
            f"{base_url}/triage/execute",
            method="POST",
            payload={
                "approval_token": token,
                "src_rel_path": "inbox/neural_networks_notes.txt",
                "dst_rel_path": dst_rel,
                "file_sha256": inbox_sha,
                "human_approved": True,
                "op_type": "move",
            },
        )
        assert status == 200
        assert exec_res["result"]["status"] == "COMMITTED"
        op_id = exec_res["result"]["op_id"]
        assert (vault_root / dst_rel).is_file()
        assert not inbox_file.exists()

        # 5. GET /file-ops/history shows committed op
        status, hist = _http_json(f"{base_url}/file-ops/history?limit=10", method="GET")
        assert status == 200
        assert hist["ok"] is True
        assert any(op["op_id"] == op_id and op["status"] == "COMMITTED" for op in hist["operations"])

        # 6. POST /triage/undo rolls back committed op and restores file
        status, undo_res = _http_json(f"{base_url}/triage/undo", method="POST", payload={})
        assert status == 200
        assert undo_res["ok"] is True
        assert undo_res["result"]["status"] == "ROLLED_BACK"
        assert inbox_file.is_file()
        assert not (vault_root / dst_rel).exists()
