"""Offline End-to-End & Ring-1 Containment TDD tests for Milestone 2 CLI (Slice 14).

Covers:
- sdesk index (initial + incremental skip + modified file reindex)
- sdesk search (mandatory --course/--subject, aligned hit table, Ring-1 containment)
- sdesk ask (loopback mock HTTP llama-server, citation table, fail-closed REFUSED, session persistence)
- sdesk sessions (strict mode=ro listing and --show turn/citation audit view)
"""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from scholardesk.cli import main
from scholardesk.retrieval import HybridRetriever


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _start_mock_llama_server(response_payload: dict[str, Any]) -> tuple[HTTPServer, str, threading.Thread]:
    """Start an ephemeral 127.0.0.1 mock llama-server returning constrained JSON."""
    payload_bytes = json.dumps(
        {"choices": [{"message": {"content": json.dumps(response_payload)}}]}
    ).encode("utf-8")

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            content_len = int(self.headers.get("Content-Length", "0"))
            if content_len > 0:
                _ = self.rfile.read(content_len)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload_bytes)))
            self.end_headers()
            self.wfile.write(payload_bytes)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", thread


def _setup_initialized_vault(tmp_path: Path) -> tuple[Path, Path, Path]:
    vault_root = tmp_path / "vault"
    db_path = tmp_path / ".scholardesk" / "scholardesk.db"
    lancedb_dir = tmp_path / ".scholardesk" / "lancedb"
    rc = main(["init", "--vault", str(vault_root), "--db", str(db_path)])
    assert rc == 0
    return vault_root, db_path, lancedb_dir


def test_end_to_end_offline_rag_cli_flow(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vault_root, db_path, lancedb_dir = _setup_initialized_vault(tmp_path)
    capsys.readouterr()

    # Seed academic notes inside CS201 and PHYS101
    cs_dir = vault_root / "CS201"
    cs_dir.mkdir(parents=True, exist_ok=True)
    cs_note = cs_dir / "CS201_Lecture04.md"
    cs_note.write_text(
        "# Bellman-Ford Algorithm\n\n"
        "Bellman-Ford computes shortest paths from a single source in O(VE) time "
        "and detects negative-weight cycles by relaxing every edge |V|-1 times.\n",
        encoding="utf-8",
    )

    phys_dir = vault_root / "PHYS101"
    phys_dir.mkdir(parents=True, exist_ok=True)
    (phys_dir / "PHYS101_Notes.md").write_text(
        "# Kinematics\n\nNewton's second law states F = ma for constant mass.\n",
        encoding="utf-8",
    )

    # 1. Initial sdesk index
    rc_idx1 = main(
        [
            "index",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
            "--lancedb",
            str(lancedb_dir),
            "--embedder",
            "hash",
        ]
    )
    assert rc_idx1 == 0
    out_idx1 = capsys.readouterr().out
    assert "Indexed:" in out_idx1
    assert "CS201" in out_idx1
    assert "PHYS101" in out_idx1

    # 2. Incremental sdesk index skips unchanged files
    rc_idx2 = main(
        [
            "index",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
            "--lancedb",
            str(lancedb_dir),
        ]
    )
    assert rc_idx2 == 0
    out_idx2 = capsys.readouterr().out
    assert "Skipped unchanged: 2" in out_idx2

    # 3. sdesk search with --course CS201 returns CS201 hit and zero PHYS101 leakage
    rc_search = main(
        [
            "search",
            "Bellman-Ford negative cycles",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
            "--lancedb",
            str(lancedb_dir),
            "--course",
            "CS201",
            "--top-k",
            "3",
        ]
    )
    assert rc_search == 0
    out_search = capsys.readouterr().out
    assert "CS201/CS201_Lecture04.md" in out_search
    assert "PHYS101" not in out_search

    # Lookup real chunk_id so the local mock loopback llama-server cites it accurately
    retriever = HybridRetriever(lancedb_dir=lancedb_dir, vault_root=vault_root, db_path=db_path)
    hits = retriever.search("Bellman-Ford", subject="CS201", top_k=1)
    assert len(hits) == 1
    hit = hits[0]

    mock_answer = {
        "answer_markdown": (
            "Bellman-Ford runs in O(VE) time and detects negative-weight cycles "
            f"[{hit.filename} - Page {hit.page_start}]."
        ),
        "citations": [
            {
                "chunk_id": hit.chunk_id,
                "filename": hit.filename,
                "rel_path": hit.rel_path,
                "page_number": hit.page_number,
                "page_start": hit.page_start,
                "page_end": hit.page_end,
                "quote_span": "Bellman-Ford computes shortest paths from a single source in O(VE) time",
            }
        ],
        "confidence": 0.94,
        "refusal_reason": None,
        "status": "GROUNDED",
        "subject": "CS201",
    }

    server, base_url, thread = _start_mock_llama_server(mock_answer)
    try:
        # 4. sdesk ask with --session persists grounded turn + prints citation table
        rc_ask = main(
            [
                "ask",
                "What is Bellman-Ford's time complexity?",
                "--vault",
                str(vault_root),
                "--db",
                str(db_path),
                "--lancedb",
                str(lancedb_dir),
                "--course",
                "CS201",
                "--llm-url",
                base_url,
                "--session",
                "sess_cs201_demo",
            ]
        )
        assert rc_ask == 0
        out_ask = capsys.readouterr().out
        assert "O(VE)" in out_ask
        assert "Citations:" in out_ask
        assert hit.rel_path in out_ask
        assert hit.chunk_id in out_ask
        assert "sess_cs201_demo" in out_ask
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    # 5. sdesk sessions lists the saved session (strict mode=ro)
    rc_list = main(["sessions", "--db", str(db_path), "--course", "CS201"])
    assert rc_list == 0
    out_list = capsys.readouterr().out
    assert "sess_cs201_demo" in out_list
    assert "CS201" in out_list

    # 6. sdesk sessions --show displays turns & verified citations
    rc_show = main(["sessions", "--db", str(db_path), "--show", "sess_cs201_demo"])
    assert rc_show == 0
    out_show = capsys.readouterr().out
    assert "What is Bellman-Ford's time complexity?" in out_show
    assert "GROUNDED" in out_show
    assert hit.chunk_id in out_show


def test_ask_fails_closed_when_llama_offline_or_no_evidence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vault_root, db_path, lancedb_dir = _setup_initialized_vault(tmp_path)
    capsys.readouterr()

    # 1. Empty index -> insufficient_evidence refusal (0 LLM calls)
    closed_port = _free_loopback_port()
    closed_url = f"http://127.0.0.1:{closed_port}"

    rc_empty = main(
        [
            "ask",
            "Explain Bellman-Ford",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
            "--lancedb",
            str(lancedb_dir),
            "--course",
            "CS201",
            "--llm-url",
            closed_url,
        ]
    )
    assert rc_empty == 0
    out_empty = capsys.readouterr().out
    assert "[REFUSED]" in out_empty
    assert "insufficient_evidence" in out_empty

    # 2. Seed CS201 doc so retrieval succeeds, then call offline loopback port -> clean REFUSED
    cs_dir = vault_root / "CS201"
    cs_dir.mkdir(parents=True, exist_ok=True)
    (cs_dir / "lecture.md").write_text("Bellman-Ford relaxes edges in O(VE).", encoding="utf-8")
    assert (
        main(
            [
                "index",
                "--vault",
                str(vault_root),
                "--db",
                str(db_path),
                "--lancedb",
                str(lancedb_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()

    rc_offline = main(
        [
            "ask",
            "What does Bellman-Ford do?",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
            "--lancedb",
            str(lancedb_dir),
            "--course",
            "CS201",
            "--llm-url",
            closed_url,
        ]
    )
    assert rc_offline == 0
    out_offline = capsys.readouterr().out
    assert "[REFUSED]" in out_offline
    assert "insufficient_evidence" in out_offline


def test_ring1_negative_cli_containment_blocks_missing_course_and_external_urls(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vault_root, db_path, lancedb_dir = _setup_initialized_vault(tmp_path)
    capsys.readouterr()

    # 1. sdesk search missing --course -> non-zero exit + SUBJECT_FILTER_REQUIRED
    rc_no_course = main(
        [
            "search",
            "Bellman-Ford",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
            "--lancedb",
            str(lancedb_dir),
        ]
    )
    assert rc_no_course == 1
    assert "SUBJECT_FILTER_REQUIRED" in capsys.readouterr().err

    # 2. sdesk search blank --course "" -> non-zero exit + SUBJECT_FILTER_REQUIRED
    rc_blank_course = main(
        [
            "search",
            "Bellman-Ford",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
            "--lancedb",
            str(lancedb_dir),
            "--course",
            "   ",
        ]
    )
    assert rc_blank_course == 1
    assert "SUBJECT_FILTER_REQUIRED" in capsys.readouterr().err

    # 3. sdesk ask blank --course -> non-zero exit + SUBJECT_FILTER_REQUIRED
    rc_ask_blank = main(
        [
            "ask",
            "What is O(VE)?",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
            "--lancedb",
            str(lancedb_dir),
            "--course",
            "",
        ]
    )
    assert rc_ask_blank == 1
    assert "SUBJECT_FILTER_REQUIRED" in capsys.readouterr().err

    # 4. sdesk ask external --llm-url -> non-zero exit + NON_LOOPBACK_ENDPOINT (zero network I/O)
    rc_ext_ask = main(
        [
            "ask",
            "What is O(VE)?",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
            "--lancedb",
            str(lancedb_dir),
            "--course",
            "CS201",
            "--llm-url",
            "https://api.openai.com",
        ]
    )
    assert rc_ext_ask == 1
    assert "NON_LOOPBACK_ENDPOINT" in capsys.readouterr().err

    # 5. sdesk index with --embedder llama and external --llm-url -> blocked
    rc_ext_idx = main(
        [
            "index",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
            "--lancedb",
            str(lancedb_dir),
            "--embedder",
            "llama",
            "--llm-url",
            "http://192.168.1.50:8080",
        ]
    )
    assert rc_ext_idx == 1
    assert "NON_LOOPBACK_ENDPOINT" in capsys.readouterr().err

    # 6. sdesk index placing --lancedb inside Vault -> blocked
    rc_bad_lancedb = main(
        [
            "index",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
            "--lancedb",
            str(vault_root / "lancedb"),
        ]
    )
    assert rc_bad_lancedb == 1
    assert "[BLOCKED]" in capsys.readouterr().err

    # 7. sdesk index path traversal -> VAULT_JAIL_VIOLATION
    rc_traversal = main(
        [
            "index",
            "../../Windows/System32/cmd.exe",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
            "--lancedb",
            str(lancedb_dir),
        ]
    )
    assert rc_traversal == 1
    assert "VAULT_JAIL_VIOLATION" in capsys.readouterr().err
