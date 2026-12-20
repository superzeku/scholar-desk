"""Slice 22 TDD tests: Topic-based organization, smart rename execution, and --topic alias.

Covers:
1. End-to-end CLI `sdesk organize --mode topic --rename --dry-run` -> execute -> `sdesk undo`
   with `.pdf`, `.docx`, `.pptx`, `.doc`, noisy filenames, and deterministic `-2` collision dedup.
2. End-to-end `sdesk index` + `sdesk search --topic algorithms` (and `--course` compatibility).
3. Local API (`127.0.0.1:0`): `POST /triage/preview` (`mode="topic", rename=True`),
   `POST /triage/execute` (403 without valid token, 200 COMMITTED with valid token),
   `POST /search` and `POST /ask` accepting `topic` alias.
4. Ring-1 negative containment (`--source-dir` escape, non-loopback `--llm-url`, offline LLM fallback,
   custom `--taxonomy`, and disk-collision deduplication without overwrite).
"""

from __future__ import annotations

import json
import socket
import threading
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from scholardesk.cli import main as cli_main
from scholardesk.db import connect_ro
from scholardesk.local_api import LocalAPIServer, create_local_api_server
from scholardesk.vault import compute_sha256


def _create_pdf_with_text(path: Path, text: str) -> None:
    """Create a valid single-page PDF containing searchable text using PyMuPDF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    try:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 540, 750), text)
        doc.save(str(path))
    finally:
        doc.close()


def _create_minimal_docx(path: Path, paragraphs: list[str]) -> None:
    """Create a minimal valid OOXML `.docx` archive with paragraph text."""
    path.parent.mkdir(parents=True, exist_ok=True)
    p_xml = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{p_xml}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", doc_xml)


def _create_minimal_pptx(path: Path, slides: list[str]) -> None:
    """Create a minimal valid OOXML `.pptx` archive with slide text."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, text in enumerate(slides, start=1):
            slide_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
                "<p:cSld><p:spTree><p:sp><p:txBody>"
                f"<a:p><a:r><a:t>{text}</a:t></a:r></a:p>"
                "</p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
            )
            zf.writestr(f"ppt/slides/slide{idx}.xml", slide_xml)


def _create_legacy_doc(path: Path, text: str) -> None:
    """Create a binary-like legacy `.doc` fixture with UTF-16LE text runs for offline extraction."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 32
    payload = text.encode("utf-16-le")
    path.write_bytes(header + payload + b"\x00" * 16)


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload, sort_keys=True).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8")
        return int(exc.code), json.loads(body)


@contextmanager
def _running_api_server(
    vault_root: Path,
    db_path: Path,
    lancedb_dir: Path,
) -> Iterator[LocalAPIServer]:
    server = create_local_api_server(
        host="127.0.0.1",
        port=0,
        vault_root=vault_root,
        db_path=db_path,
        lancedb_dir=lancedb_dir,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _init_temp_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    vault_root = tmp_path / "vault"
    db_path = tmp_path / "state" / "scholardesk.db"
    lancedb_dir = tmp_path / "state" / "lancedb"
    rc = cli_main(["init", "--vault", str(vault_root), "--db", str(db_path)])
    assert rc == 0
    return vault_root, db_path, lancedb_dir


def test_cli_topic_organize_dry_run_execute_collision_and_undo(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End-to-end CLI: dry-run (0 mutations) -> execute with rename + -2 collision -> undo restores all."""
    vault_root, db_path, _ = _init_temp_workspace(tmp_path)
    capsys.readouterr()

    # Populate Vault with mixed office/PDF files, noisy names, and two files colliding to the same clean name.
    f_py_1 = vault_root / "inbox" / "Python_Datascience (1).pdf"
    f_py_2 = vault_root / "inbox" / "Python_Datascience_Copy.pdf"
    f_algo_doc = vault_root / "inbox" / "quy hoạch dong.doc"
    f_sql_docx = vault_root / "inbox" / "Lecture_01.docx"
    f_dl_pptx = vault_root / "inbox" / "Slides_Final (2).pptx"

    _create_pdf_with_text(
        f_py_1,
        "Python Data Science Guide: import numpy and import pandas for dataframe analysis.",
    )
    _create_pdf_with_text(
        f_py_2,
        "Python Data Science Supplement: pandas dataframe and matplotlib plotting with pytest.",
    )
    _create_legacy_doc(
        f_algo_doc,
        "Dynamic programming and knapsack algorithms with time complexity analysis.",
    )
    _create_minimal_docx(
        f_sql_docx,
        ["PostgreSQL relational database tutorial: SELECT id FROM users WHERE active = 1 INNER JOIN orders."],
    )
    _create_minimal_pptx(
        f_dl_pptx,
        ["Deep learning transformer self-attention mechanism and PyTorch backpropagation."],
    )

    original_files = {
        "inbox/Python_Datascience (1).pdf": compute_sha256(f_py_1),
        "inbox/Python_Datascience_Copy.pdf": compute_sha256(f_py_2),
        "inbox/quy hoạch dong.doc": compute_sha256(f_algo_doc),
        "inbox/Lecture_01.docx": compute_sha256(f_sql_docx),
        "inbox/Slides_Final (2).pptx": compute_sha256(f_dl_pptx),
    }

    # 1. Dry-run MUST perform zero mutations and show Before -> After table with required columns.
    rc_dry = cli_main(
        [
            "organize",
            "--mode",
            "topic",
            "--rename",
            "--dry-run",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
        ]
    )
    assert rc_dry == 0
    dry_out = capsys.readouterr().out
    for col in ("source_rel_path", "topic_slug", "target_rel_path", "confidence", "source_stage", "reason"):
        assert col in dry_out
    assert "organized/python/python-datascience.pdf" in dry_out
    assert "organized/python/python-datascience-2.pdf" in dry_out
    assert "organized/algorithms/quy-hoach-dong.doc" in dry_out
    assert "organized/sql/" in dry_out
    assert "organized/deep-learning/" in dry_out
    assert "Dry run complete. Zero disk mutations performed." in dry_out

    # Zero mutations after dry-run
    for rel, expected_sha in original_files.items():
        path = vault_root / rel
        assert path.is_file()
        assert compute_sha256(path) == expected_sha

    # 2. Execute with --execute --yes (routed through FileOpsEngine + Lean 4 + WAL)
    rc_exec = cli_main(
        [
            "organize",
            "--mode",
            "topic",
            "--rename",
            "--execute",
            "--yes",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
        ]
    )
    assert rc_exec == 0
    exec_out = capsys.readouterr().out
    assert "[COMMITTED]" in exec_out

    assert (vault_root / "organized" / "python" / "python-datascience.pdf").is_file()
    assert compute_sha256(vault_root / "organized" / "python" / "python-datascience.pdf") == original_files[
        "inbox/Python_Datascience (1).pdf"
    ]
    assert (vault_root / "organized" / "python" / "python-datascience-2.pdf").is_file()
    assert compute_sha256(vault_root / "organized" / "python" / "python-datascience-2.pdf") == original_files[
        "inbox/Python_Datascience_Copy.pdf"
    ]
    assert (vault_root / "organized" / "algorithms" / "quy-hoach-dong.doc").is_file()
    assert compute_sha256(vault_root / "organized" / "algorithms" / "quy-hoach-dong.doc") == original_files[
        "inbox/quy hoạch dong.doc"
    ]
    sql_moved = list((vault_root / "organized" / "sql").glob("lecture-01*.docx"))
    assert len(sql_moved) == 1
    assert compute_sha256(sql_moved[0]) == original_files["inbox/Lecture_01.docx"]
    dl_moved = list((vault_root / "organized" / "deep-learning").glob("slides-final*.pptx"))
    assert len(dl_moved) == 1
    assert compute_sha256(dl_moved[0]) == original_files["inbox/Slides_Final (2).pptx"]

    for old_rel in original_files:
        assert not (vault_root / old_rel).exists()

    # Verify WAL file_ops_log recorded all 5 COMMITTED ops with ALLOW Lean verdict.
    conn = connect_ro(db_path)
    try:
        rows = conn.execute(
            "SELECT op_id, status, lean_verdict, human_approved FROM file_ops_log WHERE status = 'COMMITTED'"
        ).fetchall()
    finally:
        conn.close()
    assert len(rows) == 5
    for row in rows:
        assert row["lean_verdict"] == "ALLOW"
        assert row["human_approved"] == 1

    # 3. Undo all 5 operations via `sdesk undo` and verify exact original paths, filenames, and SHA-256.
    for _ in range(5):
        rc_undo = cli_main(["undo", "--vault", str(vault_root), "--db", str(db_path)])
        assert rc_undo == 0
        undo_out = capsys.readouterr().out
        assert "[ROLLED_BACK]" in undo_out
        assert "SHA-256 (VERIFIED):" in undo_out

    for rel, expected_sha in original_files.items():
        restored = vault_root / rel
        assert restored.is_file(), f"Expected restored file at {rel}"
        assert compute_sha256(restored) == expected_sha


def test_cli_index_and_search_with_topic_alias(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End-to-end: topic-organize -> `sdesk index` -> `sdesk search --topic algorithms` works cleanly."""
    vault_root, db_path, lancedb_dir = _init_temp_workspace(tmp_path)
    capsys.readouterr()

    algo_pdf = vault_root / "inbox" / "notes_dp_01.pdf"
    py_pdf = vault_root / "inbox" / "notes_py_01.pdf"
    _create_pdf_with_text(
        algo_pdf,
        "Dynamic programming solves knapsack and shortest path algorithms via optimal substructure.",
    )
    _create_pdf_with_text(
        py_pdf,
        "Python pandas dataframe and numpy vectorized operations for data science.",
    )

    assert (
        cli_main(
            [
                "organize",
                "--mode",
                "topic",
                "--rename",
                "--execute",
                "--yes",
                "--vault",
                str(vault_root),
                "--db",
                str(db_path),
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        cli_main(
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
    index_out = capsys.readouterr().out
    assert "algorithms" in index_out
    assert "python" in index_out

    # Query via --topic alias
    rc_search = cli_main(
        [
            "search",
            "dynamic programming knapsack",
            "--topic",
            "algorithms",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
            "--lancedb",
            str(lancedb_dir),
        ]
    )
    assert rc_search == 0
    search_out = capsys.readouterr().out
    assert "organized/algorithms/notes-dp-01" in search_out
    assert "organized/python/notes-py-01" not in search_out

    # Backward-compatible --course flag still works identically
    rc_course = cli_main(
        [
            "search",
            "dynamic programming knapsack",
            "--course",
            "algorithms",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
            "--lancedb",
            str(lancedb_dir),
        ]
    )
    assert rc_course == 0
    assert "organized/algorithms/notes-dp-01" in capsys.readouterr().out


def test_local_api_topic_preview_hitl_execute_and_search_topic_alias(
    tmp_path: Path,
) -> None:
    """Local API (127.0.0.1:0): topic preview, 403 without token, 200 COMMITTED with token, POST /search topic."""
    vault_root, db_path, lancedb_dir = _init_temp_workspace(tmp_path)

    src_file = vault_root / "inbox" / "Algo_Notes (1).pdf"
    _create_pdf_with_text(
        src_file,
        "Dynamic programming algorithms, dijkstra shortest path, and greedy algorithm proofs.",
    )
    original_sha = compute_sha256(src_file)

    with _running_api_server(vault_root, db_path, lancedb_dir) as server:
        # 1. POST /triage/preview with mode="topic", rename=True (sync mode)
        status, preview_body = _http_json(
            "POST",
            f"{server.base_url}/triage/preview",
            {
                "async_mode": False,
                "mode": "topic",
                "rename": True,
                "src_rel_path": "inbox/Algo_Notes (1).pdf",
            },
        )
        assert status == 200
        assert preview_body["ok"] is True
        assert preview_body["mode"] == "topic"
        assert len(preview_body["proposals"]) == 1
        prop = preview_body["proposals"][0]
        assert prop["topic_slug"] == "algorithms"
        assert prop["dst_rel_path"].startswith("organized/algorithms/algo-notes")
        assert prop["dst_rel_path"].endswith(".pdf")
        assert prop["file_sha256"] == ""  # Deferred strictly to Commit/staging
        assert prop["preview"]["lean_verdict"] == "ALLOW"
        assert src_file.is_file()  # Zero mutations on preview

        # 2. POST /triage/execute without valid approval_token -> HTTP 403
        status_403, body_403 = _http_json(
            "POST",
            f"{server.base_url}/triage/execute",
            {
                "approval_token": "",
                "dst_rel_path": prop["dst_rel_path"],
                "file_sha256": original_sha,
                "human_approved": True,
                "op_type": prop["op_type"],
                "src_rel_path": prop["src_rel_path"],
            },
        )
        assert status_403 == 403
        assert body_403["code"] == "APPROVAL_TOKEN_INVALID"
        assert src_file.is_file()

        # Forged token -> also HTTP 403
        status_forged, body_forged = _http_json(
            "POST",
            f"{server.base_url}/triage/execute",
            {
                "approval_token": "tok_forged_invalid_token_1234567890",
                "dst_rel_path": prop["dst_rel_path"],
                "file_sha256": original_sha,
                "human_approved": True,
                "op_type": prop["op_type"],
                "src_rel_path": prop["src_rel_path"],
            },
        )
        assert status_forged == 403
        assert body_forged["code"] == "APPROVAL_TOKEN_INVALID"

        # 3. POST /triage/execute with valid diff-bound approval_token -> HTTP 200 COMMITTED
        valid_token = server.file_ops.approval_store.issue(
            file_sha256=original_sha,
            src_rel_path=prop["src_rel_path"],
            dst_rel_path=prop["dst_rel_path"],
            op_type=prop["op_type"],
        )
        status_200, body_200 = _http_json(
            "POST",
            f"{server.base_url}/triage/execute",
            {
                "approval_token": valid_token,
                "dst_rel_path": prop["dst_rel_path"],
                "file_sha256": original_sha,
                "human_approved": True,
                "op_type": prop["op_type"],
                "src_rel_path": prop["src_rel_path"],
            },
        )
        assert status_200 == 200
        assert body_200["ok"] is True
        assert body_200["result"]["status"] == "COMMITTED"
        moved_file = vault_root / prop["dst_rel_path"]
        assert moved_file.is_file()
        assert compute_sha256(moved_file) == original_sha

        # 4. Index and verify POST /search accepts `topic` alias
        assert (
            cli_main(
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
        search_status, search_body = _http_json(
            "POST",
            f"{server.base_url}/search",
            {
                "query": "dijkstra dynamic programming",
                "topic": "algorithms",
                "top_k": 3,
            },
        )
        assert search_status == 200
        assert search_body["ok"] is True
        assert search_body["subject"] == "algorithms"
        assert len(search_body["hits"]) >= 1
        assert search_body["hits"][0]["rel_path"] == prop["dst_rel_path"]

        # Verify POST /ask also accepts `topic` alias (returns 200 REFUSED when llama-server offline, not 400)
        unused_port = _unused_loopback_port()
        ask_status, ask_body = _http_json(
            "POST",
            f"{server.base_url}/ask",
            {
                "llm_url": f"http://127.0.0.1:{unused_port}",
                "question": "Explain dynamic programming.",
                "topic": "algorithms",
            },
        )
        assert ask_status == 200
        assert ask_body["ok"] is True
        assert ask_body["answer"]["status"] == "REFUSED"


def test_ring1_negative_containment_source_dir_and_non_loopback_llm(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Ring-1: --source-dir outside VaultJail and non-loopback --llm-url MUST be blocked."""
    vault_root, db_path, lancedb_dir = _init_temp_workspace(tmp_path)
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir(parents=True, exist_ok=True)
    (outside_dir / "secret.txt").write_text("python numpy pandas", encoding="utf-8")
    capsys.readouterr()

    # 1. Traversal --source-dir rejected
    rc_trav = cli_main(
        [
            "organize",
            "--mode",
            "topic",
            "--source-dir",
            "../outside",
            "--dry-run",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
        ]
    )
    assert rc_trav == 1
    assert "VAULT_JAIL_VIOLATION" in capsys.readouterr().err

    # 2. Absolute outside --source-dir rejected
    rc_abs = cli_main(
        [
            "organize",
            "--mode",
            "topic",
            "--source-dir",
            str(outside_dir),
            "--dry-run",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
        ]
    )
    assert rc_abs == 1
    assert "VAULT_JAIL_VIOLATION" in capsys.readouterr().err

    # 3. Non-loopback --llm-url rejected
    rc_remote = cli_main(
        [
            "organize",
            "--mode",
            "topic",
            "--use-llm",
            "--llm-url",
            "https://api.openai.com/v1",
            "--dry-run",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
        ]
    )
    assert rc_remote == 1
    assert "NON_LOOPBACK_ENDPOINT" in capsys.readouterr().err

    # 4. Offline loopback --use-llm fails closed cleanly to deterministic fallback
    ambiguous = vault_root / "inbox" / "misc_note.txt"
    ambiguous.write_text("Random uncategorized note without strong keywords.", encoding="utf-8")
    unused_port = _unused_loopback_port()
    rc_offline = cli_main(
        [
            "organize",
            "--mode",
            "topic",
            "--rename",
            "--use-llm",
            "--llm-url",
            f"http://127.0.0.1:{unused_port}",
            "--dry-run",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
        ]
    )
    assert rc_offline == 0
    offline_out = capsys.readouterr().out
    assert "fallback" in offline_out
    assert "organized/general/" in offline_out

    # 5. Local API rejects non-loopback llm_url and escaping source_dir on /triage/preview
    with _running_api_server(vault_root, db_path, lancedb_dir) as server:
        st_llm, body_llm = _http_json(
            "POST",
            f"{server.base_url}/triage/preview",
            {
                "llm_url": "https://example.com/v1",
                "mode": "topic",
                "use_llm": True,
            },
        )
        assert st_llm == 400
        assert body_llm["code"] == "NON_LOOPBACK_ENDPOINT"

        st_dir, body_dir = _http_json(
            "POST",
            f"{server.base_url}/triage/preview",
            {
                "mode": "topic",
                "source_dir": "../outside",
            },
        )
        assert st_dir == 403
        assert body_dir["code"] == "VAULT_JAIL_VIOLATION"


def test_cli_topic_collision_with_existing_disk_file_and_custom_taxonomy(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Existing file on disk MUST never be overwritten; custom --taxonomy JSON works."""
    vault_root, db_path, _ = _init_temp_workspace(tmp_path)
    capsys.readouterr()

    # Pre-existing file at target destination
    existing = vault_root / "organized" / "quantum-computing" / "quantum-circuits.txt"
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_text("Original existing quantum circuits.", encoding="utf-8")
    existing_sha = compute_sha256(existing)

    # Incoming file that maps to the exact same destination via custom taxonomy
    incoming = vault_root / "inbox" / "Quantum_Circuits (1).txt"
    incoming.write_text("Qubit entanglement and quantum gate circuits.", encoding="utf-8")
    incoming_sha = compute_sha256(incoming)

    taxonomy_file = tmp_path / "custom_taxonomy.json"
    taxonomy_file.write_text(
        json.dumps({"quantum-computing": {"qubit": 4.0, "entanglement": 4.0}}),
        encoding="utf-8",
    )

    rc = cli_main(
        [
            "organize",
            "--mode",
            "topic",
            "--rename",
            "--source-dir",
            "inbox",
            "--taxonomy",
            str(taxonomy_file),
            "--execute",
            "--yes",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "organized/quantum-computing/quantum-circuits-2.txt" in out

    # Original file untouched; incoming deduplicated to -2
    assert compute_sha256(existing) == existing_sha
    deduped = vault_root / "organized" / "quantum-computing" / "quantum-circuits-2.txt"
    assert deduped.is_file()
    assert compute_sha256(deduped) == incoming_sha
