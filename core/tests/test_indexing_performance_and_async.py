"""Unit & performance benchmark tests for high-throughput Vault scanning, stat-cache,
parallel/batched indexing, recursive pruned triage, and non-blocking async indexing APIs.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from scholardesk.db import connect_ro, connect_rw, init_db
from scholardesk.ingestion import SUPPORTED_EXTENSIONS, VaultIngestor
from scholardesk.local_api import create_local_api_server
from scholardesk.retrieval import DeterministicHashEmbedder, HybridRetriever
from scholardesk.vault import SUPPORTED_STUDY_EXTENSIONS, scan_directory_fast


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


@contextmanager
def _running_api(
    *,
    vault_root: Path,
    db_path: Path,
    lancedb_dir: Path,
    inbox_dir: Path | None = None,
):
    server = create_local_api_server(
        host="127.0.0.1",
        port=0,
        vault_root=vault_root,
        db_path=db_path,
        lancedb_dir=lancedb_dir,
        embedder=DeterministicHashEmbedder(),
        inbox_dir=inbox_dir,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, server.base_url
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _create_noisy_tree(root: Path, *, junk_files_per_dir: int = 500, study_docs: int = 100) -> None:
    """Build a synthetic noisy folder tree mimicking real dev/study drives."""
    junk_roots = [
        root / "project_web" / "node_modules" / "lodash",
        root / "ml_repo" / ".venv" / "lib" / "site-packages",
        root / "ml_repo" / ".git" / "objects",
        root / "rust_lab" / "target" / "debug",
    ]
    for jdir in junk_roots:
        jdir.mkdir(parents=True, exist_ok=True)
        for idx in range(junk_files_per_dir):
            # Include .md/.txt inside pruned dirs to prove pruning skips entire subtrees.
            (jdir / f"junk_{idx:04d}.md").write_text(f"junk payload {idx}", encoding="utf-8")

    # Unsupported binaries & temp files in non-pruned study folders
    (root / "CS101").mkdir(parents=True, exist_ok=True)
    (root / "CS101" / "~$draft.docx").write_bytes(b"lock")
    (root / "CS101" / ".DS_Store").write_bytes(b"mac")
    (root / "CS101" / "Thumbs.db").write_bytes(b"win")
    (root / "CS101" / "lecture_video.mp4").write_bytes(b"\x00\x00\x00\x18ftyp")
    (root / "CS101" / "archive_backup.zip").write_bytes(b"PK\x03\x04")
    (root / "CS101" / "diagram.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    # Nested valid study docs across multiple subjects
    subjects = ("CS101", "Algorithms", "MachineLearning", "Databases")
    for idx in range(study_docs):
        subj = subjects[idx % len(subjects)]
        sub_dir = root / subj / f"week_{(idx % 10) + 1:02d}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        doc_path = sub_dir / f"lecture_{idx:03d}.md"
        doc_path.write_text(
            f"# {subj} Lecture {idx}\n\n"
            f"Dynamic programming, Bellman-Ford shortest paths, and relational B-tree indexes "
            f"explained for topic {subj} unit {idx}.\n" * 6,
            encoding="utf-8",
        )


def test_walk_time_pruning_skips_system_dirs_and_unsupported_files(tmp_path: Path) -> None:
    vault_root = tmp_path / "vault"
    vault_root.mkdir(parents=True)

    # Pruned system/build directories with study-looking files inside
    for pruned in ("node_modules", ".venv", ".git", "target", "dist", "__pycache__"):
        pdir = vault_root / "workspace" / pruned / "nested"
        pdir.mkdir(parents=True)
        (pdir / "should_never_appear.md").write_text("pruned content", encoding="utf-8")

    # Nested valid study files in inbox/ and vault subjects
    nested_inbox = vault_root / "inbox" / "term1" / "algo"
    nested_inbox.mkdir(parents=True)
    (nested_inbox / "dp_notes.md").write_text("# Dynamic Programming", encoding="utf-8")

    nested_subj = vault_root / "CS201" / "lectures"
    nested_subj.mkdir(parents=True)
    (nested_subj / "graphs.txt").write_text("Dijkstra shortest path.", encoding="utf-8")

    # Temp/hidden/unsupported binaries
    (nested_subj / "~$lock.docx").write_bytes(b"lock")
    (nested_subj / ".DS_Store").write_bytes(b"mac")
    (nested_subj / "Thumbs.db").write_bytes(b"win")
    (nested_subj / "photo.png").write_bytes(b"png")
    (nested_subj / "tool.exe").write_bytes(b"mz")

    scan_index = scan_directory_fast(vault_root, allowed_extensions=SUPPORTED_EXTENSIONS)
    rel_paths = [entry.rel_path for entry in scan_index.files]
    assert rel_paths == ["CS201/lectures/graphs.txt", "inbox/term1/algo/dp_notes.md"]
    assert scan_index.pruned_dirs_count == 6
    assert scan_index.ignored_unsupported_count == 5

    # Study extension scan (used by Inbox/Triage) also skips pruned dirs and binaries
    scan_triage = scan_directory_fast(vault_root, allowed_extensions=SUPPORTED_STUDY_EXTENSIONS)
    assert [entry.rel_path for entry in scan_triage.files] == [
        "CS201/lectures/graphs.txt",
        "inbox/term1/algo/dp_notes.md",
    ]
    assert scan_triage.pruned_dirs_count == 6
    assert scan_triage.ignored_unsupported_count == 5


def test_stat_cache_skips_unchanged_without_hashing_or_parsing_and_reindexes_on_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scholardesk.ingestion as ingestion_mod

    vault_root = tmp_path / "vault"
    note_path = vault_root / "CS101" / "notes.md"
    note_path.parent.mkdir(parents=True)
    note_path.write_text("Initial graph theory notes about BFS and DFS.", encoding="utf-8")

    db_path = init_db(tmp_path / "state" / "scholardesk.db")
    ingestor = VaultIngestor(vault_root=vault_root, db_path=db_path)

    # Cold index populates mtime_ns + file_size_bytes in SQLite
    first = ingestor.ingest_vault()
    assert first.indexed_count == 1
    assert first.skipped_count == 0

    conn = connect_ro(db_path)
    try:
        row = conn.execute("SELECT mtime_ns, file_size_bytes FROM documents").fetchone()
    finally:
        conn.close()
    assert row is not None
    assert int(row["mtime_ns"]) > 0
    assert int(row["file_size_bytes"]) == note_path.stat().st_size

    # Spy on compute_sha256 and extract_pages: incremental run MUST NOT call either!
    hash_calls = 0
    parse_calls = 0
    orig_hash = ingestion_mod.compute_sha256
    orig_extract = ingestion_mod.extract_pages

    def _spy_hash(path: Path) -> str:
        nonlocal hash_calls
        hash_calls += 1
        return orig_hash(path)

    def _spy_extract(path: Path) -> list[tuple[int, str]]:
        nonlocal parse_calls
        parse_calls += 1
        return orig_extract(path)

    monkeypatch.setattr(ingestion_mod, "compute_sha256", _spy_hash)
    monkeypatch.setattr(ingestion_mod, "extract_pages", _spy_extract)

    second = ingestor.ingest_vault(force=False)
    assert second.skipped_count == 1
    assert second.indexed_count == 0
    assert hash_calls == 0, "Stat-cache hit must skip compute_sha256 completely"
    assert parse_calls == 0, "Stat-cache hit must skip extract_pages completely"

    # Modify file content & bump mtime_ns -> MUST detect change and reindex
    note_path.write_text(
        "Updated graph theory notes with Bellman-Ford negative cycle detection and A* search.",
        encoding="utf-8",
    )
    st = note_path.stat()
    os.utime(note_path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))

    third = ingestor.ingest_vault(force=False)
    assert third.reindexed_count == 1
    assert third.skipped_count == 0
    assert hash_calls == 1
    assert parse_calls == 1


def test_backward_compatible_mtime_migration_on_legacy_db(tmp_path: Path) -> None:
    """Pre-existing SQLite DB without `mtime_ns` column migrates cleanly without losing rows."""
    vault_root = tmp_path / "vault"
    note_path = vault_root / "CS101" / "legacy.md"
    note_path.parent.mkdir(parents=True)
    note_path.write_text("Legacy document before stat-cache migration.", encoding="utf-8")

    db_path = tmp_path / "state" / "legacy.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            PRAGMA journal_mode = WAL;
            CREATE TABLE documents (
                file_sha256 TEXT PRIMARY KEY,
                vault_rel_path TEXT NOT NULL UNIQUE,
                filename TEXT NOT NULL,
                subject TEXT NOT NULL,
                doc_type TEXT NOT NULL,
                page_count INTEGER NOT NULL DEFAULT 0,
                file_size_bytes INTEGER NOT NULL,
                is_archived INTEGER NOT NULL DEFAULT 0,
                indexed_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            );
            CREATE TABLE file_ops_log (
                op_id TEXT PRIMARY KEY,
                file_sha256 TEXT NOT NULL
            );
            """
        )
        conn.commit()
    finally:
        conn.close()

    ingestor = VaultIngestor(vault_root=vault_root, db_path=db_path)
    summary = ingestor.ingest_vault()
    assert summary.indexed_count == 1

    # Verify mtime_ns column now exists and second run skips via stat-cache
    rw = connect_rw(db_path)
    try:
        cols = {str(r[1]) for r in rw.execute("PRAGMA table_info(documents)").fetchall()}
    finally:
        rw.close()
    assert "mtime_ns" in cols

    second = ingestor.ingest_vault()
    assert second.skipped_count == 1


def test_benchmark_noisy_tree_cold_vs_incremental_speedup(tmp_path: Path) -> None:
    """Benchmark on synthetic noisy tree: 2,000 junk files in pruned dirs + 100 nested study docs."""
    vault_root = tmp_path / "vault"
    vault_root.mkdir(parents=True)
    _create_noisy_tree(vault_root, junk_files_per_dir=500, study_docs=100)

    db_path = init_db(tmp_path / "state" / "scholardesk.db")
    lancedb_dir = tmp_path / "state" / "lancedb"
    retriever = HybridRetriever(
        lancedb_dir=lancedb_dir,
        vault_root=vault_root,
        db_path=db_path,
        embedder=DeterministicHashEmbedder(),
    )
    ingestor = VaultIngestor(vault_root=vault_root, db_path=db_path)

    # Cold index (walk-time pruning + parallel parse + bulk SQLite + batched LanceDB)
    t_cold_0 = time.perf_counter()
    cold_chunks_written = 0
    pending_chunks: list[Any] = []
    pending_prev: list[str] = []

    def _flush_batch(chunks_batch: list[Any], prev_shas: list[str]) -> int:
        nonlocal cold_chunks_written
        pending_chunks.extend(chunks_batch)
        pending_prev.extend(prev_shas)
        if len(pending_chunks) >= 500:
            written = retriever.index_chunks(pending_chunks, previous_sha256s=pending_prev)
            cold_chunks_written += written
            pending_chunks.clear()
            pending_prev.clear()
            return written
        return 0

    cold_summary = ingestor.ingest_vault(
        on_batch_chunks=_flush_batch,
        collect_results=False,
    )
    if pending_chunks or pending_prev:
        cold_chunks_written += retriever.index_chunks(pending_chunks, previous_sha256s=pending_prev)
    cold_elapsed_ms = (time.perf_counter() - t_cold_0) * 1000.0
    cold_fps = 100.0 / max(cold_elapsed_ms / 1000.0, 0.0001)

    assert cold_summary.indexed_count == 100
    assert cold_summary.pruned_dirs_count == 4
    assert cold_summary.ignored_unsupported_count == 6
    assert cold_chunks_written >= 100

    # Incremental re-index (stat-cache pre-filter: 0 opens, 0 hashes, 0 parses, 0 LanceDB writes)
    t_inc_0 = time.perf_counter()
    inc_summary = ingestor.ingest_vault(collect_results=False)
    inc_elapsed_ms = (time.perf_counter() - t_inc_0) * 1000.0
    inc_fps = 100.0 / max(inc_elapsed_ms / 1000.0, 0.0001)
    speedup_ratio = cold_elapsed_ms / max(inc_elapsed_ms, 0.01)

    print(
        f"\n[BENCHMARK] 2,000 pruned junk + 100 study docs | "
        f"cold={cold_elapsed_ms:.2f}ms ({cold_fps:.1f} files/s, {cold_chunks_written} chunks) | "
        f"incremental={inc_elapsed_ms:.2f}ms ({inc_fps:.1f} files/s) | "
        f"speedup={speedup_ratio:.1f}x"
    )

    assert inc_summary.skipped_count == 100
    assert inc_summary.indexed_count == 0
    assert inc_summary.pruned_dirs_count == 4
    assert inc_elapsed_ms < cold_elapsed_ms
    assert speedup_ratio >= 5.0


def test_async_index_endpoint_status_polling_and_cooperative_cancel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault_root = tmp_path / "vault"
    for i in range(12):
        p = vault_root / "CS101" / f"doc_{i:02d}.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# Doc {i}\n\nAlgorithm analysis for item {i}.\n" * 4, encoding="utf-8")
    # Add pruned directory
    (vault_root / "node_modules" / "pkg").mkdir(parents=True)
    (vault_root / "node_modules" / "pkg" / "readme.md").write_text("ignored", encoding="utf-8")

    db_path = init_db(tmp_path / "state" / "scholardesk.db")
    lancedb_dir = tmp_path / "state" / "lancedb"

    with _running_api(vault_root=vault_root, db_path=db_path, lancedb_dir=lancedb_dir) as (_srv, base_url):
        # 1. POST /index with default async_mode=True returns HTTP 202 immediately
        status, start_body = _http_json(f"{base_url}/index", method="POST", payload={})
        assert status == 202
        assert start_body["ok"] is True
        assert start_body["status"] == "running"
        assert isinstance(start_body["job_id"], str) and start_body["job_id"].startswith("idx_")

        # 2. Poll GET /index/status until "done"
        deadline = time.perf_counter() + 15.0
        final_status: dict[str, Any] = {}
        while time.perf_counter() < deadline:
            st_code, snap = _http_json(f"{base_url}/index/status", method="GET")
            assert st_code == 200
            assert snap["ok"] is True
            final_status = snap
            if not snap["running"] and snap["status"] != "running":
                break
            time.sleep(0.05)

        assert final_status["status"] == "done"
        assert final_status["running"] is False
        assert final_status["indexed_files"] == 12
        assert final_status["total_files"] == 12
        assert final_status["pruned_dirs_count"] == 1
        assert final_status["chunks_created"] >= 12
        assert final_status["files_per_sec"] > 0.0

        # 3. Verify cooperative cancellation via POST /index/cancel
        entered = threading.Event()
        orig_worker = VaultIngestor._parse_candidate_worker

        def _slow_worker(self: VaultIngestor, *args: Any, **kwargs: Any) -> Any:
            entered.set()
            cancel_ev: threading.Event | None = kwargs.get("cancel_event")
            if cancel_ev is not None:
                cancel_ev.wait(timeout=3.0)
            return orig_worker(self, *args, **kwargs)

        monkeypatch.setattr(VaultIngestor, "_parse_candidate_worker", _slow_worker)
        monkeypatch.setattr(VaultIngestor, "__init__", _patch_small_batch_init(VaultIngestor.__init__))

        st2, start2 = _http_json(f"{base_url}/index", method="POST", payload={"force": True, "async_mode": True})
        assert st2 == 202
        assert start2["status"] == "running"
        assert entered.wait(timeout=5.0), "Background worker did not start in time"

        cancel_code, cancel_body = _http_json(f"{base_url}/index/cancel", method="POST", payload={})
        assert cancel_code == 200
        assert cancel_body["ok"] is True

        deadline = time.perf_counter() + 10.0
        cancelled_snap: dict[str, Any] = {}
        while time.perf_counter() < deadline:
            _, snap = _http_json(f"{base_url}/index/status", method="GET")
            cancelled_snap = snap
            if not snap["running"]:
                break
            time.sleep(0.05)

        assert cancelled_snap["status"] == "cancelled"
        assert cancelled_snap["running"] is False

        # Verify SQLite and LanceDB remain healthy & readable after cancellation
        h_code, health = _http_json(f"{base_url}/health", method="GET")
        assert h_code == 200
        assert health["db_ready"] is True
        assert health["chunk_count"] >= 12


def _patch_small_batch_init(orig_init: Any) -> Any:
    def _wrapped(self: VaultIngestor, *args: Any, **kwargs: Any) -> None:
        kwargs["file_batch_size"] = 2
        kwargs["max_workers"] = 2
        orig_init(self, *args, **kwargs)

    return _wrapped


def test_triage_preview_scans_recursively_prunes_dirs_and_respects_max_files(tmp_path: Path) -> None:
    vault_root = tmp_path / "vault"
    vault_root.mkdir(parents=True)
    custom_inbox = tmp_path / "external_inbox"
    nested_dir = custom_inbox / "semester2" / "python_labs"
    nested_dir.mkdir(parents=True)

    # Create 8 nested study files
    for idx in range(8):
        (nested_dir / f"numpy_lab_{idx:02d}.md").write_text(
            f"# Python NumPy Lab {idx}\n\nimport numpy as np\nimport pandas as pd\n",
            encoding="utf-8",
        )

    # Add pruned system dirs with study files inside
    for pruned in ("node_modules", ".git", ".venv"):
        pdir = custom_inbox / pruned
        pdir.mkdir(parents=True)
        (pdir / "ignore_me.md").write_text("should be pruned", encoding="utf-8")

    # Unsupported binary in inbox
    (nested_dir / "installer.exe").write_bytes(b"MZ")

    db_path = init_db(tmp_path / "state" / "scholardesk.db")
    lancedb_dir = tmp_path / "state" / "lancedb"

    with _running_api(
        vault_root=vault_root,
        db_path=db_path,
        lancedb_dir=lancedb_dir,
        inbox_dir=custom_inbox,
    ) as (_srv, base_url):
        status, body = _http_json(
            f"{base_url}/triage/preview",
            method="POST",
            payload={
                "async_mode": False,
                "mode": "topic",
                "inbox_dir": str(custom_inbox),
                "max_files": 5,
                "use_llm": False,
            },
        )
        assert status == 200
        assert body["ok"] is True
        assert body["total_candidates"] == 8
        assert body["truncated"] is True
        assert body["pruned_dirs_count"] == 3
        assert len(body["proposals"]) == 5


def test_async_triage_preview_status_polling_and_cooperative_cancel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Async POST /triage/preview returns 202 immediately, polls to done, defers SHA-256, and supports cancel."""
    import scholardesk.topic_classifier as tc_mod

    vault_root = tmp_path / "vault"
    inbox_dir = vault_root / "inbox"
    inbox_dir.mkdir(parents=True)

    # Mix of fast-path obvious filenames + ambiguous filenames
    (inbox_dir / "DeepLearning_Book.pdf").write_bytes(b"NOT_EVEN_OPENED_FAST_PATH")
    (inbox_dir / "Statistics_101.pdf").write_bytes(b"NOT_EVEN_OPENED_FAST_PATH")
    (inbox_dir / "Python_Notes.md").write_text("# Notes", encoding="utf-8")
    (inbox_dir / "mystery_doc_1.txt").write_text(
        "SELECT id FROM orders INNER JOIN users WHERE active = 1; PostgreSQL SQL.",
        encoding="utf-8",
    )
    (inbox_dir / "mystery_doc_2.txt").write_text(
        "Unclassified personal draft note with no strong domain keywords.",
        encoding="utf-8",
    )

    db_path = init_db(tmp_path / "state" / "scholardesk.db")
    lancedb_dir = tmp_path / "state" / "lancedb"

    with _running_api(vault_root=vault_root, db_path=db_path, lancedb_dir=lancedb_dir) as (_srv, base_url):
        # 1. Start async Dry-Run via scope="inbox", async_mode=True -> immediate HTTP 202
        st, start_body = _http_json(
            f"{base_url}/triage/preview",
            method="POST",
            payload={
                "async_mode": True,
                "inbox_dir": str(inbox_dir),
                "max_files": 200,
                "scope": "inbox",
                "use_llm": False,
            },
        )
        assert st == 202
        assert start_body["ok"] is True
        assert start_body["status"] == "running"
        assert str(start_body["job_id"]).startswith("trg_")

        # 2. Poll GET /triage/status until done
        deadline = time.perf_counter() + 15.0
        final_snap: dict[str, Any] = {}
        while time.perf_counter() < deadline:
            s_code, snap = _http_json(f"{base_url}/triage/status", method="GET")
            assert s_code == 200
            assert snap["ok"] is True
            final_snap = snap
            if not snap["running"] and snap["status"] != "running":
                break
            time.sleep(0.05)

        assert final_snap["status"] == "done"
        assert final_snap["running"] is False
        assert final_snap["error"] is None
        result = final_snap["result"]
        assert isinstance(result, dict)
        proposals = result["proposals"]
        assert len(proposals) == 5
        by_src = {p["src_rel_path"]: p for p in proposals}
        assert by_src["inbox/DeepLearning_Book.pdf"]["topic_slug"] == "deep-learning"
        assert by_src["inbox/Statistics_101.pdf"]["topic_slug"] == "statistics"
        assert by_src["inbox/Python_Notes.md"]["topic_slug"] == "python"
        assert by_src["inbox/mystery_doc_1.txt"]["topic_slug"] == "sql"
        # Dry-Run defers SHA-256 computation strictly to Commit/staging
        assert all(p["file_sha256"] == "" for p in proposals)

        # 3. Verify cooperative cancellation via POST /triage/cancel
        for i in range(25):
            (inbox_dir / f"ambiguous_batch_{i:02d}.txt").write_text(f"Generic document {i}.", encoding="utf-8")

        entered = threading.Event()
        orig_extract = tc_mod.extract_content_snippet

        def _slow_extract(*args: Any, **kwargs: Any) -> str:
            entered.set()
            time.sleep(0.25)
            return orig_extract(*args, **kwargs)

        monkeypatch.setattr(tc_mod, "extract_content_snippet", _slow_extract)

        st2, start2 = _http_json(
            f"{base_url}/triage/preview",
            method="POST",
            payload={
                "async_mode": True,
                "inbox_dir": str(inbox_dir),
                "max_files": 200,
                "scope": "inbox",
                "use_llm": False,
            },
        )
        assert st2 == 202
        assert start2["status"] == "running"
        assert entered.wait(timeout=5.0), "Background triage worker did not start in time"

        c_code, c_body = _http_json(f"{base_url}/triage/cancel", method="POST", payload={})
        assert c_code == 200
        assert c_body["ok"] is True

        deadline = time.perf_counter() + 10.0
        cancelled_snap: dict[str, Any] = {}
        while time.perf_counter() < deadline:
            _, snap = _http_json(f"{base_url}/triage/status", method="GET")
            cancelled_snap = snap
            if not snap["running"]:
                break
            time.sleep(0.05)

        assert cancelled_snap["status"] == "cancelled"
        assert cancelled_snap["running"] is False
