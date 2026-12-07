"""Tests for Slice 8: sdesk CLI & Ring-3 Sensor Fault-Injection Suite.

Binding contracts:
- docs/ARCHITECTURE.md Sections 3, 5, 6, 7
- docs/HARNESS_AND_EVALS.md Section 1 (Ring-1 Containment, Ring-3 Sensors, Ring-4 Permissions)
- plans/milestone-1-core-organizer.md Slice 8
- pyproject.toml [project.scripts] (sdesk = scholardesk.cli:main)
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from scholardesk import cli
from scholardesk.approval import ApprovalTokenStore
from scholardesk.db import connect_ro
from scholardesk.llm_runtime import LlamaRuntimeError, LlamaServerClient
from scholardesk.vault import compute_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
ARCH_GUARD_SRC = REPO_ROOT / "scripts" / "arch_guard.py"


def _write_vault_file(vault_root: Path, rel_path: str, content: bytes) -> Path:
    target = vault_root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return target


def _create_isolated_repo(tmp_path: Path) -> Path:
    """Create an isolated temporary repo copy containing scripts/arch_guard.py."""
    fake_repo = tmp_path / "isolated_repo"
    scripts_dir = fake_repo / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ARCH_GUARD_SRC, scripts_dir / "arch_guard.py")
    (fake_repo / "core" / "src").mkdir(parents=True, exist_ok=True)
    (fake_repo / "mcp-servers").mkdir(parents=True, exist_ok=True)
    (fake_repo / "formal-spec").mkdir(parents=True, exist_ok=True)
    return fake_repo


def _run_arch_guard(fake_repo: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(fake_repo / "scripts" / "arch_guard.py")],
        cwd=str(fake_repo),
        text=True,
        capture_output=True,
        check=False,
    )


# ---------------------------------------------------------------------------
# 1. sdesk init (idempotent Vault + SQLite WAL initialization)
# ---------------------------------------------------------------------------


def test_cli_init_creates_vault_and_wal_db_idempotently(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vault_root = tmp_path / "vault"
    db_path = tmp_path / "scholardesk.db"

    rc1 = cli.main(["init", "--vault", str(vault_root), "--db", str(db_path)])
    out1 = capsys.readouterr().out
    assert rc1 == 0
    assert vault_root.is_dir()
    assert (vault_root / "inbox").is_dir()
    assert (vault_root / "_archive").is_dir()
    assert db_path.is_file()
    assert "WAL" in out1.upper()

    # Verify WAL mode and all 5 binding tables via read-only connection
    conn = connect_ro(db_path)
    try:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(journal_mode).lower() == "wal"
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%';"
            ).fetchall()
        }
        assert tables == {
            "documents",
            "file_ops_log",
            "study_sessions",
            "study_messages",
            "eval_metrics",
        }
    finally:
        conn.close()

    # Idempotent second invocation must also succeed cleanly
    rc2 = cli.main(["init", "--vault", str(vault_root), "--db", str(db_path)])
    assert rc2 == 0


# ---------------------------------------------------------------------------
# 2. sdesk organize (--dry-run, declined [y/N], and approved y execution)
# ---------------------------------------------------------------------------


def test_cli_organize_dry_run_makes_zero_mutations_and_never_prompts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault_root = tmp_path / "vault"
    db_path = tmp_path / "scholardesk.db"
    assert cli.main(["init", "--vault", str(vault_root), "--db", str(db_path)]) == 0
    capsys.readouterr()

    src = _write_vault_file(vault_root, "inbox/CS201_Lecture03.pdf", b"lecture 3 pdf content")
    ambiguous = _write_vault_file(vault_root, "inbox/random_notes_blob.txt", b"ambiguous")

    def _forbid_prompt(_prompt: str = "") -> str:
        raise AssertionError("--dry-run must NEVER prompt the user for approval.")

    monkeypatch.setattr("builtins.input", _forbid_prompt)

    rc = cli.main(["organize", "--vault", str(vault_root), "--db", str(db_path), "--dry-run"])
    out = capsys.readouterr().out

    assert rc == 0
    assert "inbox/CS201_Lecture03.pdf" in out
    assert "CS201/lectures/CS201_Lecture03.pdf" in out
    assert "ALLOW" in out
    # Zero disk mutations
    assert src.is_file()
    assert not (vault_root / "CS201/lectures/CS201_Lecture03.pdf").exists()
    assert ambiguous.is_file()


@pytest.mark.parametrize("user_reply", ["n", "N", "", "no", "yes please"])
def test_cli_organize_declined_issues_no_token_and_moves_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    user_reply: str,
) -> None:
    vault_root = tmp_path / "vault"
    db_path = tmp_path / "scholardesk.db"
    assert cli.main(["init", "--vault", str(vault_root), "--db", str(db_path)]) == 0
    capsys.readouterr()

    src = _write_vault_file(vault_root, "inbox/CS201_Lecture04.pdf", b"lecture 4 content")

    issued_tokens: list[str] = []
    orig_issue = ApprovalTokenStore.issue

    def _spy_issue(self: ApprovalTokenStore, **kwargs: object) -> str:
        tok = orig_issue(self, **kwargs)  # type: ignore[arg-type]
        issued_tokens.append(tok)
        return tok

    monkeypatch.setattr(ApprovalTokenStore, "issue", _spy_issue)
    monkeypatch.setattr("builtins.input", lambda _prompt="": user_reply)

    rc = cli.main(["organize", "--vault", str(vault_root), "--db", str(db_path)])
    out = capsys.readouterr().out

    assert rc == 0
    assert "inbox/CS201_Lecture04.pdf" in out
    assert "CS201/lectures/CS201_Lecture04.pdf" in out
    assert issued_tokens == []
    assert src.is_file()
    assert not (vault_root / "CS201/lectures/CS201_Lecture04.pdf").exists()

    conn = connect_ro(db_path)
    try:
        count = conn.execute("SELECT COUNT(*) FROM file_ops_log").fetchone()[0]
        assert count == 0
    finally:
        conn.close()


def test_cli_organize_approved_executes_via_lean_gate_and_logs_committed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault_root = tmp_path / "vault"
    db_path = tmp_path / "scholardesk.db"
    assert cli.main(["init", "--vault", str(vault_root), "--db", str(db_path)]) == 0
    capsys.readouterr()

    src = _write_vault_file(vault_root, "inbox/CS201_Lecture05.pdf", b"lecture 5 verified bytes")
    expected_sha = compute_sha256(src)
    ambiguous = _write_vault_file(vault_root, "inbox/unclassified_blob.bin", b"no course or type")

    monkeypatch.setattr("builtins.input", lambda _prompt="": "y")

    rc = cli.main(["organize", "--vault", str(vault_root), "--db", str(db_path)])
    out = capsys.readouterr().out

    assert rc == 0
    assert "COMMITTED" in out
    assert not src.exists()
    dst = vault_root / "CS201/lectures/CS201_Lecture05.pdf"
    assert dst.is_file()
    assert compute_sha256(dst) == expected_sha
    # Ambiguous file stays untouched (needs_manual_review)
    assert ambiguous.is_file()

    conn = connect_ro(db_path)
    try:
        row = conn.execute(
            "SELECT op_id, file_sha256, op_type, src_rel_path, dst_rel_path, lean_verdict, human_approved, status "
            "FROM file_ops_log"
        ).fetchone()
        assert row is not None
        assert row["file_sha256"] == expected_sha
        assert row["op_type"] == "move"
        assert row["src_rel_path"] == "inbox/CS201_Lecture05.pdf"
        assert row["dst_rel_path"] == "CS201/lectures/CS201_Lecture05.pdf"
        assert row["lean_verdict"] == "ALLOW"
        assert row["human_approved"] == 1
        assert row["status"] == "COMMITTED"
    finally:
        conn.close()


def test_cli_organize_single_rel_path_blocks_vault_escape(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault_root = tmp_path / "vault"
    db_path = tmp_path / "scholardesk.db"
    assert cli.main(["init", "--vault", str(vault_root), "--db", str(db_path)]) == 0
    capsys.readouterr()

    rc = cli.main(
        ["organize", "../outside.pdf", "--vault", str(vault_root), "--db", str(db_path), "--dry-run"]
    )
    combined = capsys.readouterr()
    assert rc != 0
    assert "VAULT_JAIL_VIOLATION" in (combined.out + combined.err)


# ---------------------------------------------------------------------------
# 3. sdesk undo <op_id> and sdesk undo (latest committed op)
# ---------------------------------------------------------------------------


def test_cli_undo_by_op_id_and_latest_restores_with_sha256_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault_root = tmp_path / "vault"
    db_path = tmp_path / "scholardesk.db"
    assert cli.main(["init", "--vault", str(vault_root), "--db", str(db_path)]) == 0
    capsys.readouterr()

    src1 = _write_vault_file(vault_root, "inbox/MATH101_Syllabus.pdf", b"math101 syllabus bytes")
    sha1 = compute_sha256(src1)
    src2 = _write_vault_file(vault_root, "inbox/CS301_HW01.pdf", b"cs301 hw01 bytes")
    sha2 = compute_sha256(src2)

    monkeypatch.setattr("builtins.input", lambda _prompt="": "y")
    assert cli.main(["organize", "--vault", str(vault_root), "--db", str(db_path)]) == 0
    capsys.readouterr()

    conn = connect_ro(db_path)
    try:
        rows = conn.execute(
            "SELECT op_id, src_rel_path FROM file_ops_log WHERE status = 'COMMITTED' ORDER BY rowid ASC"
        ).fetchall()
        assert len(rows) == 2
        op_by_src = {str(r["src_rel_path"]): str(r["op_id"]) for r in rows}
    finally:
        conn.close()

    # Undo explicit op_id (MATH101)
    rc_undo1 = cli.main(
        [
            "undo",
            op_by_src["inbox/MATH101_Syllabus.pdf"],
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
        ]
    )
    out1 = capsys.readouterr().out
    assert rc_undo1 == 0
    assert "inbox/MATH101_Syllabus.pdf" in out1
    assert sha1 in out1
    assert src1.is_file()
    assert compute_sha256(src1) == sha1

    # Undo latest committed op without passing op_id (should restore CS301)
    rc_undo2 = cli.main(["undo", "--vault", str(vault_root), "--db", str(db_path)])
    out2 = capsys.readouterr().out
    assert rc_undo2 == 0
    assert "inbox/CS301_HW01.pdf" in out2
    assert sha2 in out2
    assert src2.is_file()
    assert compute_sha256(src2) == sha2

    # Undo when no committed ops remain must fail cleanly
    rc_undo3 = cli.main(["undo", "--vault", str(vault_root), "--db", str(db_path)])
    assert rc_undo3 != 0


# ---------------------------------------------------------------------------
# 4. sdesk history & sdesk status (strictly read-only via connect_ro())
# ---------------------------------------------------------------------------


def test_cli_history_and_status_use_strict_connect_ro(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault_root = tmp_path / "vault"
    db_path = tmp_path / "scholardesk.db"
    assert cli.main(["init", "--vault", str(vault_root), "--db", str(db_path)]) == 0
    _write_vault_file(vault_root, "inbox/PHYS202_Lecture01.pdf", b"physics lecture 1")
    monkeypatch.setattr("builtins.input", lambda _prompt="": "y")
    assert cli.main(["organize", "--vault", str(vault_root), "--db", str(db_path)]) == 0
    capsys.readouterr()

    ro_calls: list[Path] = []
    orig_connect_ro = cli.connect_ro

    def _spy_connect_ro(path: Path | str) -> sqlite3.Connection:
        ro_calls.append(Path(path))
        return orig_connect_ro(path)

    monkeypatch.setattr(cli, "connect_ro", _spy_connect_ro)

    rc_hist = cli.main(["history", "--vault", str(vault_root), "--db", str(db_path)])
    out_hist = capsys.readouterr().out
    assert rc_hist == 0
    assert "PHYS202/lectures/PHYS202_Lecture01.pdf" in out_hist
    assert "COMMITTED" in out_hist

    rc_status = cli.main(["status", "--vault", str(vault_root), "--db", str(db_path)])
    out_status = capsys.readouterr().out
    assert rc_status == 0
    assert str(vault_root.resolve()) in out_status
    assert "Indexed documents" in out_status
    assert len(ro_calls) >= 2


# ---------------------------------------------------------------------------
# 5. Ring-3 Sensor Fault-Injection Tests (scripts/arch_guard.py in isolated tmp)
# ---------------------------------------------------------------------------


def test_ring3_arch_guard_passes_on_clean_isolated_repo(tmp_path: Path) -> None:
    fake_repo = _create_isolated_repo(tmp_path)
    (fake_repo / "core" / "src" / "clean.py").write_text(
        "from __future__ import annotations\n\ndef ok() -> int:\n    return 1\n",
        encoding="utf-8",
    )
    proc = _run_arch_guard(fake_repo)
    assert proc.returncode == 0
    assert "[PASS]" in proc.stdout


def test_ring3_fault_injection_catches_cloud_sdk_import_openai(tmp_path: Path) -> None:
    fake_repo = _create_isolated_repo(tmp_path)
    bad_file = fake_repo / "core" / "src" / "bad_cloud.py"
    bad_file.write_text(
        "from __future__ import annotations\n\nimport openai\n",
        encoding="utf-8",
    )

    proc = _run_arch_guard(fake_repo)
    assert proc.returncode != 0
    assert "NO_CLOUD_LLM" in proc.stdout
    assert "core/src/bad_cloud.py:3" in proc.stdout


def test_ring3_fault_injection_catches_destructive_os_remove(tmp_path: Path) -> None:
    fake_repo = _create_isolated_repo(tmp_path)
    bad_file = fake_repo / "core" / "src" / "bad_delete.py"
    bad_file.write_text(
        "from __future__ import annotations\nimport os\n\ndef nuke(p: str) -> None:\n    os.remove(p)\n",
        encoding="utf-8",
    )

    proc = _run_arch_guard(fake_repo)
    assert proc.returncode != 0
    assert "NO_HARD_DELETE" in proc.stdout
    assert "core/src/bad_delete.py:5" in proc.stdout


def test_ring3_fault_injection_catches_lean_sorry(tmp_path: Path) -> None:
    fake_repo = _create_isolated_repo(tmp_path)
    bad_lean = fake_repo / "formal-spec" / "BadProof.lean"
    bad_lean.write_text(
        "theorem broken : True := by\n  sorry\n",
        encoding="utf-8",
    )

    proc = _run_arch_guard(fake_repo)
    assert proc.returncode != 0
    assert "NO_LEAN_ESCAPE_HATCH" in proc.stdout
    assert "formal-spec/BadProof.lean:2" in proc.stdout


def test_ring3_fault_injection_catches_datetime_now_in_system_prompt(tmp_path: Path) -> None:
    fake_repo = _create_isolated_repo(tmp_path)
    bad_prompt = fake_repo / "core" / "src" / "triage_system_prompt.py"
    bad_prompt.write_text(
        "from __future__ import annotations\n"
        "from datetime import datetime\n\n"
        "PROMPT = f'Now: {datetime.now()}'\n",
        encoding="utf-8",
    )

    proc = _run_arch_guard(fake_repo)
    assert proc.returncode != 0
    assert "KV_CACHE_STATIC_PREFIX" in proc.stdout
    assert "core/src/triage_system_prompt.py:4" in proc.stdout


# ---------------------------------------------------------------------------
# 6. Slice 9b: Stage-B Local LLM Escalation wired into `sdesk organize`
# ---------------------------------------------------------------------------


def _make_stage_b_proposal_json(
    *,
    file_sha256: str,
    src_rel_path: str,
    target_rel_path: str,
    subject: str,
    doc_type: str = "notes",
    op_type: str = "move",
    confidence: float = 0.91,
    rationale: str = "Classified from document preview by local Qwen3-4B.",
) -> str:
    return json.dumps(
        {
            "confidence": confidence,
            "doc_type": doc_type,
            "file_sha256": file_sha256,
            "op_type": op_type,
            "rationale": rationale,
            "src_rel_path": src_rel_path,
            "subject": subject,
            "target_rel_path": target_rel_path,
        },
        sort_keys=True,
    )


def test_cli_organize_without_use_llm_makes_zero_stage_b_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault_root = tmp_path / "vault"
    db_path = tmp_path / "scholardesk.db"
    assert cli.main(["init", "--vault", str(vault_root), "--db", str(db_path)]) == 0
    capsys.readouterr()

    _write_vault_file(vault_root, "inbox/CS201_Lecture06.pdf", b"cs201 lecture 6 bytes")
    ambiguous = _write_vault_file(vault_root, "inbox/mystery_scan.txt", b"ambiguous notes")

    def _forbid_llm(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("Stage-B LLM must NEVER be called when --use-llm is omitted.")

    monkeypatch.setattr(LlamaServerClient, "complete_json", _forbid_llm)

    rc = cli.main(["organize", "--vault", str(vault_root), "--db", str(db_path), "--dry-run"])
    out = capsys.readouterr().out

    assert rc == 0
    assert "Stage-A" in out
    assert "Stage-B" not in out
    assert "Needs manual review (1): inbox/mystery_scan.txt" in out
    assert ambiguous.is_file()


@pytest.mark.parametrize(
    "remote_url",
    [
        "https://api.openai.com",
        "http://192.168.1.50:8080",
        "http://10.0.0.5:8080",
        "file:///etc/passwd",
    ],
)
def test_cli_organize_use_llm_blocks_non_loopback_url_before_network_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    remote_url: str,
) -> None:
    vault_root = tmp_path / "vault"
    db_path = tmp_path / "scholardesk.db"
    assert cli.main(["init", "--vault", str(vault_root), "--db", str(db_path)]) == 0
    capsys.readouterr()

    _write_vault_file(vault_root, "inbox/ambiguous_remote_test.txt", b"ambiguous content")

    def _forbid_llm(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("Non-loopback URL must be rejected before any LLM network call.")

    monkeypatch.setattr(LlamaServerClient, "complete_json", _forbid_llm)

    rc = cli.main(
        [
            "organize",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
            "--use-llm",
            "--llm-url",
            remote_url,
            "--dry-run",
        ]
    )
    captured = capsys.readouterr()

    assert rc != 0
    assert "NON_LOOPBACK_ENDPOINT" in (captured.out + captured.err)


def test_cli_organize_use_llm_dry_run_escalates_only_needs_stage_b_with_zero_mutations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault_root = tmp_path / "vault"
    db_path = tmp_path / "scholardesk.db"
    assert cli.main(["init", "--vault", str(vault_root), "--db", str(db_path)]) == 0
    capsys.readouterr()

    stage_a_src = _write_vault_file(vault_root, "inbox/CS201_Lecture07.pdf", b"cs201 lecture 7")
    _write_vault_file(vault_root, "CS201/notes/CS201_Notes.txt", b"already organized notes")
    ambiguous_src = _write_vault_file(
        vault_root,
        "inbox/mystery_algorithms_blob.txt",
        b"Dynamic programming and graph shortest paths for CS301.",
    )
    ambiguous_sha = compute_sha256(ambiguous_src)

    llm_prompts: list[str] = []

    def _mock_complete_json(
        self: LlamaServerClient,
        *,
        system_prompt: str,
        user_prompt: str,
        grammar: str,
        **_kwargs: object,
    ) -> str:
        llm_prompts.append(user_prompt)
        return _make_stage_b_proposal_json(
            file_sha256=ambiguous_sha,
            src_rel_path="inbox/mystery_algorithms_blob.txt",
            target_rel_path="CS301/notes/mystery_algorithms_blob.txt",
            subject="CS301",
            doc_type="notes",
        )

    def _forbid_prompt(_prompt: str = "") -> str:
        raise AssertionError("--dry-run --use-llm must NEVER prompt for approval.")

    monkeypatch.setattr(LlamaServerClient, "complete_json", _mock_complete_json)
    monkeypatch.setattr("builtins.input", _forbid_prompt)

    rc = cli.main(
        [
            "organize",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
            "--use-llm",
            "--dry-run",
        ]
    )
    out = capsys.readouterr().out

    assert rc == 0
    # Stage-B MUST be invoked ONLY for the single needs_stage_b file
    assert len(llm_prompts) == 1
    assert "inbox/mystery_algorithms_blob.txt" in llm_prompts[0]
    assert "CS201_Lecture07.pdf" not in llm_prompts[0]
    assert "CS201_Notes.txt" not in llm_prompts[0]
    # Diff table labels both Stage-A and Stage-B proposals
    assert "Stage-A" in out
    assert "Stage-B" in out
    assert "CS201/lectures/CS201_Lecture07.pdf" in out
    assert "CS301/notes/mystery_algorithms_blob.txt" in out
    # Zero disk mutations and zero file_ops_log rows
    assert stage_a_src.is_file()
    assert ambiguous_src.is_file()
    assert not (vault_root / "CS301/notes/mystery_algorithms_blob.txt").exists()

    conn = connect_ro(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM file_ops_log").fetchone()[0] == 0
    finally:
        conn.close()


def test_cli_organize_use_llm_approved_executes_stage_b_via_lean_gate_and_logs_committed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault_root = tmp_path / "vault"
    db_path = tmp_path / "scholardesk.db"
    assert cli.main(["init", "--vault", str(vault_root), "--db", str(db_path)]) == 0
    capsys.readouterr()

    ambiguous_src = _write_vault_file(
        vault_root,
        "inbox/unknown_quantum_doc.txt",
        b"Quantum mechanics perturbation theory paper for PHYS401.",
    )
    expected_sha = compute_sha256(ambiguous_src)

    def _mock_complete_json(self: LlamaServerClient, **_kwargs: object) -> str:
        return _make_stage_b_proposal_json(
            file_sha256=expected_sha,
            src_rel_path="inbox/unknown_quantum_doc.txt",
            target_rel_path="PHYS401/papers/unknown_quantum_doc.txt",
            subject="PHYS401",
            doc_type="paper",
        )

    monkeypatch.setattr(LlamaServerClient, "complete_json", _mock_complete_json)
    monkeypatch.setattr("builtins.input", lambda _prompt="": "y")

    rc = cli.main(
        [
            "organize",
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
            "--use-llm",
            "--llm-url",
            "http://127.0.0.1:8080",
        ]
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert "Stage-B" in out
    assert "ALLOW" in out
    assert "COMMITTED" in out
    assert not ambiguous_src.exists()
    dst = vault_root / "PHYS401/papers/unknown_quantum_doc.txt"
    assert dst.is_file()
    assert compute_sha256(dst) == expected_sha

    conn = connect_ro(db_path)
    try:
        row = conn.execute(
            "SELECT file_sha256, op_type, src_rel_path, dst_rel_path, lean_verdict, human_approved, status "
            "FROM file_ops_log"
        ).fetchone()
        assert row is not None
        assert row["file_sha256"] == expected_sha
        assert row["op_type"] == "move"
        assert row["src_rel_path"] == "inbox/unknown_quantum_doc.txt"
        assert row["dst_rel_path"] == "PHYS401/papers/unknown_quantum_doc.txt"
        assert row["lean_verdict"] == "ALLOW"
        assert row["human_approved"] == 1
        assert row["status"] == "COMMITTED"
    finally:
        conn.close()


def test_cli_organize_use_llm_declined_moves_nothing_and_logs_zero_ops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault_root = tmp_path / "vault"
    db_path = tmp_path / "scholardesk.db"
    assert cli.main(["init", "--vault", str(vault_root), "--db", str(db_path)]) == 0
    capsys.readouterr()

    ambiguous_src = _write_vault_file(vault_root, "inbox/unknown_bio_doc.txt", b"cell biology notes")
    expected_sha = compute_sha256(ambiguous_src)

    def _mock_complete_json(self: LlamaServerClient, **_kwargs: object) -> str:
        return _make_stage_b_proposal_json(
            file_sha256=expected_sha,
            src_rel_path="inbox/unknown_bio_doc.txt",
            target_rel_path="BIO101/notes/unknown_bio_doc.txt",
            subject="BIO101",
            doc_type="notes",
        )

    monkeypatch.setattr(LlamaServerClient, "complete_json", _mock_complete_json)
    monkeypatch.setattr("builtins.input", lambda _prompt="": "n")

    rc = cli.main(["organize", "--vault", str(vault_root), "--db", str(db_path), "--use-llm"])
    out = capsys.readouterr().out

    assert rc == 0
    assert "Stage-B" in out
    assert ambiguous_src.is_file()
    assert not (vault_root / "BIO101/notes/unknown_bio_doc.txt").exists()

    conn = connect_ro(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM file_ops_log").fetchone()[0] == 0
    finally:
        conn.close()


def test_cli_organize_use_llm_unreachable_server_fails_closed_to_manual_review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault_root = tmp_path / "vault"
    db_path = tmp_path / "scholardesk.db"
    assert cli.main(["init", "--vault", str(vault_root), "--db", str(db_path)]) == 0
    capsys.readouterr()

    ambiguous_src = _write_vault_file(vault_root, "inbox/offline_ambiguous.txt", b"unclassified")

    def _raise_unreachable(self: LlamaServerClient, **_kwargs: object) -> str:
        raise LlamaRuntimeError("Local llama-server request failed: Connection refused")

    monkeypatch.setattr(LlamaServerClient, "complete_json", _raise_unreachable)

    rc = cli.main(
        ["organize", "--vault", str(vault_root), "--db", str(db_path), "--use-llm", "--dry-run"]
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert "Needs manual review (1): inbox/offline_ambiguous.txt" in out
    assert ambiguous_src.is_file()

    conn = connect_ro(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM file_ops_log").fetchone()[0] == 0
    finally:
        conn.close()
