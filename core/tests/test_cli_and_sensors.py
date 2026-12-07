"""Tests for Slice 8: sdesk CLI & Ring-3 Sensor Fault-Injection Suite.

Binding contracts:
- docs/ARCHITECTURE.md Sections 3, 5, 6, 7
- docs/HARNESS_AND_EVALS.md Section 1 (Ring-1 Containment, Ring-3 Sensors, Ring-4 Permissions)
- plans/milestone-1-core-organizer.md Slice 8
- pyproject.toml [project.scripts] (sdesk = scholardesk.cli:main)
"""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from scholardesk import cli
from scholardesk.approval import ApprovalTokenStore
from scholardesk.db import connect_ro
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
