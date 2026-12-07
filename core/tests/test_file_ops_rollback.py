"""Ring-1, Ring-4, and atomic WAL rollback tests for Slice 5.

Binding contracts:
- docs/SCHEMAS.md Sections 1-2 (documents, file_ops_log, WAL mode, FK integrity)
- docs/TOOLS_SPEC.md Sections 2.1-2.4 & 4.1
- docs/HARNESS_AND_EVALS.md Section 1 (Ring-1 Containment & Ring-4 Permissions)
- plans/milestone-1-core-organizer.md Slice 5
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from scholardesk.approval import ApprovalTokenStore
from scholardesk.db import connect_ro, init_db
from scholardesk.file_ops import FileOpsEngine
from scholardesk.safety_gate import MutationGate
from scholardesk.schemas import FileSafetyVerdict, SafeOpType
from scholardesk.vault import compute_sha256


def _setup_vault_and_db(tmp_path: Path) -> tuple[Path, Path, FileOpsEngine]:
    vault_root = tmp_path / "vault"
    vault_root.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "scholardesk.db"
    init_db(db_path)
    engine = FileOpsEngine(vault_root=vault_root, db_path=db_path)
    return vault_root, db_path, engine


def _write_vault_file(vault_root: Path, rel_path: str, data: bytes) -> tuple[Path, str]:
    target = vault_root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target, compute_sha256(target)


# ---------------------------------------------------------------------------
# Ring-4: Diff-Bound, Cryptographically Random, Single-Use ApprovalTokenStore
# ---------------------------------------------------------------------------


def test_approval_tokens_are_random_prefixed_and_single_use() -> None:
    store = ApprovalTokenStore()
    sha = "a" * 64

    t1 = store.issue(
        file_sha256=sha,
        src_rel_path="inbox/lec03.pdf",
        dst_rel_path="CS201/lectures/lec03.pdf",
        op_type="move",
    )
    t2 = store.issue(
        file_sha256=sha,
        src_rel_path="inbox/lec03.pdf",
        dst_rel_path="CS201/lectures/lec03.pdf",
        op_type="move",
    )

    assert t1.startswith("hitl_")
    assert len(t1) >= 16
    assert t1 != t2
    assert store.pending_count == 2

    # First verification consumes token atomically
    assert (
        store.verify_and_consume(
            token=t1,
            file_sha256=sha,
            src_rel_path="inbox/lec03.pdf",
            dst_rel_path="CS201/lectures/lec03.pdf",
            op_type="move",
        )
        is True
    )
    assert store.pending_count == 1

    # Replay of consumed token MUST fail
    assert (
        store.verify_and_consume(
            token=t1,
            file_sha256=sha,
            src_rel_path="inbox/lec03.pdf",
            dst_rel_path="CS201/lectures/lec03.pdf",
            op_type="move",
        )
        is False
    )


def test_approval_token_rejects_forged_and_tampered_diff_fields() -> None:
    store = ApprovalTokenStore()
    sha = "b" * 64
    token = store.issue(
        file_sha256=sha,
        src_rel_path="inbox/hw01.pdf",
        dst_rel_path="CS201/assignments/hw01.pdf",
        op_type="move",
    )

    # Forged token
    assert (
        store.verify_and_consume(
            token="hitl_00000000000000000000000000000000",
            file_sha256=sha,
            src_rel_path="inbox/hw01.pdf",
            dst_rel_path="CS201/assignments/hw01.pdf",
            op_type="move",
        )
        is False
    )

    # Tampered dst_rel_path
    assert (
        store.verify_and_consume(
            token=token,
            file_sha256=sha,
            src_rel_path="inbox/hw01.pdf",
            dst_rel_path="CS201/assignments/tampered.pdf",
            op_type="move",
        )
        is False
    )

    # Tampered src_rel_path
    assert (
        store.verify_and_consume(
            token=token,
            file_sha256=sha,
            src_rel_path="inbox/other.pdf",
            dst_rel_path="CS201/assignments/hw01.pdf",
            op_type="move",
        )
        is False
    )

    # Tampered op_type
    assert (
        store.verify_and_consume(
            token=token,
            file_sha256=sha,
            src_rel_path="inbox/hw01.pdf",
            dst_rel_path="CS201/assignments/hw01.pdf",
            op_type="rename",
        )
        is False
    )

    # Tampered file_sha256
    assert (
        store.verify_and_consume(
            token=token,
            file_sha256="c" * 64,
            src_rel_path="inbox/hw01.pdf",
            dst_rel_path="CS201/assignments/hw01.pdf",
            op_type="move",
        )
        is False
    )


@settings(max_examples=25, deadline=None)
@given(
    op_type=st.sampled_from(["move", "rename", "archive"]),
    src_name=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Nd"), whitelist_characters="_-"),
        min_size=1,
        max_size=12,
    ),
    dst_name=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Nd"), whitelist_characters="_-"),
        min_size=1,
        max_size=12,
    ),
)
def test_property_approval_token_strictly_bound_to_exact_diff(
    op_type: SafeOpType,
    src_name: str,
    dst_name: str,
) -> None:
    store = ApprovalTokenStore()
    sha = "d" * 64
    src = f"inbox/{src_name}.pdf"
    dst = f"_archive/{dst_name}.pdf" if op_type == "archive" else f"CS201/{dst_name}.pdf"

    token = store.issue(file_sha256=sha, src_rel_path=src, dst_rel_path=dst, op_type=op_type)
    assert (
        store.verify_and_consume(
            token=token,
            file_sha256=sha,
            src_rel_path=src,
            dst_rel_path=dst + ".tampered",
            op_type=op_type,
        )
        is False
    )
    assert (
        store.verify_and_consume(
            token=token,
            file_sha256=sha,
            src_rel_path=src,
            dst_rel_path=dst,
            op_type=op_type,
        )
        is True
    )
    assert (
        store.verify_and_consume(
            token=token,
            file_sha256=sha,
            src_rel_path=src,
            dst_rel_path=dst,
            op_type=op_type,
        )
        is False
    )


# ---------------------------------------------------------------------------
# Inspect & Preview (Read-Only, No Ring-4 Approval Required)
# ---------------------------------------------------------------------------


def test_inspect_vault_file_handles_valid_and_jail_escape(tmp_path: Path) -> None:
    vault_root, _db_path, engine = _setup_vault_and_db(tmp_path)
    _path, expected_sha = _write_vault_file(
        vault_root,
        "inbox/notes.txt",
        b"CS201 Dynamic Programming notes",
    )

    ok_res = engine.inspect_vault_file("inbox/notes.txt", max_preview_chars=200)
    assert ok_res["exists"] is True
    assert ok_res["file_sha256"] == expected_sha
    assert ok_res["rel_path"] == "inbox/notes.txt"

    esc_res = engine.inspect_vault_file("../../Windows/System32/cmd.exe", max_preview_chars=200)
    assert esc_res["ok"] is False
    assert esc_res["code"] == "VAULT_JAIL_VIOLATION"


def test_preview_move_diff_allows_safe_move_and_blocks_collision(tmp_path: Path) -> None:
    vault_root, _db_path, engine = _setup_vault_and_db(tmp_path)
    _src, sha = _write_vault_file(vault_root, "inbox/lec03_final.pdf", b"lecture 3 payload")

    preview_ok = engine.preview_move_diff(
        src_rel_path="inbox/lec03_final.pdf",
        dst_rel_path="CS201/lectures/CS201_Lecture03_DP.pdf",
        file_sha256=sha,
        op_type="move",
    )
    assert preview_ok.collision is False
    assert preview_ok.lean_verdict == "ALLOW"
    assert preview_ok.requires_human_approval is True
    assert preview_ok.diff is not None
    assert preview_ok.diff.before == "inbox/lec03_final.pdf"
    assert preview_ok.diff.after == "CS201/lectures/CS201_Lecture03_DP.pdf"

    # Create destination collision
    _write_vault_file(vault_root, "CS201/lectures/CS201_Lecture03_DP.pdf", b"existing")
    preview_blocked = engine.preview_move_diff(
        src_rel_path="inbox/lec03_final.pdf",
        dst_rel_path="CS201/lectures/CS201_Lecture03_DP.pdf",
        file_sha256=sha,
        op_type="move",
    )
    assert preview_blocked.collision is True
    assert preview_blocked.lean_verdict == "BLOCK"
    assert preview_blocked.requires_human_approval is False


# ---------------------------------------------------------------------------
# Happy Path: Move, Rename, Archive + Atomic Rollback Roundtrip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("op_type", "src_rel", "dst_rel", "expected_archived"),
    [
        ("move", "inbox/lec03.pdf", "CS201/lectures/CS201_Lecture03.pdf", 0),
        ("rename", "inbox/draft.pdf", "inbox/CS201_Syllabus.pdf", 0),
        ("archive", "inbox/dup_lec03.pdf", "_archive/duplicates/dup_lec03.pdf", 1),
    ],
)
def test_execute_verified_move_and_rollback_roundtrip(
    tmp_path: Path,
    op_type: SafeOpType,
    src_rel: str,
    dst_rel: str,
    expected_archived: int,
) -> None:
    vault_root, db_path, engine = _setup_vault_and_db(tmp_path)
    payload = f"ScholarDesk test payload for {op_type}".encode()
    src_path, sha = _write_vault_file(vault_root, src_rel, payload)

    token = engine.approval_store.issue(
        file_sha256=sha,
        src_rel_path=src_rel,
        dst_rel_path=dst_rel,
        op_type=op_type,
    )

    result = engine.execute_verified_move(
        {
            "approval_token": token,
            "dst_rel_path": dst_rel,
            "file_sha256": sha,
            "human_approved": True,
            "op_type": op_type,
            "src_rel_path": src_rel,
        }
    )

    assert result.status == "COMMITTED"
    assert result.rollback_ready is True
    assert result.op_id is not None

    dst_path = vault_root / dst_rel
    assert not src_path.exists()
    assert dst_path.is_file()
    assert compute_sha256(dst_path) == sha

    # Verify SQLite state via read-only connection
    conn = connect_ro(db_path)
    try:
        op_row = conn.execute(
            "SELECT op_type, lean_verdict, human_approved, status FROM file_ops_log WHERE op_id = ?",
            (result.op_id,),
        ).fetchone()
        assert op_row is not None
        assert op_row["op_type"] == op_type
        assert op_row["lean_verdict"] == "ALLOW"
        assert op_row["human_approved"] == 1
        assert op_row["status"] == "COMMITTED"

        doc_row = conn.execute(
            "SELECT vault_rel_path, is_archived FROM documents WHERE file_sha256 = ?",
            (sha,),
        ).fetchone()
        assert doc_row is not None
        assert doc_row["vault_rel_path"] == dst_rel
        assert doc_row["is_archived"] == expected_archived
    finally:
        conn.close()

    # Rollback roundtrip
    rb_result = engine.rollback_file_op(result.op_id)
    assert rb_result.status == "ROLLED_BACK"
    assert rb_result.op_id == result.op_id
    assert rb_result.restored_rel_path == src_rel

    assert src_path.is_file()
    assert not dst_path.exists()
    assert compute_sha256(src_path) == sha

    # Verify SQLite rolled-back status + rollback audit row + restored documents row
    conn = connect_ro(db_path)
    try:
        orig_row = conn.execute(
            "SELECT status FROM file_ops_log WHERE op_id = ?",
            (result.op_id,),
        ).fetchone()
        assert orig_row is not None
        assert orig_row["status"] == "ROLLED_BACK"

        audit_row = conn.execute(
            "SELECT op_type, src_rel_path, dst_rel_path, status FROM file_ops_log WHERE op_type = 'rollback'",
        ).fetchone()
        assert audit_row is not None
        assert audit_row["src_rel_path"] == dst_rel
        assert audit_row["dst_rel_path"] == src_rel
        assert audit_row["status"] == "COMMITTED"

        doc_row = conn.execute(
            "SELECT vault_rel_path, is_archived FROM documents WHERE file_sha256 = ?",
            (sha,),
        ).fetchone()
        assert doc_row is not None
        assert doc_row["vault_rel_path"] == src_rel
        assert doc_row["is_archived"] == 0
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Atomic WAL-First Ordering & Partial Failure Recovery
# ---------------------------------------------------------------------------


def test_pending_row_committed_before_mutation_gate_and_move(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove WAL-first law: PENDING row MUST exist in file_ops_log BEFORE MutationGate runs."""
    vault_root, db_path, engine = _setup_vault_and_db(tmp_path)
    _src, sha = _write_vault_file(vault_root, "inbox/wal_test.pdf", b"wal ordering test")

    token = engine.approval_store.issue(
        file_sha256=sha,
        src_rel_path="inbox/wal_test.pdf",
        dst_rel_path="CS201/lectures/wal_test.pdf",
        op_type="move",
    )

    observed_pending_rows: list[str] = []
    original_evaluate_move = MutationGate.evaluate_move

    def _spied_evaluate_move(self: MutationGate, **kwargs: object) -> FileSafetyVerdict:
        conn = connect_ro(db_path)
        try:
            rows = conn.execute(
                "SELECT status FROM file_ops_log WHERE file_sha256 = ?",
                (sha,),
            ).fetchall()
            observed_pending_rows.extend(str(r["status"]) for r in rows)
        finally:
            conn.close()
        return original_evaluate_move(self, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(MutationGate, "evaluate_move", _spied_evaluate_move)

    result = engine.execute_verified_move(
        {
            "approval_token": token,
            "dst_rel_path": "CS201/lectures/wal_test.pdf",
            "file_sha256": sha,
            "human_approved": True,
            "op_type": "move",
            "src_rel_path": "inbox/wal_test.pdf",
        }
    )

    assert result.status == "COMMITTED"
    assert observed_pending_rows == ["PENDING"]


def test_simulated_move_exception_transitions_pending_to_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault_root, db_path, engine = _setup_vault_and_db(tmp_path)
    src_path, sha = _write_vault_file(vault_root, "inbox/locked.pdf", b"locked by pdf viewer")
    dst_rel = "CS201/lectures/locked.pdf"

    token = engine.approval_store.issue(
        file_sha256=sha,
        src_rel_path="inbox/locked.pdf",
        dst_rel_path=dst_rel,
        op_type="move",
    )

    def _failing_move(*_args: object, **_kwargs: object) -> str:
        raise PermissionError("File is locked by another process")

    monkeypatch.setattr(shutil, "move", _failing_move)

    result = engine.execute_verified_move(
        {
            "approval_token": token,
            "dst_rel_path": dst_rel,
            "file_sha256": sha,
            "human_approved": True,
            "op_type": "move",
            "src_rel_path": "inbox/locked.pdf",
        }
    )

    assert result.status == "FAILED"
    assert result.code == "MOVE_EXECUTION_FAILED"
    assert result.op_id is not None
    assert src_path.is_file()
    assert not (vault_root / dst_rel).exists()

    conn = connect_ro(db_path)
    try:
        row = conn.execute(
            "SELECT status, error_detail FROM file_ops_log WHERE op_id = ?",
            (result.op_id,),
        ).fetchone()
        assert row is not None
        assert row["status"] == "FAILED"
        assert "locked" in str(row["error_detail"]).lower()
    finally:
        conn.close()

    # Rolling back a FAILED operation MUST be rejected
    rb = engine.rollback_file_op(result.op_id)
    assert rb.status == "BLOCKED"
    assert rb.code == "OP_NOT_COMMITTED"


# ---------------------------------------------------------------------------
# Ring-1 & Ring-4 Negative Containment Tests
# ---------------------------------------------------------------------------


def test_forged_replayed_and_tampered_tokens_blocked_before_filesystem(tmp_path: Path) -> None:
    vault_root, _db_path, engine = _setup_vault_and_db(tmp_path)
    src_path, sha = _write_vault_file(vault_root, "inbox/secure.pdf", b"ring-4 test")

    # 1. Forged token -> BLOCKED, FS untouched
    forged = engine.execute_verified_move(
        {
            "approval_token": "forged_token_00000",
            "dst_rel_path": "CS201/lectures/secure.pdf",
            "file_sha256": sha,
            "human_approved": True,
            "op_type": "move",
            "src_rel_path": "inbox/secure.pdf",
        }
    )
    assert forged.status == "BLOCKED"
    assert forged.code == "APPROVAL_TOKEN_INVALID"
    assert src_path.is_file()
    assert not (vault_root / "CS201/lectures/secure.pdf").exists()

    # 2. Tampered dst_rel_path with valid token -> BLOCKED, FS untouched
    token = engine.approval_store.issue(
        file_sha256=sha,
        src_rel_path="inbox/secure.pdf",
        dst_rel_path="CS201/lectures/secure.pdf",
        op_type="move",
    )
    tampered_dst = engine.execute_verified_move(
        {
            "approval_token": token,
            "dst_rel_path": "CS201/lectures/EVIL_PATH.pdf",
            "file_sha256": sha,
            "human_approved": True,
            "op_type": "move",
            "src_rel_path": "inbox/secure.pdf",
        }
    )
    assert tampered_dst.status == "BLOCKED"
    assert tampered_dst.code == "APPROVAL_TOKEN_INVALID"
    assert src_path.is_file()
    assert not (vault_root / "CS201/lectures/EVIL_PATH.pdf").exists()

    # 3. Tampered src_rel_path with valid token -> BLOCKED, FS untouched
    tampered_src = engine.execute_verified_move(
        {
            "approval_token": token,
            "dst_rel_path": "CS201/lectures/secure.pdf",
            "file_sha256": sha,
            "human_approved": True,
            "op_type": "move",
            "src_rel_path": "inbox/other.pdf",
        }
    )
    assert tampered_src.status == "BLOCKED"
    assert tampered_src.code == "APPROVAL_TOKEN_INVALID"
    assert src_path.is_file()

    # 4. Execute once with exact approved diff -> COMMITTED
    ok = engine.execute_verified_move(
        {
            "approval_token": token,
            "dst_rel_path": "CS201/lectures/secure.pdf",
            "file_sha256": sha,
            "human_approved": True,
            "op_type": "move",
            "src_rel_path": "inbox/secure.pdf",
        }
    )
    assert ok.status == "COMMITTED"

    # 5. Replay consumed token -> BLOCKED
    replay = engine.execute_verified_move(
        {
            "approval_token": token,
            "dst_rel_path": "CS201/lectures/secure.pdf",
            "file_sha256": sha,
            "human_approved": True,
            "op_type": "move",
            "src_rel_path": "inbox/secure.pdf",
        }
    )
    assert replay.status == "BLOCKED"
    assert replay.code == "APPROVAL_TOKEN_INVALID"


def test_destination_collision_blocks_move_and_records_failed_wal_row(tmp_path: Path) -> None:
    vault_root, db_path, engine = _setup_vault_and_db(tmp_path)
    src_path, sha = _write_vault_file(vault_root, "inbox/new_copy.pdf", b"new copy")
    dst_path, existing_sha = _write_vault_file(
        vault_root,
        "CS201/lectures/CS201_Lecture03.pdf",
        b"original precious file",
    )

    token = engine.approval_store.issue(
        file_sha256=sha,
        src_rel_path="inbox/new_copy.pdf",
        dst_rel_path="CS201/lectures/CS201_Lecture03.pdf",
        op_type="move",
    )

    result = engine.execute_verified_move(
        {
            "approval_token": token,
            "dst_rel_path": "CS201/lectures/CS201_Lecture03.pdf",
            "file_sha256": sha,
            "human_approved": True,
            "op_type": "move",
            "src_rel_path": "inbox/new_copy.pdf",
        }
    )

    assert result.status == "FAILED"
    assert result.code == "DST_ALREADY_EXISTS"
    assert result.op_id is not None
    # Neither file is overwritten or lost
    assert src_path.is_file()
    assert compute_sha256(dst_path) == existing_sha

    conn = connect_ro(db_path)
    try:
        row = conn.execute(
            "SELECT lean_verdict, status FROM file_ops_log WHERE op_id = ?",
            (result.op_id,),
        ).fetchone()
        assert row is not None
        assert row["lean_verdict"] == "BLOCK"
        assert row["status"] == "FAILED"
    finally:
        conn.close()


def test_rollback_rejects_unknown_already_rolled_back_and_corrupted_sha256(tmp_path: Path) -> None:
    vault_root, _db_path, engine = _setup_vault_and_db(tmp_path)

    # 1. Unknown op_id
    missing = engine.rollback_file_op("op_missing")
    assert missing.status == "BLOCKED"
    assert missing.code == "OP_NOT_FOUND"

    # 2. Commit a valid move, then corrupt file content -> rollback MUST refuse
    _src, sha = _write_vault_file(vault_root, "inbox/integrity.pdf", b"original bytes")
    token = engine.approval_store.issue(
        file_sha256=sha,
        src_rel_path="inbox/integrity.pdf",
        dst_rel_path="CS201/lectures/integrity.pdf",
        op_type="move",
    )
    committed = engine.execute_verified_move(
        {
            "approval_token": token,
            "dst_rel_path": "CS201/lectures/integrity.pdf",
            "file_sha256": sha,
            "human_approved": True,
            "op_type": "move",
            "src_rel_path": "inbox/integrity.pdf",
        }
    )
    assert committed.status == "COMMITTED"
    assert committed.op_id is not None

    moved_path = vault_root / "CS201/lectures/integrity.pdf"
    moved_path.write_bytes(b"TAMPERED BYTES")

    corrupted_rb = engine.rollback_file_op(committed.op_id)
    assert corrupted_rb.status == "BLOCKED"
    assert corrupted_rb.code == "SHA256_MISMATCH"

    # Restore exact bytes, roll back once (succeeds), then attempt second rollback (MUST be rejected)
    moved_path.write_bytes(b"original bytes")
    first_rb = engine.rollback_file_op(committed.op_id)
    assert first_rb.status == "ROLLED_BACK"

    second_rb = engine.rollback_file_op(committed.op_id)
    assert second_rb.status == "BLOCKED"
    assert second_rb.code == "OP_ALREADY_ROLLED_BACK"


def test_hard_delete_is_structurally_rejected(tmp_path: Path) -> None:
    _vault_root, _db_path, engine = _setup_vault_and_db(tmp_path)
    with pytest.raises(ValidationError):
        engine.execute_verified_move(
            {
                "approval_token": "hitl_1234567890abcdef",
                "dst_rel_path": "_archive/foo.pdf",
                "file_sha256": "a" * 64,
                "human_approved": True,
                "op_type": "hard_delete",
                "src_rel_path": "inbox/foo.pdf",
            }
        )
