"""Atomic WAL-first file operations and rollback engine for ScholarDesk.

Binding contracts:
- docs/SCHEMAS.md Sections 1-2 (WAL-first file_ops_log, documents FK integrity)
- docs/TOOLS_SPEC.md Sections 2.1-2.4 & 4.1
- docs/HARNESS_AND_EVALS.md Section 1 (Ring-1 Containment & Ring-4 Permissions)
- plans/milestone-1-core-organizer.md Slice 5
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import uuid
from pathlib import Path

from scholardesk.approval import ApprovalTokenStore
from scholardesk.db import connect_rw
from scholardesk.safety_gate import MutationGate
from scholardesk.schemas import (
    ExecuteVerifiedMoveInput,
    FileOpResult,
    MoveDiff,
    MoveDiffPreview,
    SafeOpType,
)
from scholardesk.vault import (
    DEFAULT_PREVIEW_CHARS,
    VaultJail,
    VaultJailViolation,
    compute_sha256,
)

_ARCHIVE_PREFIX = "_archive/"


def _infer_subject(rel_path: str) -> str:
    """Infer a non-empty subject label from a normalized POSIX vault-relative path."""
    parts = [part.strip() for part in rel_path.replace("\\", "/").split("/") if part.strip()]
    if not parts or parts[0] in ("inbox", "_archive"):
        return "UNCLASSIFIED"
    if parts[0].lower() == "organized":
        if len(parts) >= 3:
            return parts[1][:64]
        return "UNCLASSIFIED"
    return parts[0][:64]


def _ensure_document_row(
    conn: sqlite3.Connection,
    *,
    file_sha256: str,
    vault_rel_path: str,
    file_path: Path,
) -> None:
    """Insert a documents record if absent so file_ops_log FK (ON DELETE RESTRICT) holds."""
    existing = conn.execute(
        "SELECT 1 FROM documents WHERE file_sha256 = ?",
        (file_sha256,),
    ).fetchone()
    if existing is not None:
        return

    conn.execute(
        """
        INSERT INTO documents (
            file_sha256,
            vault_rel_path,
            filename,
            subject,
            doc_type,
            page_count,
            file_size_bytes,
            is_archived
        ) VALUES (?, ?, ?, ?, 'other', 0, ?, ?)
        """,
        (
            file_sha256,
            vault_rel_path,
            file_path.name,
            _infer_subject(vault_rel_path),
            file_path.stat().st_size,
            1 if vault_rel_path.startswith(_ARCHIVE_PREFIX) else 0,
        ),
    )


class FileOpsEngine:
    """Core file inspection, dry-run preview, verified move execution, and atomic rollback."""

    def __init__(
        self,
        vault_root: Path | str,
        db_path: Path | str,
        *,
        approval_store: ApprovalTokenStore | None = None,
        gate: MutationGate | None = None,
    ) -> None:
        self.vault = VaultJail(vault_root)
        self.db_path = Path(db_path).resolve()
        self.approval_store = approval_store if approval_store is not None else ApprovalTokenStore()
        self.gate = gate if gate is not None else MutationGate()

    def inspect_vault_file(
        self,
        rel_path: str,
        max_preview_chars: int = DEFAULT_PREVIEW_CHARS,
    ) -> dict[str, object]:
        """Inspect a file strictly inside the Vault root (read-only, no Ring-4 approval)."""
        try:
            return self.vault.inspect_file(rel_path, max_preview_chars=max_preview_chars)
        except VaultJailViolation as exc:
            return {
                "code": exc.code,
                "error": str(exc),
                "ok": False,
            }

    def preview_move_diff(
        self,
        *,
        src_rel_path: str,
        dst_rel_path: str,
        file_sha256: str,
        op_type: SafeOpType,
    ) -> MoveDiffPreview:
        """Validate Vault containment, collisions, and Lean 4 safety rules without mutating disk."""
        try:
            src_resolved = self.vault.resolve_path(src_rel_path)
            dst_resolved = self.vault.resolve_path(dst_rel_path)
        except VaultJailViolation as exc:
            return MoveDiffPreview(
                collision=False,
                diff=None,
                error=str(exc),
                lean_verdict="BLOCK",
                requires_human_approval=False,
            )

        norm_src = self.vault.to_rel_path(src_resolved)
        norm_dst = self.vault.to_rel_path(dst_resolved)

        if op_type == "archive" and not norm_dst.startswith(_ARCHIVE_PREFIX):
            return MoveDiffPreview(
                collision=False,
                diff=None,
                error="Archive operations must target a path under '_archive/'.",
                lean_verdict="BLOCK",
                requires_human_approval=False,
            )

        if src_resolved.is_file() and compute_sha256(src_resolved) != file_sha256:
            return MoveDiffPreview(
                collision=False,
                diff=None,
                error="Source file SHA-256 does not match proposal.",
                lean_verdict="BLOCK",
                requires_human_approval=False,
            )

        collision = dst_resolved.exists() or dst_resolved.is_symlink()
        verdict = self.gate.evaluate_move(
            vault=self.vault,
            src_rel_path=norm_src,
            dst_rel_path=norm_dst,
            op_type=op_type,
            rollback_logged=True,
            human_approved=True,
        )

        if collision:
            return MoveDiffPreview(
                collision=True,
                diff=None,
                error="Destination already exists; overwrite is forbidden.",
                lean_verdict="BLOCK",
                requires_human_approval=False,
            )

        if verdict.verdict != "ALLOW":
            return MoveDiffPreview(
                collision=False,
                diff=None,
                error="; ".join(verdict.reasons) or "Mutation blocked by safety kernel.",
                lean_verdict="BLOCK",
                requires_human_approval=False,
            )

        return MoveDiffPreview(
            collision=False,
            diff=MoveDiff(before=norm_src, after=norm_dst),
            lean_verdict="ALLOW",
            requires_human_approval=True,
        )

    def execute_verified_move(
        self,
        request: ExecuteVerifiedMoveInput | dict[str, object],
    ) -> FileOpResult:
        """Execute a Ring-4 approved, WAL-logged, Lean-verified atomic move/rename/archive."""
        req = (
            request
            if isinstance(request, ExecuteVerifiedMoveInput)
            else ExecuteVerifiedMoveInput.model_validate(request)
        )

        # 1. Ring-1 Vault containment check before touching DB or filesystem
        try:
            src_resolved = self.vault.resolve_path(req.src_rel_path)
            dst_resolved = self.vault.resolve_path(req.dst_rel_path)
        except VaultJailViolation as exc:
            return FileOpResult(
                code=exc.code,
                error=str(exc),
                status="BLOCKED",
            )

        norm_src = self.vault.to_rel_path(src_resolved)
        norm_dst = self.vault.to_rel_path(dst_resolved)

        if req.op_type == "archive" and not norm_dst.startswith(_ARCHIVE_PREFIX):
            return FileOpResult(
                code="ARCHIVE_PATH_INVALID",
                error="Archive operations must target a path under '_archive/'.",
                status="BLOCKED",
            )

        # 2. Ring-4 diff-bound single-use approval token check BEFORE touching filesystem
        token_valid = self.approval_store.verify_and_consume(
            token=req.approval_token,
            file_sha256=req.file_sha256,
            src_rel_path=norm_src,
            dst_rel_path=norm_dst,
            op_type=req.op_type,
        )
        if not token_valid:
            return FileOpResult(
                code="APPROVAL_TOKEN_INVALID",
                error="Ring-4 human approval token not verified.",
                status="BLOCKED",
            )

        # 3. Verify source exists and matches approved SHA-256
        if not src_resolved.is_file():
            return FileOpResult(
                code="SOURCE_NOT_FOUND",
                error="Source file does not exist inside the Vault.",
                status="BLOCKED",
            )

        actual_sha256 = compute_sha256(src_resolved)
        if actual_sha256 != req.file_sha256:
            return FileOpResult(
                code="SHA256_MISMATCH",
                error="Source file SHA-256 does not match approved proposal.",
                status="BLOCKED",
            )

        op_id = f"op_{uuid.uuid4().hex[:16]}"
        proposal_payload = {
            "dst_rel_path": norm_dst,
            "file_sha256": req.file_sha256,
            "human_approved": True,
            "op_type": req.op_type,
            "src_rel_path": norm_src,
        }
        proposal_json = json.dumps(proposal_payload, sort_keys=True)

        conn = connect_rw(self.db_path)
        try:
            # 4. Atomic WAL-first PENDING insert BEFORE MutationGate and filesystem move
            _ensure_document_row(
                conn,
                file_sha256=req.file_sha256,
                vault_rel_path=norm_src,
                file_path=src_resolved,
            )
            conn.execute(
                """
                INSERT INTO file_ops_log (
                    op_id,
                    file_sha256,
                    op_type,
                    src_rel_path,
                    dst_rel_path,
                    proposal_json,
                    lean_verdict,
                    human_approved,
                    status
                ) VALUES (?, ?, ?, ?, ?, ?, 'BLOCK', 1, 'PENDING')
                """,
                (
                    op_id,
                    req.file_sha256,
                    req.op_type,
                    norm_src,
                    norm_dst,
                    proposal_json,
                ),
            )
            conn.commit()

            # 5. Layer-3 Lean 4 MutationGate verification (rollback_logged=True now guaranteed)
            verdict = self.gate.evaluate_move(
                vault=self.vault,
                src_rel_path=norm_src,
                dst_rel_path=norm_dst,
                op_type=req.op_type,
                rollback_logged=True,
                human_approved=True,
            )
            if verdict.verdict != "ALLOW":
                reason_text = "; ".join(verdict.reasons) or "Mutation blocked by Lean 4 FileSafetyKernel."
                error_code = (
                    "DST_ALREADY_EXISTS"
                    if "DST_ALREADY_EXISTS" in verdict.reasons
                    else "MUTATION_BLOCKED"
                )
                conn.execute(
                    """
                    UPDATE file_ops_log
                    SET status = 'FAILED',
                        lean_verdict = 'BLOCK',
                        error_detail = ?,
                        completed_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                    WHERE op_id = ?
                    """,
                    (reason_text, op_id),
                )
                conn.commit()
                return FileOpResult(
                    code=error_code,
                    error=reason_text,
                    op_id=op_id,
                    rollback_ready=False,
                    status="FAILED",
                )

            # 6. Execute filesystem move (zero destructive calls)
            try:
                dst_resolved.parent.mkdir(parents=True, exist_ok=True)
                if dst_resolved.exists() or dst_resolved.is_symlink():
                    raise FileExistsError("Destination already exists; overwrite is forbidden.")
                shutil.move(str(src_resolved), str(dst_resolved))
            except OSError as exc:
                conn.execute(
                    """
                    UPDATE file_ops_log
                    SET status = 'FAILED',
                        lean_verdict = 'ALLOW',
                        error_detail = ?,
                        completed_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                    WHERE op_id = ?
                    """,
                    (str(exc), op_id),
                )
                conn.commit()
                return FileOpResult(
                    code="MOVE_EXECUTION_FAILED",
                    error=str(exc),
                    op_id=op_id,
                    rollback_ready=False,
                    status="FAILED",
                )

            # 7. Atomically commit COMMITTED status and update documents table
            is_archived = 1 if req.op_type == "archive" else 0
            conn.execute(
                """
                UPDATE file_ops_log
                SET status = 'COMMITTED',
                    lean_verdict = 'ALLOW',
                    completed_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE op_id = ?
                """,
                (op_id,),
            )
            conn.execute(
                """
                UPDATE documents
                SET vault_rel_path = ?,
                    filename = ?,
                    is_archived = ?,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE file_sha256 = ?
                """,
                (norm_dst, dst_resolved.name, is_archived, req.file_sha256),
            )
            conn.commit()
        finally:
            conn.close()

        return FileOpResult(
            op_id=op_id,
            rollback_ready=True,
            status="COMMITTED",
        )

    def rollback_file_op(self, op_id: str) -> FileOpResult:
        """Restore a COMMITTED file operation to its original path with SHA-256 verification."""
        if not isinstance(op_id, str) or not op_id.strip():
            return FileOpResult(
                code="OP_NOT_FOUND",
                error="No committed operation found for op_id.",
                status="BLOCKED",
            )

        conn = connect_rw(self.db_path)
        try:
            row = conn.execute(
                """
                SELECT op_id, file_sha256, op_type, src_rel_path, dst_rel_path, status
                FROM file_ops_log
                WHERE op_id = ?
                """,
                (op_id,),
            ).fetchone()
            if row is None:
                return FileOpResult(
                    code="OP_NOT_FOUND",
                    error="No committed operation found for op_id.",
                    op_id=op_id,
                    status="BLOCKED",
                )

            row_op_type = str(row["op_type"])
            row_status = str(row["status"])
            expected_sha256 = str(row["file_sha256"])
            orig_src_rel = str(row["src_rel_path"])
            orig_dst_rel = str(row["dst_rel_path"])

            if row_op_type == "rollback":
                return FileOpResult(
                    code="OP_NOT_ROLLBACKABLE",
                    error="Cannot roll back a rollback audit entry.",
                    op_id=op_id,
                    status="BLOCKED",
                )

            if row_status == "ROLLED_BACK":
                return FileOpResult(
                    code="OP_ALREADY_ROLLED_BACK",
                    error=f"Operation '{op_id}' has already been rolled back.",
                    op_id=op_id,
                    status="BLOCKED",
                )

            if row_status != "COMMITTED":
                return FileOpResult(
                    code="OP_NOT_COMMITTED",
                    error=f"Operation '{op_id}' has status '{row_status}' and cannot be rolled back.",
                    op_id=op_id,
                    status="BLOCKED",
                )

            try:
                current_path = self.vault.resolve_path(orig_dst_rel)
                restore_path = self.vault.resolve_path(orig_src_rel)
            except VaultJailViolation as exc:
                return FileOpResult(
                    code=exc.code,
                    error=str(exc),
                    op_id=op_id,
                    status="BLOCKED",
                )

            if not current_path.is_file():
                return FileOpResult(
                    code="ROLLBACK_SOURCE_MISSING",
                    error="Committed destination file is missing and cannot be restored.",
                    op_id=op_id,
                    status="FAILED",
                )

            if compute_sha256(current_path) != expected_sha256:
                return FileOpResult(
                    code="SHA256_MISMATCH",
                    error="File SHA-256 integrity check failed before rollback.",
                    op_id=op_id,
                    status="BLOCKED",
                )

            if restore_path.exists() or restore_path.is_symlink():
                return FileOpResult(
                    code="ROLLBACK_COLLISION",
                    error="Original path already exists; rollback overwrite is forbidden.",
                    op_id=op_id,
                    status="BLOCKED",
                )

            try:
                restore_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(current_path), str(restore_path))
            except OSError as exc:
                return FileOpResult(
                    code="ROLLBACK_EXECUTION_FAILED",
                    error=str(exc),
                    op_id=op_id,
                    status="FAILED",
                )

            if compute_sha256(restore_path) != expected_sha256:
                return FileOpResult(
                    code="SHA256_MISMATCH",
                    error="File SHA-256 integrity check failed after rollback.",
                    op_id=op_id,
                    status="FAILED",
                )

            rollback_audit_id = f"rb_{uuid.uuid4().hex[:16]}"
            audit_json = json.dumps({"rolled_back_op_id": op_id}, sort_keys=True)
            restored_is_archived = 1 if orig_src_rel.startswith(_ARCHIVE_PREFIX) else 0

            conn.execute(
                """
                UPDATE file_ops_log
                SET status = 'ROLLED_BACK',
                    completed_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE op_id = ?
                """,
                (op_id,),
            )
            conn.execute(
                """
                INSERT INTO file_ops_log (
                    op_id,
                    file_sha256,
                    op_type,
                    src_rel_path,
                    dst_rel_path,
                    proposal_json,
                    lean_verdict,
                    human_approved,
                    status,
                    completed_at
                ) VALUES (?, ?, 'rollback', ?, ?, ?, 'ALLOW', 1, 'COMMITTED', strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                """,
                (
                    rollback_audit_id,
                    expected_sha256,
                    orig_dst_rel,
                    orig_src_rel,
                    audit_json,
                ),
            )
            conn.execute(
                """
                UPDATE documents
                SET vault_rel_path = ?,
                    filename = ?,
                    is_archived = ?,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE file_sha256 = ?
                """,
                (orig_src_rel, restore_path.name, restored_is_archived, expected_sha256),
            )
            conn.commit()
        finally:
            conn.close()

        return FileOpResult(
            op_id=op_id,
            restored_rel_path=orig_src_rel,
            status="ROLLED_BACK",
        )
