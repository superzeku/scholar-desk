"""ScholarDesk Milestone 1 CLI (`sdesk`).

Binding contracts:
- docs/ARCHITECTURE.md Sections 3, 5, 6, 7
- docs/HARNESS_AND_EVALS.md Section 1 (Ring-1 Containment & Ring-4 Permissions)
- plans/milestone-1-core-organizer.md Slice 8 & Section 6 (single-process interactive organize)
- pyproject.toml [project.scripts] (sdesk = scholardesk.cli:main)
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from scholardesk.db import connect_ro, init_db
from scholardesk.file_ops import FileOpsEngine
from scholardesk.llm_runtime import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    LlamaServerClient,
    LoopbackOnlyError,
    validate_loopback_url,
)
from scholardesk.schemas import ExecuteVerifiedMoveInput, MoveDiffPreview, SafeOpType, TriageProposal
from scholardesk.triage_filter import DeterministicTriageFilter
from scholardesk.triage_stage_b import StageBTriager
from scholardesk.vault import VaultJail, VaultJailViolation, compute_sha256

_DEFAULT_VAULT_ENV = "SCHOLARDESK_VAULT"
_DEFAULT_DB_ENV = "SCHOLARDESK_DB"
_DEFAULT_LLM_URL = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}"


@dataclass(frozen=True)
class _PlannedMove:
    proposal: TriageProposal
    op_type: SafeOpType
    preview: MoveDiffPreview
    source: Literal["Stage-A", "Stage-B"] = "Stage-A"


def _default_vault_path() -> Path:
    env_val = os.environ.get(_DEFAULT_VAULT_ENV)
    if env_val:
        return Path(env_val)
    return Path.cwd() / "vault"


def _default_db_path() -> Path:
    env_val = os.environ.get(_DEFAULT_DB_ENV)
    if env_val:
        return Path(env_val)
    return Path.cwd() / ".scholardesk" / "scholardesk.db"


def _resolve_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    vault_arg = getattr(args, "vault", None)
    db_arg = getattr(args, "db", None)
    vault_root = Path(vault_arg).resolve() if vault_arg else _default_vault_path().resolve()
    db_path = Path(db_arg).resolve() if db_arg else _default_db_path().resolve()
    return vault_root, db_path


def _scan_vault_files(vault: VaultJail, *, include_archive: bool = False) -> list[str]:
    """Return sorted POSIX vault-relative paths for regular files inside the Vault."""
    if not vault.vault_root.is_dir():
        return []

    rel_paths: list[str] = []
    for path in sorted(vault.vault_root.rglob("*")):
        if not path.is_file():
            continue
        try:
            rel = vault.to_rel_path(path)
        except VaultJailViolation:
            continue
        parts = rel.split("/")
        if any(part.startswith(".") for part in parts):
            continue
        if not include_archive and parts[0] == "_archive":
            continue
        rel_paths.append(rel)
    return sorted(rel_paths)


def _print_diff_table(planned: Sequence[_PlannedMove]) -> None:
    headers = ("#", "Source", "Op", "Before", "After", "Verdict")
    rows: list[tuple[str, str, str, str, str, str]] = []
    for idx, item in enumerate(planned, start=1):
        verdict_label = item.preview.lean_verdict
        if verdict_label != "ALLOW" and item.preview.error:
            verdict_label = f"{verdict_label} ({item.preview.error})"
        rows.append(
            (
                str(idx),
                item.source,
                item.op_type,
                item.proposal.src_rel_path,
                item.proposal.target_rel_path,
                verdict_label,
            )
        )

    widths = [len(h) for h in headers]
    for row in rows:
        for col, cell in enumerate(row):
            if len(cell) > widths[col]:
                widths[col] = len(cell)

    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print(fmt.format(*("-" * w for w in widths)))
    for row in rows:
        print(fmt.format(*row))


def _cmd_init(args: argparse.Namespace) -> int:
    vault_root, db_path = _resolve_paths(args)
    vault_root.mkdir(parents=True, exist_ok=True)
    (vault_root / "inbox").mkdir(parents=True, exist_ok=True)
    (vault_root / "_archive").mkdir(parents=True, exist_ok=True)
    resolved_db = init_db(db_path)

    print(f"Initialized ScholarDesk Vault: {vault_root}")
    print(f"Initialized SQLite WAL database: {resolved_db} (journal_mode=WAL)")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    vault_root, db_path = _resolve_paths(args)
    engine = FileOpsEngine(vault_root=vault_root, db_path=db_path)
    result = engine.inspect_vault_file(args.rel_path, max_preview_chars=args.max_chars)
    if result.get("ok") is False:
        print(
            f"[BLOCKED] {result.get('code', 'ERROR')}: {result.get('error', 'Unable to inspect file.')}",
            file=sys.stderr,
        )
        return 1
    if not result.get("exists"):
        print(f"File not found inside Vault: {result.get('rel_path')}", file=sys.stderr)
        return 1

    print(f"Path:       {result['rel_path']}")
    print(f"SHA-256:    {result['file_sha256']}")
    print(f"Size:       {result['file_size_bytes']} bytes")
    if result.get("page_count") is not None:
        print(f"Pages:      {result['page_count']}")
    preview = str(result.get("preview_text", ""))
    if preview:
        print("Preview:")
        print(preview)
    return 0


def _cmd_organize(args: argparse.Namespace) -> int:
    vault_root, db_path = _resolve_paths(args)
    if not db_path.is_file():
        print(f"Database not initialized: {db_path}. Run 'sdesk init' first.", file=sys.stderr)
        return 1

    vault = VaultJail(vault_root)
    if args.rel_path:
        try:
            resolved = vault.resolve_path(args.rel_path)
            target_files = [vault.to_rel_path(resolved)]
        except VaultJailViolation as exc:
            print(f"[BLOCKED] {exc.code}: {exc}", file=sys.stderr)
            return 1
        if not resolved.is_file():
            print(f"File not found inside Vault: {target_files[0]}", file=sys.stderr)
            return 1
    else:
        target_files = _scan_vault_files(vault, include_archive=False)

    triage_filter = DeterministicTriageFilter(vault_root=vault_root, db_path=db_path)
    engine = FileOpsEngine(vault_root=vault_root, db_path=db_path)

    stage_b_triager: StageBTriager | None = None
    if args.use_llm:
        try:
            validated_llm_url = validate_loopback_url(args.llm_url)
        except LoopbackOnlyError as exc:
            print(f"[BLOCKED] {exc.code}: {exc}", file=sys.stderr)
            return 1
        llm_client = LlamaServerClient(base_url=validated_llm_url)
        stage_b_triager = StageBTriager(vault_root=vault_root, client=llm_client)

    planned: list[_PlannedMove] = []
    manual_review: list[str] = []
    already_organized = 0

    for rel in target_files:
        stage_a = triage_filter.triage_file(rel)
        if stage_a.decision == "already_organized":
            already_organized += 1
            continue

        proposal: TriageProposal | None = stage_a.proposal
        source: Literal["Stage-A", "Stage-B"] = "Stage-A"

        if stage_a.decision == "needs_stage_b":
            if stage_b_triager is not None:
                stage_b = stage_b_triager.triage_file(rel)
                proposal = stage_b.proposal
                source = "Stage-B"
            else:
                manual_review.append(rel)
                continue

        if proposal is None or proposal.op_type == "needs_manual_review":
            manual_review.append(rel)
            continue

        safe_op = cast(SafeOpType, proposal.op_type)
        preview = engine.preview_move_diff(
            src_rel_path=proposal.src_rel_path,
            dst_rel_path=proposal.target_rel_path,
            file_sha256=proposal.file_sha256,
            op_type=safe_op,
        )
        planned.append(
            _PlannedMove(proposal=proposal, op_type=safe_op, preview=preview, source=source)
        )

    if planned:
        _print_diff_table(planned)
    else:
        print("No deterministic file moves proposed.")

    if manual_review:
        print(f"Needs manual review ({len(manual_review)}): {', '.join(manual_review)}")
    if already_organized:
        print(f"Already organized: {already_organized} file(s)")

    if args.dry_run:
        print("Dry run complete. Zero disk mutations performed.")
        return 0

    executable = [item for item in planned if item.preview.lean_verdict == "ALLOW"]
    if not executable:
        return 0

    try:
        reply = input(f"Apply {len(executable)} verified file operation(s)? [y/N]: ")
    except EOFError:
        reply = ""

    if reply.strip().lower() != "y":
        print("Aborted by user. Zero files moved.")
        return 0

    had_failure = False
    for item in executable:
        token = engine.approval_store.issue(
            file_sha256=item.proposal.file_sha256,
            src_rel_path=item.proposal.src_rel_path,
            dst_rel_path=item.proposal.target_rel_path,
            op_type=item.op_type,
        )
        move_req = ExecuteVerifiedMoveInput(
            approval_token=token,
            dst_rel_path=item.proposal.target_rel_path,
            file_sha256=item.proposal.file_sha256,
            human_approved=True,
            op_type=item.op_type,
            src_rel_path=item.proposal.src_rel_path,
        )
        res = engine.execute_verified_move(move_req)
        if res.status == "COMMITTED":
            print(
                f"[{res.status}] {res.op_id}: {item.proposal.src_rel_path} -> {item.proposal.target_rel_path}"
            )
        else:
            had_failure = True
            print(
                f"[{res.status}] {res.code or 'ERROR'}: {item.proposal.src_rel_path} ({res.error})",
                file=sys.stderr,
            )

    return 1 if had_failure else 0


def _lookup_latest_committed_op(db_path: Path) -> tuple[str, str] | None:
    conn = connect_ro(db_path)
    try:
        row = conn.execute(
            """
            SELECT op_id, file_sha256
            FROM file_ops_log
            WHERE status = 'COMMITTED' AND op_type != 'rollback'
            ORDER BY rowid DESC
            LIMIT 1
            """
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    return str(row["op_id"]), str(row["file_sha256"])


def _lookup_op_sha256(db_path: Path, op_id: str) -> str | None:
    conn = connect_ro(db_path)
    try:
        row = conn.execute(
            "SELECT file_sha256 FROM file_ops_log WHERE op_id = ?",
            (op_id,),
        ).fetchone()
    finally:
        conn.close()
    return str(row["file_sha256"]) if row is not None else None


def _cmd_undo(args: argparse.Namespace) -> int:
    vault_root, db_path = _resolve_paths(args)
    if not db_path.is_file():
        print(f"Database not initialized: {db_path}. Run 'sdesk init' first.", file=sys.stderr)
        return 1

    target_op_id: str | None = args.op_id
    expected_sha: str | None = None

    if target_op_id is None:
        latest = _lookup_latest_committed_op(db_path)
        if latest is None:
            print("No committed file operations available to undo.", file=sys.stderr)
            return 1
        target_op_id, expected_sha = latest
    else:
        expected_sha = _lookup_op_sha256(db_path, target_op_id)

    engine = FileOpsEngine(vault_root=vault_root, db_path=db_path)
    result = engine.rollback_file_op(target_op_id)
    if result.status != "ROLLED_BACK" or result.restored_rel_path is None:
        print(
            f"[{result.status}] {result.code or 'ROLLBACK_FAILED'}: {result.error}",
            file=sys.stderr,
        )
        return 1

    restored_path = engine.vault.resolve_path(result.restored_rel_path)
    verified_sha = compute_sha256(restored_path)
    sha_status = "VERIFIED" if (expected_sha is None or verified_sha == expected_sha) else "MISMATCH"
    print(f"[ROLLED_BACK] {result.op_id}")
    print(f"Restored path: {result.restored_rel_path}")
    print(f"SHA-256 ({sha_status}): {verified_sha}")
    return 0


def _cmd_history(args: argparse.Namespace) -> int:
    _vault_root, db_path = _resolve_paths(args)
    if not db_path.is_file():
        print(f"Database not initialized: {db_path}. Run 'sdesk init' first.", file=sys.stderr)
        return 1

    conn = connect_ro(db_path)
    try:
        rows = conn.execute(
            """
            SELECT op_id, op_type, status, lean_verdict, src_rel_path, dst_rel_path, created_at
            FROM file_ops_log
            ORDER BY rowid DESC
            LIMIT ?
            """,
            (args.limit,),
        ).fetchall()
    except sqlite3.Error as exc:
        print(f"Failed to read file_ops_log: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()

    if not rows:
        print("No file operations recorded yet.")
        return 0

    headers = ("op_id", "op_type", "status", "lean", "src_rel_path", "dst_rel_path")
    table_rows = [
        (
            str(r["op_id"]),
            str(r["op_type"]),
            str(r["status"]),
            str(r["lean_verdict"]),
            str(r["src_rel_path"]),
            str(r["dst_rel_path"]),
        )
        for r in rows
    ]
    widths = [len(h) for h in headers]
    for row in table_rows:
        for idx, cell in enumerate(row):
            if len(cell) > widths[idx]:
                widths[idx] = len(cell)
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print(fmt.format(*("-" * w for w in widths)))
    for row in table_rows:
        print(fmt.format(*row))
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    vault_root, db_path = _resolve_paths(args)
    if not db_path.is_file():
        print(f"Database not initialized: {db_path}. Run 'sdesk init' first.", file=sys.stderr)
        return 1

    vault = VaultJail(vault_root)
    vault_files = _scan_vault_files(vault, include_archive=True)

    conn = connect_ro(db_path)
    try:
        doc_count = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        archived_count = int(
            conn.execute("SELECT COUNT(*) FROM documents WHERE is_archived = 1").fetchone()[0]
        )
        total_ops = int(conn.execute("SELECT COUNT(*) FROM file_ops_log").fetchone()[0])
        committed_ops = int(
            conn.execute(
                "SELECT COUNT(*) FROM file_ops_log WHERE status = 'COMMITTED' AND op_type != 'rollback'"
            ).fetchone()[0]
        )
        rolled_back_ops = int(
            conn.execute("SELECT COUNT(*) FROM file_ops_log WHERE status = 'ROLLED_BACK'").fetchone()[0]
        )
        latest_row = conn.execute(
            "SELECT op_id, status FROM file_ops_log ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
    finally:
        conn.close()

    print(f"Vault root:        {vault_root}")
    print(f"Database:          {db_path}")
    print(f"Vault files:       {len(vault_files)}")
    print(f"Indexed documents: {doc_count} (archived: {archived_count})")
    print(f"File ops logged:   {total_ops} (committed: {committed_ops}, rolled_back: {rolled_back_ops})")
    if latest_row is not None:
        print(f"Latest op:         {latest_row['op_id']} ({latest_row['status']})")
    return 0


def _add_shared_path_args(parser: argparse.ArgumentParser, *, suppress_defaults: bool) -> None:
    default_val: object = argparse.SUPPRESS if suppress_defaults else None
    parser.add_argument(
        "--vault",
        default=default_val,
        help="Path to the ScholarDesk Vault root directory.",
    )
    parser.add_argument(
        "--db",
        default=default_val,
        help="Path to the ScholarDesk SQLite WAL database file.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sdesk",
        description="ScholarDesk: 100% offline, local-first academic file organizer.",
    )
    _add_shared_path_args(parser, suppress_defaults=False)

    subparsers = parser.add_subparsers(dest="command", required=True)

    init_p = subparsers.add_parser("init", help="Initialize Vault directory and SQLite WAL database.")
    _add_shared_path_args(init_p, suppress_defaults=True)
    init_p.set_defaults(handler=_cmd_init)

    inspect_p = subparsers.add_parser("inspect", help="Inspect a file inside the Vault (read-only).")
    _add_shared_path_args(inspect_p, suppress_defaults=True)
    inspect_p.add_argument("rel_path", help="Vault-relative path to inspect.")
    inspect_p.add_argument("--max-chars", type=int, default=2000, help="Preview length (100..4000).")
    inspect_p.set_defaults(handler=_cmd_inspect)

    org_p = subparsers.add_parser(
        "organize",
        help=(
            "Scan Vault via Stage-A filter (and optional Stage-B LLM), "
            "show Before/After diff, prompt [y/N], and execute."
        ),
    )
    _add_shared_path_args(org_p, suppress_defaults=True)
    org_p.add_argument("rel_path", nargs="?", default=None, help="Optional single Vault-relative path.")
    org_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview Before/After diff with zero disk mutations and zero approval prompt.",
    )
    org_p.add_argument(
        "--use-llm",
        action="store_true",
        default=False,
        help="Escalate ambiguous Stage-A files (needs_stage_b) to local loopback Stage-B Qwen3-4B.",
    )
    org_p.add_argument(
        "--llm-url",
        default=_DEFAULT_LLM_URL,
        help=f"Loopback-only llama-server base URL (default: {_DEFAULT_LLM_URL}).",
    )
    org_p.set_defaults(handler=_cmd_organize)

    undo_p = subparsers.add_parser(
        "undo",
        aliases=["rollback"],
        help="Roll back a committed file operation by op_id (or the latest committed op).",
    )
    _add_shared_path_args(undo_p, suppress_defaults=True)
    undo_p.add_argument("op_id", nargs="?", default=None, help="Optional op_id to roll back.")
    undo_p.set_defaults(handler=_cmd_undo)

    hist_p = subparsers.add_parser("history", help="Inspect file_ops_log in strict read-only mode.")
    _add_shared_path_args(hist_p, suppress_defaults=True)
    hist_p.add_argument("--limit", type=int, default=20, help="Maximum rows to display.")
    hist_p.set_defaults(handler=_cmd_history)

    status_p = subparsers.add_parser("status", help="Display Vault and SQLite status (read-only).")
    _add_shared_path_args(status_p, suppress_defaults=True)
    status_p.set_defaults(handler=_cmd_status)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = args.handler
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
