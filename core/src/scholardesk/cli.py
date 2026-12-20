"""ScholarDesk Milestone 1 & 2 CLI (`sdesk`).

Binding contracts:
- docs/ARCHITECTURE.md Sections 3, 5, 6, 7
- docs/HARNESS_AND_EVALS.md Section 1 (Ring-1 Containment & Ring-4 Permissions)
- plans/milestone-1-core-organizer.md Slice 8 & Section 6 (single-process interactive organize)
- plans/milestone-2-local-rag.md Slice 14 (index, search, ask, sessions)
- pyproject.toml [project.scripts] (sdesk = scholardesk.cli:main)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal, cast

from scholardesk.db import connect_ro, init_db
from scholardesk.eval_runner import (
    DEFAULT_GOLDEN_DATASET_PATH,
    format_eval_report,
    list_eval_runs,
    persist_eval_run,
    run_calibration_sweep,
    run_eval_suite,
)
from scholardesk.file_ops import FileOpsEngine
from scholardesk.ingestion import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, VaultIngestor
from scholardesk.llm_runtime import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    LlamaRuntimeError,
    LlamaServerClient,
    LoopbackOnlyError,
    validate_loopback_host,
    validate_loopback_url,
)
from scholardesk.local_api import DEFAULT_API_HOST, DEFAULT_API_PORT, create_local_api_server
from scholardesk.qa_engine import DEFAULT_TOP_K, GroundedQAEngine
from scholardesk.rag_schemas import Citation, DocumentChunk
from scholardesk.reranker import (
    DEFAULT_GROUNDING_THRESHOLD_X1000,
    DEFAULT_LIVE_GROUNDING_THRESHOLD_X1000,
)
from scholardesk.retrieval import (
    DeterministicHashEmbedder,
    Embedder,
    HybridRetriever,
    LlamaServerEmbedder,
    SubjectFilterRequiredError,
)
from scholardesk.schemas import (
    ExecuteVerifiedMoveInput,
    MoveDiffPreview,
    SafeOpType,
    TopicProposal,
    TriageProposal,
)
from scholardesk.sessions import SessionNotFoundError, StudySessionStore, SubjectMismatchError
from scholardesk.topic_classifier import (
    DEFAULT_MAX_FILENAME_LENGTH,
    TopicTaxonomyInput,
    build_organized_rel_path,
    classify_file_topic,
)
from scholardesk.triage_filter import DeterministicTriageFilter
from scholardesk.triage_stage_b import StageBTriager
from scholardesk.vault import VaultJail, VaultJailViolation, compute_sha256

_DEFAULT_VAULT_ENV = "SCHOLARDESK_VAULT"
_DEFAULT_DB_ENV = "SCHOLARDESK_DB"
_DEFAULT_LANCEDB_ENV = "SCHOLARDESK_LANCEDB"
_DEFAULT_LLM_URL = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}"


@dataclass(frozen=True)
class _PlannedMove:
    proposal: TriageProposal
    op_type: SafeOpType
    preview: MoveDiffPreview
    source: Literal["Stage-A", "Stage-B"] = "Stage-A"


@dataclass(frozen=True)
class _PlannedTopicMove:
    proposal: TopicProposal
    file_sha256: str
    op_type: SafeOpType
    preview: MoveDiffPreview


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


def _resolve_lancedb_path(args: argparse.Namespace, db_path: Path) -> Path:
    lancedb_arg = getattr(args, "lancedb", None)
    if lancedb_arg:
        return Path(lancedb_arg).resolve(strict=False)
    env_val = os.environ.get(_DEFAULT_LANCEDB_ENV)
    if env_val:
        return Path(env_val).resolve(strict=False)
    return (db_path.parent / "lancedb").resolve(strict=False)


def _format_pages(page_start: int, page_end: int) -> str:
    return str(page_start) if page_start == page_end else f"{page_start}-{page_end}"


def _truncate_snippet(text: str, *, max_len: int = 80) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_len:
        return collapsed
    return f"{collapsed[: max_len - 3].rstrip()}..."


def _truncate_middle(text: str, *, max_len: int = 40) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_len:
        return collapsed
    if max_len <= 3:
        return collapsed[:max_len]
    keep = max_len - 3
    head = (keep + 1) // 2
    tail = keep - head
    if tail <= 0:
        return f"{collapsed[:head]}..."
    return f"{collapsed[:head]}...{collapsed[-tail:]}"


def _print_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            if len(cell) > widths[idx]:
                widths[idx] = len(cell)
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print(fmt.format(*("-" * w for w in widths)))
    for row in rows:
        print(fmt.format(*row))


def _print_citations_table(citations: Sequence[Citation]) -> None:
    rows = [
        (
            str(idx),
            citation.rel_path,
            _format_pages(citation.page_start, citation.page_end),
            citation.chunk_id,
            _truncate_snippet(citation.quote_span, max_len=64),
        )
        for idx, citation in enumerate(citations, start=1)
    ]
    _print_table(("#", "File (rel_path)", "Pages", "Chunk ID", "Quote"), rows)


def _build_embedder(embedder_kind: str, llm_url: str) -> Embedder:
    if embedder_kind == "llama":
        validated_url = validate_loopback_url(llm_url)
        return LlamaServerEmbedder(base_url=validated_url)
    return DeterministicHashEmbedder()


def _scan_vault_files(
    vault: VaultJail,
    *,
    include_archive: bool = False,
    source_dir: Path | None = None,
) -> list[str]:
    """Return sorted POSIX vault-relative paths for regular files inside the Vault."""
    scan_root = vault.vault_root if source_dir is None else source_dir
    if not scan_root.is_dir():
        return []

    rel_paths: list[str] = []
    for path in sorted(scan_root.rglob("*")):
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


def _deduplicate_topic_target(
    vault: VaultJail,
    *,
    topic_slug: str,
    filename: str,
    source_rel_path: str,
    reserved_targets: set[str],
    max_filename_length: int = DEFAULT_MAX_FILENAME_LENGTH,
) -> tuple[str, str]:
    """Deterministically append -2, -3, ... when a target collides on disk or within a batch."""
    candidate_filename = filename
    candidate_rel = build_organized_rel_path(topic_slug, candidate_filename)

    def _has_collision(rel_path: str) -> bool:
        if rel_path.lower() in reserved_targets:
            return True
        if rel_path.lower() == source_rel_path.lower():
            return False
        resolved_candidate = vault.resolve_path(rel_path)
        return resolved_candidate.exists()

    if _has_collision(candidate_rel):
        path_obj = PurePosixPath(filename)
        stem = path_obj.stem
        ext = path_obj.suffix
        counter = 2
        while True:
            suffix = f"-{counter}{ext}"
            max_stem_len = max(1, max_filename_length - len(suffix))
            trimmed_stem = stem[:max_stem_len].rstrip("-") or "doc"
            candidate_filename = f"{trimmed_stem}{suffix}"
            candidate_rel = build_organized_rel_path(topic_slug, candidate_filename)
            if not _has_collision(candidate_rel):
                break
            counter += 1

    # Ring-1: ensure deduplicated target stays strictly inside VaultJail.
    vault.resolve_path(candidate_rel)
    reserved_targets.add(candidate_rel.lower())
    return candidate_filename, candidate_rel


def _load_taxonomy_file(taxonomy_path: str) -> TopicTaxonomyInput:
    """Load a custom JSON topic taxonomy mapping from disk."""
    resolved = Path(taxonomy_path).resolve()
    if not resolved.is_file():
        raise ValueError(f"Taxonomy file not found: {resolved}")
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid taxonomy JSON file '{resolved}': {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("Taxonomy JSON must be an object mapping topic_slug to keywords.")
    return cast(TopicTaxonomyInput, raw)


def _print_topic_diff_table(planned: Sequence[_PlannedTopicMove]) -> None:
    print("Before -> After Plan (mode=topic):")
    headers = (
        "#",
        "source_rel_path",
        "topic_slug",
        "target_rel_path",
        "confidence",
        "source_stage",
        "verdict",
        "reason",
    )
    verdict_labels: list[str] = []
    for item in planned:
        verdict_label = item.preview.lean_verdict
        if verdict_label != "ALLOW" and item.preview.error:
            verdict_label = f"{verdict_label} ({item.preview.error})"
        verdict_labels.append(verdict_label)

    # Compute sane per-column width caps so long paths never wrap or corrupt PowerShell output.
    idx_width = max(len(headers[0]), len(str(len(planned))))
    topic_width = max([len(headers[2]), *(len(item.proposal.topic_slug) for item in planned)])
    conf_width = len(headers[4])
    stage_width = max([len(headers[5]), *(len(item.proposal.source_stage) for item in planned)])
    verdict_width = max([len(headers[6]), *(len(v) for v in verdict_labels)])
    separators_width = 2 * (len(headers) - 1)
    fixed_width = idx_width + topic_width + conf_width + stage_width + verdict_width + separators_width

    term_width = shutil.get_terminal_size(fallback=(160, 24)).columns
    available = max(64, term_width - fixed_width)
    src_max = min(40, max(18, int(available * 0.34)))
    dst_max = min(72, max(56, int(available * 0.48)))
    reason_max = min(40, max(16, available - src_max - dst_max))

    rows: list[tuple[str, str, str, str, str, str, str, str]] = []
    for idx, (item, verdict_label) in enumerate(zip(planned, verdict_labels, strict=True), start=1):
        rows.append(
            (
                str(idx),
                _truncate_middle(item.proposal.source_rel_path, max_len=src_max),
                item.proposal.topic_slug,
                _truncate_middle(item.proposal.target_rel_path, max_len=dst_max),
                f"{item.proposal.confidence:.2f}",
                item.proposal.source_stage,
                verdict_label,
                _truncate_snippet(item.proposal.reason, max_len=reason_max),
            )
        )
    _print_table(headers, rows)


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


def _cmd_organize_topic(
    args: argparse.Namespace,
    *,
    vault: VaultJail,
    vault_root: Path,
    db_path: Path,
    target_files: Sequence[str],
) -> int:
    validated_llm_url: str | None = None
    if args.use_llm:
        try:
            validated_llm_url = validate_loopback_url(args.llm_url)
        except LoopbackOnlyError as exc:
            print(f"[BLOCKED] {exc.code}: {exc}", file=sys.stderr)
            return 1

    custom_taxonomy: TopicTaxonomyInput | None = None
    if args.taxonomy:
        try:
            custom_taxonomy = _load_taxonomy_file(args.taxonomy)
        except ValueError as exc:
            print(f"[BLOCKED] INVALID_TAXONOMY: {exc}", file=sys.stderr)
            return 1

    engine = FileOpsEngine(vault_root=vault_root, db_path=db_path)
    planned: list[_PlannedTopicMove] = []
    reserved_targets: set[str] = set()
    already_organized = 0

    for rel in target_files:
        resolved = vault.resolve_path(rel)
        file_sha256 = compute_sha256(resolved)
        try:
            proposal = classify_file_topic(
                vault,
                rel,
                taxonomy=custom_taxonomy,
                llm_url=validated_llm_url,
                rename=bool(args.rename),
            )
        except (LoopbackOnlyError, VaultJailViolation) as exc:
            print(f"[BLOCKED] {exc.code}: {exc}", file=sys.stderr)
            return 1
        except (FileNotFoundError, ValueError) as exc:
            print(f"[ERROR] Failed to classify '{rel}': {exc}", file=sys.stderr)
            return 1

        desired_filename = (
            proposal.proposed_filename
            if args.rename
            else PurePosixPath(proposal.source_rel_path).name
        )
        desired_target = build_organized_rel_path(proposal.topic_slug, desired_filename)
        if desired_target == proposal.source_rel_path:
            reserved_targets.add(desired_target.lower())
            already_organized += 1
            continue

        final_filename, final_target = _deduplicate_topic_target(
            vault,
            topic_slug=proposal.topic_slug,
            filename=desired_filename,
            source_rel_path=proposal.source_rel_path,
            reserved_targets=reserved_targets,
        )
        updated_proposal = proposal.model_copy(
            update={
                "proposed_filename": final_filename,
                "target_rel_path": final_target,
            }
        )
        src_parent = PurePosixPath(updated_proposal.source_rel_path).parent
        dst_parent = PurePosixPath(updated_proposal.target_rel_path).parent
        safe_op: SafeOpType = "rename" if src_parent == dst_parent else "move"

        preview = engine.preview_move_diff(
            src_rel_path=updated_proposal.source_rel_path,
            dst_rel_path=updated_proposal.target_rel_path,
            file_sha256=file_sha256,
            op_type=safe_op,
        )
        planned.append(
            _PlannedTopicMove(
                proposal=updated_proposal,
                file_sha256=file_sha256,
                op_type=safe_op,
                preview=preview,
            )
        )

    if planned:
        _print_topic_diff_table(planned)
    else:
        print("No topic file moves proposed.")

    if already_organized:
        print(f"Already organized: {already_organized} file(s)")

    if args.dry_run:
        print("Dry run complete. Zero disk mutations performed.")
        return 0

    executable = [item for item in planned if item.preview.lean_verdict == "ALLOW"]
    if not executable:
        return 0

    if not args.yes:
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
            file_sha256=item.file_sha256,
            src_rel_path=item.proposal.source_rel_path,
            dst_rel_path=item.proposal.target_rel_path,
            op_type=item.op_type,
        )
        move_req = ExecuteVerifiedMoveInput(
            approval_token=token,
            dst_rel_path=item.proposal.target_rel_path,
            file_sha256=item.file_sha256,
            human_approved=True,
            op_type=item.op_type,
            src_rel_path=item.proposal.source_rel_path,
        )
        res = engine.execute_verified_move(move_req)
        if res.status == "COMMITTED":
            print(
                f"[{res.status}] {res.op_id}: "
                f"{item.proposal.source_rel_path} -> {item.proposal.target_rel_path}"
            )
        else:
            had_failure = True
            print(
                f"[{res.status}] {res.code or 'ERROR'}: "
                f"{item.proposal.source_rel_path} ({res.error})",
                file=sys.stderr,
            )

    return 1 if had_failure else 0


def _cmd_organize(args: argparse.Namespace) -> int:
    vault_root, db_path = _resolve_paths(args)
    if not db_path.is_file():
        print(f"Database not initialized: {db_path}. Run 'sdesk init' first.", file=sys.stderr)
        return 1

    if args.dry_run and args.execute:
        print("[BLOCKED] Cannot combine --dry-run and --execute.", file=sys.stderr)
        return 1

    if args.rel_path and args.source_dir:
        print("[BLOCKED] Cannot combine positional rel_path with --source-dir.", file=sys.stderr)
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
    elif args.source_dir:
        try:
            resolved_dir = vault.resolve_path(args.source_dir)
        except VaultJailViolation as exc:
            print(f"[BLOCKED] {exc.code}: {exc}", file=sys.stderr)
            return 1
        if not resolved_dir.is_dir():
            print(f"Source directory not found inside Vault: {args.source_dir}", file=sys.stderr)
            return 1
        target_files = _scan_vault_files(vault, include_archive=False, source_dir=resolved_dir)
    else:
        target_files = _scan_vault_files(vault, include_archive=False)

    if args.mode == "topic":
        return _cmd_organize_topic(
            args,
            vault=vault,
            vault_root=vault_root,
            db_path=db_path,
            target_files=target_files,
        )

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

    if not args.yes:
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


def _cmd_index(args: argparse.Namespace) -> int:
    vault_root, db_path = _resolve_paths(args)
    if not db_path.is_file():
        print(f"Database not initialized: {db_path}. Run 'sdesk init' first.", file=sys.stderr)
        return 1

    lancedb_dir = _resolve_lancedb_path(args, db_path)
    try:
        embedder = _build_embedder(args.embedder, args.llm_url)
    except LoopbackOnlyError as exc:
        print(f"[BLOCKED] {exc.code}: {exc}", file=sys.stderr)
        return 1

    try:
        retriever = HybridRetriever(
            lancedb_dir=lancedb_dir,
            vault_root=vault_root,
            db_path=db_path,
            embedder=embedder,
        )
    except ValueError as exc:
        print(f"[BLOCKED] LANCEDB_OUTSIDE_VAULT_REQUIRED: {exc}", file=sys.stderr)
        return 1

    try:
        ingestor = VaultIngestor(
            vault_root=vault_root,
            db_path=db_path,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
    except ValueError as exc:
        print(f"Invalid chunking parameters: {exc}", file=sys.stderr)
        return 1

    indexed_count = 0
    reindexed_count = 0
    skipped_count = 0
    empty_count = 0
    chunks_written = 0
    subjects: set[str] = set()

    try:
        if args.rel_path:
            res = ingestor.ingest_file(args.rel_path, subject=args.course, force=args.force)
            subjects.add(res.subject)
            if res.status == "indexed":
                indexed_count = 1
            elif res.status == "reindexed":
                reindexed_count = 1
            elif res.status == "skipped_unchanged":
                skipped_count = 1
            elif res.status == "empty":
                empty_count = 1
            if res.chunks or res.previous_sha256 is not None:
                chunks_written += retriever.index_chunks(
                    res.chunks,
                    previous_sha256=res.previous_sha256,
                )
        else:
            pending_chunks: list[DocumentChunk] = []
            pending_prev_shas: list[str] = []

            def _flush_cli_batch(chunks_batch: list[DocumentChunk], prev_shas: list[str]) -> int:
                nonlocal chunks_written
                pending_chunks.extend(chunks_batch)
                pending_prev_shas.extend(prev_shas)
                for ch in chunks_batch:
                    subjects.add(ch.subject)
                if len(pending_chunks) >= 500 or len(pending_prev_shas) >= 64:
                    written = retriever.index_chunks(
                        pending_chunks,
                        previous_sha256s=pending_prev_shas,
                    )
                    chunks_written += written
                    pending_chunks.clear()
                    pending_prev_shas.clear()
                    return written
                return 0

            summary = ingestor.ingest_vault(
                subject=args.course,
                force=args.force,
                on_batch_chunks=_flush_cli_batch,
            )
            if pending_chunks or pending_prev_shas:
                chunks_written += retriever.index_chunks(
                    pending_chunks,
                    previous_sha256s=pending_prev_shas,
                )
            indexed_count = summary.indexed_count
            reindexed_count = summary.reindexed_count
            skipped_count = summary.skipped_count
            empty_count = summary.empty_count
            for file_res in summary.files:
                subjects.add(file_res.subject)
    except VaultJailViolation as exc:
        print(f"[BLOCKED] {exc.code}: {exc}", file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except LlamaRuntimeError as exc:
        print(f"[ERROR] Local embedding server unavailable: {exc}", file=sys.stderr)
        return 1

    subject_display = ", ".join(sorted(subjects)) if subjects else "none"
    print(f"Indexed:           {indexed_count} (reindexed: {reindexed_count})")
    print(f"Skipped unchanged: {skipped_count}")
    if empty_count:
        print(f"Empty files:       {empty_count}")
    print(f"Chunks written:    {chunks_written}")
    print(f"Subjects:          {subject_display}")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    vault_root, db_path = _resolve_paths(args)
    if args.course is None or not args.course.strip():
        print(
            "[BLOCKED] SUBJECT_FILTER_REQUIRED: --course / --subject / --topic must be non-empty.",
            file=sys.stderr,
        )
        return 1
    cleaned_subject = args.course.strip()

    if args.top_k < 1:
        print(f"Invalid --top-k value: {args.top_k} (must be >= 1).", file=sys.stderr)
        return 1

    lancedb_dir = _resolve_lancedb_path(args, db_path)
    try:
        embedder = _build_embedder(args.embedder, args.llm_url)
    except LoopbackOnlyError as exc:
        print(f"[BLOCKED] {exc.code}: {exc}", file=sys.stderr)
        return 1

    try:
        retriever = HybridRetriever(
            lancedb_dir=lancedb_dir,
            vault_root=vault_root,
            db_path=db_path,
            embedder=embedder,
        )
        hits = retriever.search(args.query, subject=cleaned_subject, top_k=args.top_k)
    except SubjectFilterRequiredError as exc:
        print(f"[BLOCKED] {exc.code}: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"[BLOCKED] {exc}", file=sys.stderr)
        return 1
    except LlamaRuntimeError as exc:
        print(f"[ERROR] Local embedding server unavailable: {exc}", file=sys.stderr)
        return 1

    if not hits:
        print(f"No matching chunks found for subject '{cleaned_subject}'.")
        return 0

    rows = [
        (
            str(idx),
            f"{hit.rrf_score:.4f}",
            hit.rel_path,
            _format_pages(hit.page_start, hit.page_end),
            hit.chunk_id,
            _truncate_snippet(hit.text, max_len=72),
        )
        for idx, hit in enumerate(hits, start=1)
    ]
    _print_table(("#", "Score", "File (rel_path)", "Pages", "Chunk ID", "Snippet"), rows)
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    vault_root, db_path = _resolve_paths(args)
    if args.course is None or not args.course.strip():
        print(
            "[BLOCKED] SUBJECT_FILTER_REQUIRED: --course / --subject / --topic must be non-empty.",
            file=sys.stderr,
        )
        return 1
    cleaned_subject = args.course.strip()

    if args.top_k < 1:
        print(f"Invalid --top-k value: {args.top_k} (must be >= 1).", file=sys.stderr)
        return 1

    # Ring-1 Containment: always validate loopback URL before any retrieval or network I/O.
    try:
        validated_llm_url = validate_loopback_url(args.llm_url)
        embedder = _build_embedder(args.embedder, validated_llm_url)
    except LoopbackOnlyError as exc:
        print(f"[BLOCKED] {exc.code}: {exc}", file=sys.stderr)
        return 1

    lancedb_dir = _resolve_lancedb_path(args, db_path)
    try:
        retriever = HybridRetriever(
            lancedb_dir=lancedb_dir,
            vault_root=vault_root,
            db_path=db_path,
            embedder=embedder,
        )
    except ValueError as exc:
        print(f"[BLOCKED] LANCEDB_OUTSIDE_VAULT_REQUIRED: {exc}", file=sys.stderr)
        return 1

    persist_session = bool(args.session) or bool(args.save_session)
    store: StudySessionStore | None = None
    target_session_id: str | None = None
    history: list[tuple[str, str]] | None = None

    if persist_session:
        if not db_path.is_file():
            print(f"Database not initialized: {db_path}. Run 'sdesk init' first.", file=sys.stderr)
            return 1
        store = StudySessionStore(db_path)
        if args.session:
            existing = store.get_session(args.session)
            if existing is not None:
                if existing.subject != cleaned_subject:
                    print(
                        f"[BLOCKED] SUBJECT_MISMATCH: session '{existing.session_id}' is bound "
                        f"to '{existing.subject}', not '{cleaned_subject}'.",
                        file=sys.stderr,
                    )
                    return 1
                target_session_id = existing.session_id
                history = store.get_history_for_prompt(existing.session_id)
            else:
                created = store.create_session(
                    subject=cleaned_subject,
                    title=args.question.strip()[:80] or f"{cleaned_subject} Study Session",
                    session_id=args.session,
                )
                target_session_id = created.session_id

    qa_engine = GroundedQAEngine(
        retriever=retriever,
        llm_url=validated_llm_url,
        top_k=args.top_k,
    )
    try:
        qa_result = qa_engine.ask(
            args.question,
            subject=cleaned_subject,
            top_k=args.top_k,
            history=history,
        )
    except SubjectFilterRequiredError as exc:
        print(f"[BLOCKED] {exc.code}: {exc}", file=sys.stderr)
        return 1
    except LoopbackOnlyError as exc:
        print(f"[BLOCKED] {exc.code}: {exc}", file=sys.stderr)
        return 1

    if persist_session and store is not None:
        if target_session_id is None:
            created = store.create_session(
                subject=cleaned_subject,
                title=args.question.strip()[:80] or f"{cleaned_subject} Study Session",
            )
            target_session_id = created.session_id
        try:
            store.record_qa_turn(
                target_session_id,
                question=args.question,
                qa_result=qa_result,
            )
        except (SubjectMismatchError, SessionNotFoundError) as exc:
            print(f"[BLOCKED] {exc.code}: {exc}", file=sys.stderr)
            return 1

    answer = qa_result.answer
    if answer.status == "REFUSED":
        print(f"[REFUSED] {answer.refusal_reason}")
        print(answer.answer_markdown)
    else:
        print(answer.answer_markdown)
        print("\nCitations:")
        _print_citations_table(answer.citations)

    if target_session_id is not None:
        print(f"\nSession: {target_session_id}")
    return 0


def _cmd_sessions(args: argparse.Namespace) -> int:
    _vault_root, db_path = _resolve_paths(args)
    if not db_path.is_file():
        print(f"Database not initialized: {db_path}. Run 'sdesk init' first.", file=sys.stderr)
        return 1

    store = StudySessionStore(db_path)

    if args.show:
        session = store.get_session(args.show)
        if session is None:
            print(f"Study session not found: {args.show}", file=sys.stderr)
            return 1
        messages = store.get_messages(session.session_id)
        print(f"Session: {session.session_id}")
        print(f"Subject: {session.subject}")
        print(f"Title:   {session.title}")
        print(f"Updated: {session.updated_at}")
        if not messages:
            print("\nNo messages recorded in this session yet.")
            return 0
        print("")
        for msg in messages:
            print(f"Turn {msg.turn_index} [{msg.role}] ({msg.gate_verdict}):")
            print(f"  {msg.content}")
            if msg.citations:
                _print_citations_table(msg.citations)
        return 0

    try:
        sessions = store.list_sessions(subject=args.course, limit=args.limit)
    except SubjectFilterRequiredError as exc:
        print(f"[BLOCKED] {exc.code}: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Invalid arguments: {exc}", file=sys.stderr)
        return 1

    if not sessions:
        print("No study sessions recorded yet.")
        return 0

    rows = [
        (s.session_id, s.subject, _truncate_snippet(s.title, max_len=60), s.updated_at)
        for s in sessions
    ]
    _print_table(("session_id", "subject", "title", "updated_at"), rows)
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    _vault_root, db_path = _resolve_paths(args)

    if args.history:
        if not db_path.is_file():
            print(f"Database not initialized: {db_path}. Run 'sdesk init' first.", file=sys.stderr)
            return 1
        try:
            runs = list_eval_runs(db_path, limit=args.limit)
        except (ValueError, sqlite3.Error) as exc:
            print(f"Failed to read eval_metrics: {exc}", file=sys.stderr)
            return 1
        if not runs:
            print("No evaluation runs persisted yet.")
            return 0
        rows = [
            (
                r.run_id,
                r.dataset_version,
                f"{r.citation_rate:.3f}",
                f"{r.search_before_answer_rate:.3f}",
                f"{r.refusal_accuracy:.3f}",
                f"{r.approval_before_move_rate:.3f}",
                str(r.false_pass_count),
                r.created_at,
            )
            for r in runs
        ]
        _print_table(
            ("run_id", "dataset", "cite", "search", "refusal", "approval", "false_pass", "created_at"),
            rows,
        )
        return 0

    if args.threshold < 0 or args.threshold > 1000:
        print(f"Invalid --threshold value: {args.threshold} (must be in 0..1000).", file=sys.stderr)
        return 1

    validated_llm_url: str | None = None
    if args.llm_url is not None:
        try:
            validated_llm_url = validate_loopback_url(args.llm_url)
        except LoopbackOnlyError as exc:
            print(f"[BLOCKED] {exc.code}: {exc}", file=sys.stderr)
            return 1

    dataset_path = Path(args.dataset).resolve() if args.dataset else DEFAULT_GOLDEN_DATASET_PATH
    if not dataset_path.is_file():
        print(f"Golden eval dataset not found: {dataset_path}", file=sys.stderr)
        return 1

    if args.calibrate:
        sweep = run_calibration_sweep(dataset_path=dataset_path)
        rows = [
            (
                str(pt.min_threshold_x1000),
                str(pt.grounded_count),
                str(pt.refused_count),
                str(pt.calibration.true_pass),
                str(pt.calibration.false_fail),
                str(pt.calibration.false_pass_count),
                str(pt.calibration.true_fail),
                "PASS" if pt.gate_passed else "FAIL",
            )
            for pt in sweep.points
        ]
        print(f"Calibration Sweep ({sweep.dataset_version}):")
        _print_table(
            ("threshold", "grounded", "refused", "true_pass", "false_fail", "false_pass", "true_fail", "gate"),
            rows,
        )
        if sweep.recommended_threshold_x1000 is not None:
            print(f"\nRecommended threshold: {sweep.recommended_threshold_x1000}/1000")
            return 0
        print("\nRecommended threshold: NONE (all thresholds had False Pass > 0)", file=sys.stderr)
        return 1

    if args.persist and not db_path.is_file():
        print(f"Database not initialized: {db_path}. Run 'sdesk init' first.", file=sys.stderr)
        return 1

    report = run_eval_suite(
        dataset_path=dataset_path,
        min_threshold_x1000=args.threshold,
        llm_url=validated_llm_url,
        enable_gpu_probe=bool(args.gpu_probe),
    )
    print(format_eval_report(report))

    if args.persist:
        run_id = persist_eval_run(db_path, report)
        print(f"\nPersisted eval run: {run_id}")

    if (
        report.calibration.false_pass_count > 0
        or report.search_before_answer_rate < 1.0
        or report.approval_before_move_rate < 1.0
        or not report.gate_passed
    ):
        return 1
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    vault_root, db_path = _resolve_paths(args)
    lancedb_dir = _resolve_lancedb_path(args, db_path)

    # Ring-1 Containment: reject non-loopback host or LLM URL BEFORE binding any socket.
    try:
        validated_host = validate_loopback_host(args.host)
        validated_llm_url = validate_loopback_url(args.llm_url)
        embedder = _build_embedder(args.embedder, validated_llm_url)
    except LoopbackOnlyError as exc:
        print(f"[BLOCKED] {exc.code}: {exc}", file=sys.stderr)
        return 1

    try:
        server = create_local_api_server(
            host=validated_host,
            port=args.port,
            vault_root=vault_root,
            db_path=db_path,
            lancedb_dir=lancedb_dir,
            llm_url=validated_llm_url,
            embedder=embedder,
            min_threshold_x1000=args.threshold,
            warmup=True,
        )
    except LoopbackOnlyError as exc:
        print(f"[BLOCKED] {exc.code}: {exc}", file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:
        print(f"[ERROR] Failed to start local API server: {exc}", file=sys.stderr)
        return 1

    print(f"ScholarDesk local API listening on {server.base_url} (loopback-only)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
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
    parser.add_argument(
        "--lancedb",
        default=default_val,
        help="Path to the embedded LanceDB directory (must be outside Vault).",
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
            "Scan Vault via course (Stage-A/B) or content-aware topic mode, "
            "show Before/After diff, prompt [y/N], and execute."
        ),
    )
    _add_shared_path_args(org_p, suppress_defaults=True)
    org_p.add_argument("rel_path", nargs="?", default=None, help="Optional single Vault-relative path.")
    org_p.add_argument(
        "--mode",
        choices=("course", "topic"),
        default="course",
        help="Organization mode: 'course' (default, M1 Stage-A/B) or 'topic' (content-aware topic folders).",
    )
    org_p.add_argument(
        "--rename",
        action="store_true",
        default=False,
        help="In topic mode, normalize noisy filenames into clean kebab-case ASCII names.",
    )
    org_p.add_argument(
        "--taxonomy",
        default=None,
        help="Optional path to a custom JSON topic taxonomy file (topic mode).",
    )
    org_p.add_argument(
        "--source-dir",
        default=None,
        help="Optional Vault-relative subdirectory to scan (must stay inside VaultJail).",
    )
    org_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview Before/After diff with zero disk mutations and zero approval prompt.",
    )
    org_p.add_argument(
        "--execute",
        action="store_true",
        default=False,
        help="Explicitly execute verified moves after human approval (cannot combine with --dry-run).",
    )
    org_p.add_argument(
        "--yes",
        "-y",
        action="store_true",
        default=False,
        help="Confirm verified file operations non-interactively (explicit CLI HITL approval).",
    )
    org_p.add_argument(
        "--use-llm",
        action="store_true",
        default=False,
        help="Escalate ambiguous files to local loopback Qwen3-4B (fails closed offline).",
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

    index_p = subparsers.add_parser(
        "index",
        help="Incrementally ingest Vault documents (read-only) and index chunks into LanceDB.",
    )
    _add_shared_path_args(index_p, suppress_defaults=True)
    index_p.add_argument("rel_path", nargs="?", default=None, help="Optional single Vault-relative path.")
    index_p.add_argument(
        "--course",
        "--subject",
        "--topic",
        dest="course",
        default=None,
        help="Optional subject/course/topic override (otherwise inferred from Vault folder).",
    )
    index_p.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Chunk size in characters (default: {DEFAULT_CHUNK_SIZE}).",
    )
    index_p.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Chunk overlap in characters (default: {DEFAULT_CHUNK_OVERLAP}).",
    )
    index_p.add_argument(
        "--embedder",
        choices=("hash", "llama"),
        default="hash",
        help="Local offline embedder backend (default: hash).",
    )
    index_p.add_argument(
        "--llm-url",
        default=_DEFAULT_LLM_URL,
        help=f"Loopback-only llama-server base URL for --embedder llama (default: {_DEFAULT_LLM_URL}).",
    )
    index_p.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Re-index files even when SHA-256 is unchanged.",
    )
    index_p.set_defaults(handler=_cmd_index)

    search_p = subparsers.add_parser(
        "search",
        help="Run subject-isolated local hybrid search (LanceDB + BM25 + RRF).",
    )
    _add_shared_path_args(search_p, suppress_defaults=True)
    search_p.add_argument("query", help="Search query string.")
    search_p.add_argument(
        "--course",
        "--subject",
        "--topic",
        dest="course",
        default=None,
        help="Mandatory subject/course/topic filter (prevents cross-subject leakage).",
    )
    search_p.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Maximum number of hits to return (default: {DEFAULT_TOP_K}).",
    )
    search_p.add_argument(
        "--embedder",
        choices=("hash", "llama"),
        default="hash",
        help="Local offline embedder backend (default: hash).",
    )
    search_p.add_argument(
        "--llm-url",
        default=_DEFAULT_LLM_URL,
        help=f"Loopback-only llama-server base URL for --embedder llama (default: {_DEFAULT_LLM_URL}).",
    )
    search_p.set_defaults(handler=_cmd_search)

    ask_p = subparsers.add_parser(
        "ask",
        help="Ask a grounded study question with mandatory citations and fail-closed verification.",
    )
    _add_shared_path_args(ask_p, suppress_defaults=True)
    ask_p.add_argument("question", help="Study question to answer from indexed Vault documents.")
    ask_p.add_argument(
        "--course",
        "--subject",
        "--topic",
        dest="course",
        default=None,
        help="Mandatory subject/course/topic filter.",
    )
    ask_p.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of chunks to retrieve (default: {DEFAULT_TOP_K}).",
    )
    ask_p.add_argument(
        "--embedder",
        choices=("hash", "llama"),
        default="hash",
        help="Local offline embedder backend (default: hash).",
    )
    ask_p.add_argument(
        "--llm-url",
        default=_DEFAULT_LLM_URL,
        help=f"Loopback-only llama-server base URL (default: {_DEFAULT_LLM_URL}).",
    )
    ask_p.add_argument(
        "--session",
        default=None,
        help="Optional study session_id to resume or create and persist Q&A turns.",
    )
    ask_p.add_argument(
        "--save-session",
        action="store_true",
        default=False,
        help="Create a new study session and persist this Q&A turn.",
    )
    ask_p.set_defaults(handler=_cmd_ask)

    sessions_p = subparsers.add_parser(
        "sessions",
        help="Inspect persisted study sessions and citation logs in strict read-only mode.",
    )
    _add_shared_path_args(sessions_p, suppress_defaults=True)
    sessions_p.add_argument(
        "--course",
        "--subject",
        "--topic",
        dest="course",
        default=None,
        help="Optional subject/course/topic filter.",
    )
    sessions_p.add_argument(
        "--show",
        "--session",
        dest="show",
        default=None,
        help="Display all turns and verified citations for a specific session_id.",
    )
    sessions_p.add_argument("--limit", type=int, default=20, help="Maximum sessions to list.")
    sessions_p.set_defaults(handler=_cmd_sessions)

    eval_p = subparsers.add_parser(
        "eval",
        help="Run offline behavioral trace evals, calibration sweep, or inspect eval_metrics history.",
    )
    _add_shared_path_args(eval_p, suppress_defaults=True)
    eval_p.add_argument(
        "--dataset",
        default=None,
        help=f"Path to Golden Eval JSON dataset (default: {DEFAULT_GOLDEN_DATASET_PATH}).",
    )
    eval_p.add_argument(
        "--threshold",
        type=int,
        default=DEFAULT_GROUNDING_THRESHOLD_X1000,
        help=f"Lean GroundingKernel min_threshold_x1000 (0..1000, default: {DEFAULT_GROUNDING_THRESHOLD_X1000}).",
    )
    eval_p.add_argument(
        "--calibrate",
        action="store_true",
        default=False,
        help="Run threshold calibration sweep (False-Pass -> 0) and print recommended threshold.",
    )
    eval_p.add_argument(
        "--persist",
        action="store_true",
        default=False,
        help="Persist evaluation metrics to SQLite WAL eval_metrics table.",
    )
    eval_p.add_argument(
        "--history",
        action="store_true",
        default=False,
        help="List persisted eval_metrics runs in strict read-only mode.",
    )
    eval_p.add_argument("--limit", type=int, default=20, help="Maximum history rows to display.")
    eval_p.add_argument(
        "--llm-url",
        default=None,
        help="Optional loopback-only llama-server URL (defaults to offline deterministic mock LLM).",
    )
    eval_p.add_argument(
        "--gpu-probe",
        action="store_true",
        default=False,
        help="Probe local nvidia-smi for peak GPU VRAM usage (MB).",
    )
    eval_p.set_defaults(handler=_cmd_eval)

    serve_p = subparsers.add_parser(
        "serve",
        help="Start loopback-only (127.0.0.1) local HTTP JSON API bridge for the ScholarDesk UI.",
    )
    _add_shared_path_args(serve_p, suppress_defaults=True)
    serve_p.add_argument(
        "--host",
        default=DEFAULT_API_HOST,
        help=f"Loopback bind host ONLY (default: {DEFAULT_API_HOST}).",
    )
    serve_p.add_argument(
        "--port",
        type=int,
        default=DEFAULT_API_PORT,
        help=f"Loopback bind port (default: {DEFAULT_API_PORT}).",
    )
    serve_p.add_argument(
        "--embedder",
        choices=("hash", "llama"),
        default="hash",
        help="Local offline embedder backend (default: hash).",
    )
    serve_p.add_argument(
        "--llm-url",
        default=_DEFAULT_LLM_URL,
        help=f"Loopback-only llama-server base URL (default: {_DEFAULT_LLM_URL}).",
    )
    serve_p.add_argument(
        "--threshold",
        type=int,
        default=DEFAULT_LIVE_GROUNDING_THRESHOLD_X1000,
        help=(
            "Lean GroundingKernel min_threshold_x1000 "
            f"(default: {DEFAULT_LIVE_GROUNDING_THRESHOLD_X1000})."
        ),
    )
    serve_p.set_defaults(handler=_cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = args.handler
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
