"""Loopback-only (`127.0.0.1`) local HTTP JSON API bridge for ScholarDesk.

Binding contracts:
- docs/ARCHITECTURE.md Sections 1.2, 3, 6, 7 (thin UI bridge, zero direct FS/DB mutation from UI)
- docs/SCHEMAS.md Sections 1-2 (strict `connect_ro` for read endpoints, WAL for writes)
- docs/HARNESS_AND_EVALS.md Section 1 (Ring-1 Containment, Ring-4 HITL permissions)
- plans/milestone-3-plan.md Slice 19
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import re
import shutil
import socket
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import Field, ValidationError, field_validator

from scholardesk.agentic_rag import bound_conversation_history
from scholardesk.chat_store import (
    DEFAULT_CHAT_TITLE,
    DEFAULT_MEMORY_MAX_CHARS,
    DEFAULT_MEMORY_MAX_TURNS,
    ChatSessionStore,
)
from scholardesk.db import (
    SEMANTIC_CACHE_SIMILARITY_THRESHOLD,
    connect_ro,
    cosine_similarity,
    get_qa_response_cache_entry,
    get_vault_documents_fingerprint,
    lookup_semantic_cache_entry,
    put_qa_response_cache_entry,
    put_semantic_cache_entry,
)
from scholardesk.eval_runner import list_eval_runs
from scholardesk.file_ops import FileOpsEngine
from scholardesk.ingestion import (
    UNREADABLE_DOCUMENT_ERRORS,
    VaultIngestor,
    extract_single_page,
    format_unreadable_file_reason,
)
from scholardesk.llm_runtime import (
    DEFAULT_HOST as DEFAULT_LLM_HOST,
)
from scholardesk.llm_runtime import (
    DEFAULT_PORT as DEFAULT_LLM_PORT,
)
from scholardesk.llm_runtime import (
    DEFAULT_STREAM_IDLE_TIMEOUT_SECONDS,
    LlamaRuntimeError,
    LoopbackOnlyError,
    validate_loopback_host,
    validate_loopback_url,
)
from scholardesk.model_catalog import build_model_catalog, default_user_models_dir
from scholardesk.qa_engine import (
    DEFAULT_TOP_K,
    HIGH_CONFIDENCE_GROUNDED_THRESHOLD,
    LOCAL_UNVERIFIED_WARNING_VI,
    WEB_EXTERNAL_WARNING_VI,
    GroundedQAEngine,
    GroundingGate,
    _build_refusal_answer,
    _canonicalize_inline_citations,
    _check_hybrid_vault_relevance,
    analyze_missing_aspects,
    generate_local_unverified_supplement,
    is_high_confidence_grounded,
    stream_grounded_vault_answer,
    stream_local_unverified_supplement,
    stream_web_sources_locally,
    summarize_web_sources_locally,
)
from scholardesk.query_normalizer import normalize_query
from scholardesk.rag_schemas import (
    MAX_HISTORY_TURNS,
    Citation,
    ConversationTurn,
    GroundedAnswer,
    LocalSupplementRequest,
    LocalSupplementResponse,
    QAMode,
    QAResponse,
    QATrace,
    RetrievalHit,
    SaveInboxNoteRequest,
    SaveInboxNoteResponse,
    WebPreviewRequest,
    WebSupplementRequest,
    WebSupplementResponse,
)
from scholardesk.reranker import (
    DEFAULT_EARLY_REFUSAL_THRESHOLD,
    DEFAULT_LIVE_GROUNDING_THRESHOLD_X1000,
    LeanGroundingVerifier,
    Reranker,
    build_best_available_reranker,
)
from scholardesk.retrieval import (
    ALL_VAULT_SUBJECT,
    DeterministicHashEmbedder,
    Embedder,
    HybridRetriever,
    SubjectFilterRequiredError,
)
from scholardesk.schemas import (
    DocType,
    ExecuteVerifiedMoveInput,
    FileSafetyVerdict,
    MoveDiff,
    MoveDiffPreview,
    SafeOpType,
    StrictSchema,
)
from scholardesk.sessions import SessionNotFoundError, StudySessionStore, SubjectMismatchError
from scholardesk.topic_classifier import (
    DEFAULT_MAX_FILENAME_LENGTH,
    build_organized_rel_path,
    classify_files_batch,
)
from scholardesk.topic_taxonomy import (
    TAXONOMY_VERSION,
    UNIVERSAL_TOPIC_DEFINITIONS,
    export_grouped_taxonomy,
    get_topic_label,
)
from scholardesk.vault import (
    SUPPORTED_STUDY_EXTENSIONS,
    DirectoryScanResult,
    ScannedFileEntry,
    VaultJail,
    VaultJailViolation,
    compute_sha256,
    scan_directory_fast,
)
from scholardesk.web_fetch import (
    MAX_WEB_FETCHES_PER_SESSION,
    WebFetchClient,
    WebFetchError,
    WebOfflineError,
)

logger = logging.getLogger(__name__)

DEFAULT_API_HOST = "127.0.0.1"
DEFAULT_API_PORT = 8765
DEFAULT_LLM_URL = f"http://{DEFAULT_LLM_HOST}:{DEFAULT_LLM_PORT}"
MAX_REQUEST_BODY_BYTES = 1024 * 1024  # 1 MiB hard ceiling
LLM_HEALTH_PROBE_TIMEOUT_SECONDS = 0.35
LLM_HEALTH_IDLE_CACHE_TTL_SECONDS = 5.0
LLM_HEALTH_BUSY_CACHE_TTL_SECONDS = 15.0
ALLOWED_CORS_ORIGINS: frozenset[str] = frozenset(
    {
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "tauri://localhost",
        "http://tauri.localhost",
        "https://tauri.localhost",
    }
)
_SAFE_NOTE_SLUG_RE = re.compile(r"[^0-9A-Za-zÀ-ỹ_-]+")


class SearchRequest(StrictSchema):
    """Strict JSON request schema for `POST /search`."""

    query: str = Field(min_length=1)
    subject: str | None = None
    topic: str | None = None
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=50)
    doc_type: DocType | None = None


class AskRequest(StrictSchema):
    """Strict JSON request schema for `POST /ask` and `POST /ask/jobs`."""

    question: str = Field(min_length=1)
    subject: str | None = None
    topic: str | None = None
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=50)
    llm_url: str | None = None
    session_id: str | None = None
    save_session: bool = False
    min_threshold_x1000: int | None = Field(default=None, ge=0, le=1000)
    agentic: bool = True
    mode: QAMode = "strict"
    history: list[ConversationTurn] = Field(default_factory=list, max_length=MAX_HISTORY_TURNS)
    async_mode: bool = False
    auto_supplement: bool = True
    use_cache: bool = True


class CreateChatSessionRequest(StrictSchema):
    """Strict JSON request schema for `POST /chat/sessions`."""

    title: str | None = Field(default=None, max_length=120)
    subject: str | None = Field(default=None, max_length=64)


class RenameChatSessionRequest(StrictSchema):
    """Strict JSON request schema for `PATCH /chat/sessions/{id}`."""

    title: str = Field(min_length=1, max_length=120)


class _AskJobCancelled(RuntimeError):
    """Internal cooperative cancellation signal for async Q&A jobs."""


class IndexRequest(StrictSchema):
    """Strict JSON request schema for `POST /index` (incremental Vault indexing)."""

    rel_path: str | None = None
    subject: str | None = None
    force: bool = False
    async_mode: bool = True


class TriageApproveRequest(StrictSchema):
    """Strict JSON request schema for `POST /triage/approve` (Ring-4 single-use token issuance)."""

    src_rel_path: str = Field(min_length=1)
    dst_rel_path: str = Field(min_length=1)
    file_sha256: str | None = None
    op_type: SafeOpType = "move"
    human_confirmed: bool = False
    inbox_dir: str | None = None
    external_source_rel_path: str | None = None

    @field_validator("file_sha256")
    @classmethod
    def _validate_optional_sha256(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if not re.fullmatch(r"[0-9a-f]{64}", cleaned):
            raise ValueError("file_sha256 must be a 64-character lowercase hex SHA-256 digest.")
        return cleaned


class TriageUndoRequest(StrictSchema):
    """Strict JSON request schema for `POST /triage/undo` (transactional rollback)."""

    op_id: str | None = None


class TriagePreviewRequest(StrictSchema):
    """Strict JSON request schema for `POST /triage/preview` (read-only diff + Lean verdict)."""

    mode: Literal["direct", "course", "topic"] = "direct"
    scope: Literal["inbox", "vault", "dir"] | None = None
    src_rel_path: str | None = None
    dst_rel_path: str | None = None
    file_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    op_type: SafeOpType = "move"
    rename: bool = False
    source_dir: str | None = None
    inbox_dir: str | None = None
    use_llm: bool = False
    llm_url: str | None = None
    taxonomy: dict[str, dict[str, float] | list[str]] | None = None
    max_files: int = Field(default=200, ge=1, le=5000)
    async_mode: bool = True


@dataclass(frozen=True)
class _TriageTopicPlan:
    """Validated read-only execution plan prepared before launching sync/async Dry-Run preview."""

    kind: Literal["external_inbox", "vault_dir", "vault_root", "single_file", "empty"]
    validated_llm_url: str | None
    target_dir: Path | None = None
    single_file_rel: str | None = None
    inbox_dir_label: str | None = None


class TriageExecuteRequest(StrictSchema):
    """Strict JSON request schema for `POST /triage/execute` (Ring-4 HITL move execution)."""

    approval_token: str = ""
    src_rel_path: str = Field(min_length=1)
    dst_rel_path: str = Field(min_length=1)
    file_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    human_approved: bool = False
    op_type: SafeOpType = "move"
    mode: Literal["direct", "course", "topic"] = "direct"
    rename: bool = False
    inbox_dir: str | None = None


class _RerankingRetrieverAdapter:
    """Adapter pairing `HybridRetriever` with a local `Reranker` for `GroundedQAEngine`."""

    def __init__(self, retriever: HybridRetriever, reranker: Reranker) -> None:
        self._retriever = retriever
        self._reranker = reranker

    def search(
        self,
        query: str,
        *,
        subject: str,
        top_k: int = DEFAULT_TOP_K,
        search_keywords: Sequence[str] | None = None,
    ) -> list[RetrievalHit]:
        return self._retriever.search(
            query,
            subject=subject,
            top_k=top_k,
            search_keywords=search_keywords,
            reranker=self._reranker,
        )


def _format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err.get("loc", ()))
        msg = str(err.get("msg", "invalid value"))
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts) or "Invalid request payload."


def _check_db_readable(db_path: Path) -> bool:
    if not db_path.is_file():
        return False
    try:
        conn = connect_ro(db_path)
        try:
            conn.execute("SELECT 1").fetchone()
            return True
        finally:
            conn.close()
    except (OSError, sqlite3.Error):
        return False


def _probe_llm_ready(llm_url: str, timeout_seconds: float = LLM_HEALTH_PROBE_TIMEOUT_SECONDS) -> bool:
    """Fast loopback-only probe of local `llama-server /health`; never raises."""
    try:
        validated = validate_loopback_url(llm_url).rstrip("/")
        req = urllib.request.Request(f"{validated}/health", method="GET")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout_seconds) as resp:
            status = getattr(resp, "status", 200)
            return int(status) == 200
    except Exception:
        return False


def _lookup_latest_committed_op_id(db_path: Path) -> str | None:
    """Return the latest COMMITTED non-rollback op_id strictly via read-only SQLite."""
    if not db_path.is_file():
        return None
    conn = connect_ro(db_path)
    try:
        row = conn.execute(
            """
            SELECT op_id
            FROM file_ops_log
            WHERE status = 'COMMITTED' AND op_type != 'rollback'
            ORDER BY rowid DESC
            LIMIT 1
            """
        ).fetchone()
        return str(row["op_id"]) if row is not None else None
    except sqlite3.Error:
        return None
    finally:
        conn.close()


def _resolve_subject_or_topic(
    subject: str | None,
    topic: str | None,
) -> tuple[str | None, tuple[int, str, str] | None]:
    """Resolve optional `subject`/`topic`, defaulting empty/omitted/`all` to All-Vault mode."""
    cleaned_subject = subject.strip() if subject is not None else ""
    cleaned_topic = topic.strip() if topic is not None else ""
    if cleaned_subject and cleaned_topic and cleaned_subject != cleaned_topic:
        return None, (
            400,
            "INVALID_REQUEST",
            "Conflicting 'subject' and 'topic' values provided.",
        )
    resolved = cleaned_subject or cleaned_topic
    if not resolved or resolved.casefold() == ALL_VAULT_SUBJECT:
        return ALL_VAULT_SUBJECT, None
    return resolved, None


def _scan_api_vault_files_with_stats(
    vault: VaultJail,
    *,
    source_dir: Path | None = None,
) -> DirectoryScanResult:
    """Fast `os.scandir` walk with directory pruning for Vault or sub-directory triage."""
    scan_root = vault.vault_root if source_dir is None else Path(source_dir).resolve(strict=False)
    if not scan_root.is_dir():
        return DirectoryScanResult(files=[], pruned_dirs_count=0, ignored_unsupported_count=0)

    rel_prefix = ""
    exclude_top = frozenset({"_archive"})
    if scan_root != vault.vault_root:
        try:
            rel_prefix = vault.to_rel_path(scan_root)
        except VaultJailViolation:
            return DirectoryScanResult(files=[], pruned_dirs_count=0, ignored_unsupported_count=0)
        exclude_top = frozenset()

    return scan_directory_fast(
        scan_root,
        allowed_extensions=SUPPORTED_STUDY_EXTENSIONS,
        exclude_top_dirs=exclude_top,
        rel_prefix=rel_prefix,
    )


def _scan_api_vault_files(vault: VaultJail, *, source_dir: Path | None = None) -> list[str]:
    """Return sorted POSIX vault-relative paths for supported study files inside Vault (excluding _archive)."""
    return [entry.rel_path for entry in _scan_api_vault_files_with_stats(vault, source_dir=source_dir).files]


def _deduplicate_api_topic_target(
    vault: VaultJail,
    *,
    topic_slug: str,
    filename: str,
    source_rel_path: str,
    reserved_targets: set[str],
    max_filename_length: int = DEFAULT_MAX_FILENAME_LENGTH,
    nested_organized: bool = True,
) -> tuple[str, str]:
    """Deterministically append -2, -3, ... when a target collides on disk or within a batch."""

    def _build_rel(name: str) -> str:
        return build_organized_rel_path(topic_slug, name) if nested_organized else f"{topic_slug}/{name}"

    candidate_filename = filename
    candidate_rel = _build_rel(candidate_filename)

    def _has_collision(rel_path: str) -> bool:
        if rel_path.lower() in reserved_targets:
            return True
        if rel_path.lower() == source_rel_path.lower():
            return False
        return vault.resolve_path(rel_path).exists()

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
            candidate_rel = _build_rel(candidate_filename)
            if not _has_collision(candidate_rel):
                break
            counter += 1

    vault.resolve_path(candidate_rel)
    reserved_targets.add(candidate_rel.lower())
    return candidate_filename, candidate_rel


def _parse_positive_int_query(params: dict[str, list[str]], key: str, default: int) -> int:
    raw_values = params.get(key)
    if not raw_values:
        return default
    raw = raw_values[0].strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"Query parameter '{key}' must be a positive integer.") from exc
    if value < 1 or value > 200:
        raise ValueError(f"Query parameter '{key}' must be between 1 and 200.")
    return value


def _count_db_documents(db_path: Path) -> int:
    """Return indexed document count strictly via read-only SQLite connection."""
    if not db_path.is_file():
        return 0
    try:
        conn = connect_ro(db_path)
        try:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM documents WHERE is_archived = 0").fetchone()
            return int(row["cnt"]) if row is not None else 0
        finally:
            conn.close()
    except (OSError, sqlite3.Error):
        return 0


def _resolve_non_colliding_inbox_note_path(inbox_dir: Path, raw_title: str) -> tuple[Path, str]:
    """Generate a collision-free .md filename inside inbox_dir without ever overwriting."""
    cleaned = _SAFE_NOTE_SLUG_RE.sub("-", raw_title.strip()).strip("-_")
    if not cleaned:
        cleaned = "web-note"
    stem = cleaned[:64].rstrip("-_") or "web-note"
    candidate_name = f"{stem}.md"
    candidate_path = inbox_dir / candidate_name
    if not candidate_path.exists():
        return candidate_path, candidate_name
    counter = 2
    while True:
        candidate_name = f"{stem}-{counter}.md"
        candidate_path = inbox_dir / candidate_name
        if not candidate_path.exists():
            return candidate_path, candidate_name
        counter += 1


def _scan_external_inbox_files_with_stats(inbox_dir: Path) -> DirectoryScanResult:
    """Fast `os.scandir` recursive walk with directory pruning inside a custom external inbox directory."""
    return scan_directory_fast(
        inbox_dir,
        allowed_extensions=SUPPORTED_STUDY_EXTENSIONS,
    )


def _scan_external_inbox_files(inbox_dir: Path) -> list[Path]:
    """Return sorted regular non-hidden study files inside an external custom inbox directory."""
    return [entry.abs_path for entry in _scan_external_inbox_files_with_stats(inbox_dir).files]


def _extract_effective_assistant_text(payload: dict[str, Any]) -> str:
    """Extract the primary user-visible assistant answer text for persistent chat memory."""
    answer = payload.get("answer")
    answer_md = str(answer.get("answer_markdown", "")).strip() if isinstance(answer, dict) else ""
    status = str(answer.get("status", "")) if isinstance(answer, dict) else ""
    web_supp = payload.get("web_supplement")
    web_summary = str(web_supp.get("summary", "")).strip() if isinstance(web_supp, dict) else ""
    local_supp = payload.get("local_supplement")
    local_text = str(local_supp.get("text", "")).strip() if isinstance(local_supp, dict) else ""

    if status == "GROUNDED" and answer_md:
        if web_summary:
            return f"{answer_md}\n\n{web_summary}"
        return answer_md
    if web_summary:
        return web_summary
    if local_text:
        return local_text
    return answer_md


class LocalAPIServer(ThreadingHTTPServer):
    """Loopback-only `ThreadingHTTPServer` holding validated ScholarDesk components."""

    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 32

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        *,
        vault_root: Path,
        db_path: Path,
        lancedb_dir: Path,
        llm_url: str,
        retriever: HybridRetriever,
        reranker: Reranker,
        file_ops: FileOpsEngine,
        min_threshold_x1000: int,
        kernel_path: Path | None,
        inbox_dir: Path | None = None,
        web_fetcher: WebFetchClient | None = None,
        models_dir: Path | None = None,
        active_model_path: str | None = None,
    ) -> None:
        self.address_family = socket.AF_INET6 if ":" in server_address[0] else socket.AF_INET
        self.vault_root = vault_root
        self.db_path = db_path
        self.lancedb_dir = lancedb_dir
        self.inbox_dir = (
            inbox_dir.resolve(strict=False)
            if inbox_dir is not None
            else (vault_root / "inbox").resolve(strict=False)
        )
        self.models_dir = (
            models_dir.resolve(strict=False)
            if models_dir is not None
            else None
        )
        self.active_model_path = (
            active_model_path.strip()
            if active_model_path is not None and active_model_path.strip()
            else None
        )
        self.llm_url = llm_url
        self.retriever = retriever
        self.reranker = reranker
        self.reranking_retriever = _RerankingRetrieverAdapter(retriever, reranker)
        self.file_ops = file_ops
        self.min_threshold_x1000 = min_threshold_x1000
        self.kernel_path = kernel_path
        self.web_fetcher = web_fetcher if web_fetcher is not None else WebFetchClient(enabled=True)
        self._index_lock = threading.Lock()
        self._index_state_lock = threading.Lock()
        self._index_cancel_event = threading.Event()
        self._index_thread: threading.Thread | None = None
        self._index_job: dict[str, Any] = self._make_idle_index_state()
        self._triage_lock = threading.Lock()
        self._triage_state_lock = threading.Lock()
        self._triage_cancel_event = threading.Event()
        self._triage_thread: threading.Thread | None = None
        self._triage_job: dict[str, Any] = self._make_idle_triage_state()
        self._staging_lock = threading.Lock()
        self._vault_index_epoch: int = 0
        self._qa_cache_lock = threading.Lock()
        self._qa_cache: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
        self._semantic_cache_mem: OrderedDict[
            tuple[str, str], list[tuple[str, list[float], dict[str, Any], list[dict[str, Any]]]]
        ] = OrderedDict()
        self._qa_cache_max_entries: int = 256
        self._ask_jobs_lock = threading.Lock()
        self._ask_jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._ask_cancel_events: dict[str, threading.Event] = {}
        self._ask_jobs_max_entries: int = 64
        self._cached_doc_count: int = 0
        self._cached_chunk_count: int = 0
        self._cached_llm_ready: bool = False
        self._cached_llm_checked_at: float = 0.0
        self._llm_probe_lock = threading.Lock()
        self._llm_probe_in_flight: bool = False
        self._warmup_thread: threading.Thread | None = None
        super().__init__(server_address, handler_class)

    @staticmethod
    def _make_idle_index_state() -> dict[str, Any]:
        return {
            "chunks_created": 0,
            "current_file": "",
            "elapsed_ms": 0,
            "empty_files": 0,
            "error": None,
            "ignored_unsupported_count": 0,
            "indexed_files": 0,
            "job_id": None,
            "processed_files": 0,
            "pruned_dirs_count": 0,
            "reindexed_files": 0,
            "running": False,
            "skipped_errors": [],
            "skipped_files": 0,
            "started_at": None,
            "status": "idle",
            "subjects": [],
            "total_chunks": 0,
            "total_files": 0,
        }

    def is_indexing_active(self) -> bool:
        with self._index_state_lock:
            if bool(self._index_job.get("running")):
                return True
        return self._index_lock.locked()

    def get_index_status_snapshot(self) -> dict[str, Any]:
        with self._index_state_lock:
            snap = dict(self._index_job)
            snap["skipped_errors"] = list(self._index_job.get("skipped_errors", []))
            snap["subjects"] = list(self._index_job.get("subjects", []))
            started_at = snap.pop("started_at", None)
            running = bool(snap.get("running"))
            if running and isinstance(started_at, (int, float)):
                elapsed_sec = max(0.0, time.perf_counter() - float(started_at))
                elapsed_ms = int(round(elapsed_sec * 1000.0))
            else:
                elapsed_ms = int(snap.get("elapsed_ms", 0))
                elapsed_sec = elapsed_ms / 1000.0
            processed = int(snap.get("processed_files", 0))
            files_per_sec = round(processed / max(elapsed_sec, 0.001), 2) if processed > 0 else 0.0
            snap["elapsed_ms"] = elapsed_ms
            snap["files_per_sec"] = files_per_sec
            snap["ok"] = True
            return snap

    def request_index_cancel(self) -> dict[str, Any]:
        self._index_cancel_event.set()
        with self._index_state_lock:
            running = bool(self._index_job.get("running"))
            status = str(self._index_job.get("status", "idle"))
            job_id = self._index_job.get("job_id")
        return {
            "cancelling": running,
            "job_id": job_id,
            "ok": True,
            "status": status,
        }

    def _update_index_job(self, updates: dict[str, Any]) -> None:
        with self._index_state_lock:
            self._index_job.update(updates)

    def _run_index_pipeline(self, req: IndexRequest, *, job_id: str, raise_on_error: bool) -> dict[str, Any]:
        """Execute vault/file indexing with batched LanceDB writes, live progress, and cooperative cancel."""
        t0 = time.perf_counter()
        self._index_cancel_event.clear()
        self._update_index_job(
            {
                "chunks_created": 0,
                "current_file": "",
                "elapsed_ms": 0,
                "empty_files": 0,
                "error": None,
                "ignored_unsupported_count": 0,
                "indexed_files": 0,
                "job_id": job_id,
                "processed_files": 0,
                "pruned_dirs_count": 0,
                "reindexed_files": 0,
                "running": True,
                "skipped_errors": [],
                "skipped_files": 0,
                "started_at": t0,
                "status": "running",
                "subjects": [],
                "total_chunks": self._cached_chunk_count,
                "total_files": 0,
            }
        )

        with self._index_lock:
            ingestor = VaultIngestor(
                vault_root=self.vault_root,
                db_path=self.db_path,
            )
            indexed_count = 0
            reindexed_count = 0
            skipped_count = 0
            empty_count = 0
            pruned_dirs_count = 0
            ignored_unsupported_count = 0
            chunks_written = 0
            processed_files = 0
            total_files = 0
            cancelled = False
            subjects: set[str] = set()
            skipped_errors: list[dict[str, str]] = []

            try:
                if req.rel_path is not None and req.rel_path.strip():
                    target_rel = req.rel_path.strip()
                    total_files = 1
                    self._update_index_job({"current_file": target_rel, "total_files": 1})
                    try:
                        res = ingestor.ingest_file(
                            target_rel,
                            subject=req.subject.strip() if req.subject and req.subject.strip() else None,
                            force=req.force,
                        )
                    except (VaultJailViolation, FileNotFoundError):
                        raise
                    except UNREADABLE_DOCUMENT_ERRORS as exc:
                        reason = format_unreadable_file_reason(exc)
                        logger.warning("Skipping unreadable file '%s' during POST /index: %s", target_rel, reason)
                        empty_count = 1
                        skipped_errors.append({"path": target_rel, "reason": reason})
                    else:
                        subjects.add(res.subject)
                        if res.error is not None:
                            skipped_errors.append({"path": res.rel_path, "reason": res.error})
                        if res.status == "indexed":
                            indexed_count = 1
                        elif res.status == "reindexed":
                            reindexed_count = 1
                        elif res.status == "skipped_unchanged":
                            skipped_count = 1
                        elif res.status == "empty":
                            empty_count = 1
                        if res.chunks or res.previous_sha256 is not None:
                            chunks_written += self.retriever.index_chunks(
                                res.chunks,
                                previous_sha256=res.previous_sha256,
                            )
                    processed_files = 1
                else:
                    pending_chunks: list[Any] = []
                    pending_prev_shas: list[str] = []

                    def _flush_lancedb_batch(*, force_flush: bool = False) -> None:
                        nonlocal chunks_written
                        if not pending_chunks and not pending_prev_shas:
                            return
                        if not force_flush and len(pending_chunks) < 500 and len(pending_prev_shas) < 64:
                            return
                        written = self.retriever.index_chunks(
                            pending_chunks,
                            previous_sha256s=pending_prev_shas,
                        )
                        chunks_written += written
                        pending_chunks.clear()
                        pending_prev_shas.clear()
                        self._update_index_job(
                            {
                                "chunks_created": chunks_written,
                                "subjects": sorted(subjects),
                            }
                        )

                    def _on_batch_chunks(batch_chunks: list[Any], batch_prev_shas: list[str]) -> int:
                        for ch in batch_chunks:
                            subjects.add(ch.subject)
                        pending_chunks.extend(batch_chunks)
                        pending_prev_shas.extend(batch_prev_shas)
                        _flush_lancedb_batch(force_flush=False)
                        return len(batch_chunks)

                    def _on_progress(progress: dict[str, Any]) -> None:
                        self._update_index_job(
                            {
                                "chunks_created": max(chunks_written, int(progress.get("chunks_created", 0))),
                                "current_file": str(progress.get("current_file", "")),
                                "empty_files": int(progress.get("empty_files", 0)),
                                "ignored_unsupported_count": int(progress.get("ignored_unsupported_count", 0)),
                                "indexed_files": int(progress.get("indexed_files", 0)),
                                "processed_files": int(progress.get("processed_files", 0)),
                                "pruned_dirs_count": int(progress.get("pruned_dirs_count", 0)),
                                "reindexed_files": int(progress.get("reindexed_files", 0)),
                                "skipped_errors": list(progress.get("skipped_errors", [])),
                                "skipped_files": int(progress.get("skipped_files", 0)),
                                "subjects": sorted(subjects),
                                "total_files": int(progress.get("total_files", 0)),
                            }
                        )

                    summary = ingestor.ingest_vault(
                        subject=req.subject.strip() if req.subject and req.subject.strip() else None,
                        force=req.force,
                        cancel_event=self._index_cancel_event,
                        on_progress=_on_progress,
                        on_batch_chunks=_on_batch_chunks,
                        collect_results=False,
                    )
                    _flush_lancedb_batch(force_flush=True)

                    indexed_count = summary.indexed_count
                    reindexed_count = summary.reindexed_count
                    skipped_count = summary.skipped_count
                    empty_count = summary.empty_count
                    pruned_dirs_count = summary.pruned_dirs_count
                    ignored_unsupported_count = summary.ignored_unsupported_count
                    cancelled = summary.cancelled or self._index_cancel_event.is_set()
                    skipped_errors = [
                        {"path": err.path, "reason": err.reason}
                        for err in summary.skipped_errors
                    ]
                    processed_files = indexed_count + reindexed_count + skipped_count + empty_count
                    with self._index_state_lock:
                        total_files = max(int(self._index_job.get("total_files", 0)), processed_files)
                    # Include subjects from already-indexed DB rows when all files were stat-cache skipped.
                    if not subjects and self.db_path.is_file():
                        conn = connect_ro(self.db_path)
                        try:
                            for row in conn.execute("SELECT DISTINCT subject FROM documents WHERE subject != ''"):
                                cleaned_sub = str(row["subject"]).strip()
                                if cleaned_sub:
                                    subjects.add(cleaned_sub)
                        except sqlite3.Error:
                            pass
                        finally:
                            conn.close()
            except Exception as exc:
                elapsed_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
                self._update_index_job(
                    {
                        "elapsed_ms": elapsed_ms,
                        "error": str(exc),
                        "running": False,
                        "status": "error",
                    }
                )
                if raise_on_error:
                    raise
                logger.exception("Background vault indexing job '%s' failed", job_id)
                return self.get_index_status_snapshot()

            total_chunks = self.retriever.count_chunks()
            self._cached_chunk_count = total_chunks
            self._cached_doc_count = _count_db_documents(self.db_path)
            if indexed_count > 0 or reindexed_count > 0 or chunks_written > 0 or req.force:
                self.bump_vault_index_epoch()

            elapsed_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
            final_status = "cancelled" if cancelled else "done"
            self._update_index_job(
                {
                    "chunks_created": chunks_written,
                    "current_file": "",
                    "elapsed_ms": elapsed_ms,
                    "empty_files": empty_count,
                    "error": None,
                    "ignored_unsupported_count": ignored_unsupported_count,
                    "indexed_files": indexed_count,
                    "processed_files": processed_files,
                    "pruned_dirs_count": pruned_dirs_count,
                    "reindexed_files": reindexed_count,
                    "running": False,
                    "skipped_errors": skipped_errors,
                    "skipped_files": skipped_count,
                    "status": final_status,
                    "subjects": sorted(subjects),
                    "total_chunks": total_chunks,
                    "total_files": total_files,
                }
            )

        return {
            "cancelled": cancelled,
            "chunks_written": chunks_written,
            "elapsed_ms": elapsed_ms,
            "empty_count": empty_count,
            "ignored_unsupported_count": ignored_unsupported_count,
            "indexed_count": indexed_count,
            "job_id": job_id,
            "ok": True,
            "pruned_dirs_count": pruned_dirs_count,
            "reindexed_count": reindexed_count,
            "skipped_count": skipped_count,
            "skipped_errors": skipped_errors,
            "status": final_status,
            "subjects": sorted(subjects),
            "total_chunks": total_chunks,
        }

    def start_index_job_async(self, req: IndexRequest) -> tuple[str, bool]:
        """Start a non-blocking background indexing thread; returns (job_id, already_running)."""
        with self._index_state_lock:
            is_alive = self._index_thread is not None and self._index_thread.is_alive()
            if bool(self._index_job.get("running")) and is_alive:
                return str(self._index_job.get("job_id") or "idx_active"), True

            job_id = f"idx_{uuid.uuid4().hex[:12]}"
            self._index_cancel_event.clear()
            self._index_job = self._make_idle_index_state()
            self._index_job.update(
                {
                    "job_id": job_id,
                    "running": True,
                    "started_at": time.perf_counter(),
                    "status": "running",
                    "total_chunks": self._cached_chunk_count,
                }
            )

        thread = threading.Thread(
            target=self._run_index_pipeline,
            kwargs={"req": req, "job_id": job_id, "raise_on_error": False},
            name=f"sdesk-index-{job_id}",
            daemon=True,
        )
        self._index_thread = thread
        thread.start()
        return job_id, False

    @staticmethod
    def _make_idle_triage_state() -> dict[str, Any]:
        return {
            "current_file": "",
            "elapsed_ms": 0,
            "error": None,
            "job_id": None,
            "llm_batches_done": 0,
            "llm_batches_total": 0,
            "llm_cached_hits": 0,
            "llm_escalated_count": 0,
            "processed_files": 0,
            "result": None,
            "running": False,
            "started_at": None,
            "status": "idle",
            "total_files": 0,
        }

    def is_triage_active(self) -> bool:
        with self._triage_state_lock:
            if bool(self._triage_job.get("running")):
                return True
        return self._triage_lock.locked()

    def get_triage_status_snapshot(self) -> dict[str, Any]:
        with self._triage_state_lock:
            snap = dict(self._triage_job)
            started_at = snap.pop("started_at", None)
            running = bool(snap.get("running"))
            if running and isinstance(started_at, (int, float)):
                elapsed_ms = int(round(max(0.0, time.perf_counter() - float(started_at)) * 1000.0))
            else:
                elapsed_ms = int(snap.get("elapsed_ms", 0))
            snap["elapsed_ms"] = elapsed_ms
            snap["ok"] = True
            return snap

    def request_triage_cancel(self) -> dict[str, Any]:
        self._triage_cancel_event.set()
        with self._triage_state_lock:
            running = bool(self._triage_job.get("running"))
            status = str(self._triage_job.get("status", "idle"))
            job_id = self._triage_job.get("job_id")
        return {
            "cancelling": running,
            "job_id": job_id,
            "ok": True,
            "status": status,
        }

    def _update_triage_job(self, updates: dict[str, Any]) -> None:
        with self._triage_state_lock:
            self._triage_job.update(updates)

    def _evaluate_dry_run_verdict(
        self,
        *,
        verdict_cache: dict[tuple[bool, bool, bool, str, bool, bool, bool], FileSafetyVerdict],
        dst_exists: bool,
        dst_inside_vault: bool,
        op_type: SafeOpType,
        src_exists: bool,
        src_inside_vault: bool,
    ) -> FileSafetyVerdict:
        """Invoke compiled Lean 4 FileSafetyKernel once per distinct 7-tuple predicate in a Dry-Run batch."""
        key = (dst_exists, dst_inside_vault, True, op_type, True, src_exists, src_inside_vault)
        cached = verdict_cache.get(key)
        if cached is not None:
            return cached
        verdict = self.file_ops.gate.evaluate(
            {
                "dst_exists": dst_exists,
                "dst_inside_vault": dst_inside_vault,
                "human_approved": True,
                "op_type": op_type,
                "rollback_logged": True,
                "src_exists": src_exists,
                "src_inside_vault": src_inside_vault,
            }
        )
        verdict_cache[key] = verdict
        return verdict

    def _run_triage_preview_pipeline(
        self,
        req: TriagePreviewRequest,
        plan: _TriageTopicPlan,
        *,
        job_id: str,
        raise_on_error: bool,
    ) -> dict[str, Any]:
        """Run read-only Dry-Run triage preview (zero full-file SHA-256 hashing, concurrent extraction, batched LLM)."""
        t0 = time.perf_counter()
        self._triage_cancel_event.clear()
        self._update_triage_job(
            {
                "current_file": "",
                "elapsed_ms": 0,
                "error": None,
                "job_id": job_id,
                "llm_batches_done": 0,
                "llm_batches_total": 0,
                "llm_cached_hits": 0,
                "llm_escalated_count": 0,
                "processed_files": 0,
                "result": None,
                "running": True,
                "started_at": t0,
                "status": "running",
                "total_files": 0,
            }
        )

        with self._triage_lock:
            vault = self.file_ops.vault
            verdict_cache: dict[tuple[bool, bool, bool, str, bool, bool, bool], FileSafetyVerdict] = {}
            try:
                if plan.kind == "empty":
                    elapsed_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
                    empty_payload: dict[str, Any] = {
                        "already_organized": 0,
                        "cancelled": False,
                        "elapsed_ms": elapsed_ms,
                        "ignored_unsupported_count": 0,
                        "llm_batches_done": 0,
                        "llm_batches_total": 0,
                        "llm_cached_hits": 0,
                        "llm_escalated_count": 0,
                        "mode": "topic",
                        "ok": True,
                        "proposals": [],
                        "pruned_dirs_count": 0,
                        "rename": req.rename,
                        "skipped_errors": [],
                        "total_candidates": 0,
                        "truncated": False,
                        "warnings": [],
                    }
                    if plan.inbox_dir_label is not None:
                        empty_payload["inbox_dir"] = plan.inbox_dir_label
                    self._update_triage_job(
                        {
                            "current_file": "",
                            "elapsed_ms": elapsed_ms,
                            "error": None,
                            "result": empty_payload,
                            "running": False,
                            "status": "done",
                        }
                    )
                    return empty_payload

                if plan.kind == "external_inbox":
                    assert plan.target_dir is not None
                    external_inbox = plan.target_dir
                    external_jail = VaultJail(external_inbox)
                    scan = _scan_external_inbox_files_with_stats(external_inbox)
                    total_candidates = len(scan.files)
                    truncated = total_candidates > req.max_files
                    target_entries = scan.files[: req.max_files]
                    pruned_dirs_count = scan.pruned_dirs_count
                    ignored_unsupported_count = scan.ignored_unsupported_count
                    active_jail = external_jail
                    cache_prefix = f"ext:{external_inbox.as_posix().lower()}"
                elif plan.kind == "single_file":
                    assert plan.single_file_rel is not None
                    resolved_single = vault.resolve_path(plan.single_file_rel)
                    st = resolved_single.stat()
                    target_entries = [
                        ScannedFileEntry(
                            rel_path=plan.single_file_rel,
                            abs_path=resolved_single,
                            size_bytes=st.st_size,
                            mtime_ns=st.st_mtime_ns,
                        )
                    ]
                    total_candidates = 1
                    truncated = False
                    pruned_dirs_count = 0
                    ignored_unsupported_count = 0
                    active_jail = vault
                    cache_prefix = ""
                else:
                    scan = _scan_api_vault_files_with_stats(
                        vault,
                        source_dir=plan.target_dir if plan.kind == "vault_dir" else None,
                    )
                    total_candidates = len(scan.files)
                    truncated = total_candidates > req.max_files
                    target_entries = scan.files[: req.max_files]
                    pruned_dirs_count = scan.pruned_dirs_count
                    ignored_unsupported_count = scan.ignored_unsupported_count
                    active_jail = vault
                    cache_prefix = ""

                self._update_triage_job({"total_files": len(target_entries)})

                def _on_triage_progress(progress: dict[str, Any]) -> None:
                    self._update_triage_job(
                        {
                            "current_file": str(progress.get("current_file", "")),
                            "llm_batches_done": int(progress.get("llm_batches_done", 0)),
                            "llm_batches_total": int(progress.get("llm_batches_total", 0)),
                            "llm_cached_hits": int(progress.get("llm_cached_hits", 0)),
                            "llm_escalated_count": int(progress.get("llm_escalated_count", 0)),
                            "processed_files": int(progress.get("processed_files", 0)),
                            "total_files": int(progress.get("total_files", len(target_entries))),
                        }
                    )

                batch_res = classify_files_batch(
                    active_jail,
                    target_entries,
                    taxonomy=req.taxonomy,
                    rename=req.rename,
                    use_llm=req.use_llm,
                    llm_url=plan.validated_llm_url if req.use_llm else None,
                    db_path=self.db_path if self.db_path.is_file() else None,
                    cache_key_prefix=cache_prefix,
                    cancel_event=self._triage_cancel_event,
                    on_progress=_on_triage_progress,
                )

                proposals: list[dict[str, Any]] = []
                skipped_errors = list(batch_res.skipped_errors)
                warnings = list(batch_res.warnings)
                reserved_targets: set[str] = set()
                reserved_staged: set[str] = set()
                already_organized = 0

                if plan.kind == "external_inbox":
                    assert plan.target_dir is not None
                    external_inbox_str = str(plan.target_dir)
                    for item in batch_res.items:
                        proposal = item.proposal
                        staged_name, staged_rel = _deduplicate_api_topic_target(
                            vault,
                            topic_slug="inbox",
                            filename=item.entry.abs_path.name,
                            source_rel_path="",
                            reserved_targets=reserved_staged,
                            nested_organized=False,
                        )
                        desired_filename = proposal.proposed_filename if req.rename else staged_name
                        final_filename, final_target = _deduplicate_api_topic_target(
                            vault,
                            topic_slug=proposal.topic_slug,
                            filename=desired_filename,
                            source_rel_path=staged_rel,
                            reserved_targets=reserved_targets,
                            nested_organized=True,
                        )
                        dst_resolved = vault.resolve_path(final_target)
                        collision = dst_resolved.exists() or dst_resolved.is_symlink()
                        verdict = self._evaluate_dry_run_verdict(
                            verdict_cache=verdict_cache,
                            dst_exists=collision,
                            dst_inside_vault=True,
                            op_type="move",
                            src_exists=True,
                            src_inside_vault=True,
                        )
                        if collision:
                            preview = MoveDiffPreview(
                                collision=True,
                                diff=None,
                                error="Destination already exists; overwrite is forbidden.",
                                lean_verdict="BLOCK",
                                requires_human_approval=False,
                            )
                        elif verdict.verdict != "ALLOW":
                            preview = MoveDiffPreview(
                                collision=False,
                                diff=None,
                                error="; ".join(verdict.reasons) or "Mutation blocked by safety kernel.",
                                lean_verdict="BLOCK",
                                requires_human_approval=False,
                            )
                        else:
                            preview = MoveDiffPreview(
                                collision=False,
                                diff=MoveDiff(before=staged_rel, after=final_target),
                                lean_verdict="ALLOW",
                                requires_human_approval=True,
                            )

                        topic_domain, topic_label_en, topic_label_vi = get_topic_label(proposal.topic_slug)
                        proposals.append(
                            {
                                "confidence": proposal.confidence,
                                "dst_rel_path": final_target,
                                "external_source": True,
                                "external_source_rel_path": item.entry.rel_path,
                                "file_sha256": "",
                                "inbox_dir": external_inbox_str,
                                "op_type": "move",
                                "preview": preview.model_dump(),
                                "proposed_filename": final_filename,
                                "reason": proposal.reason,
                                "source_stage": proposal.source_stage,
                                "src_rel_path": staged_rel,
                                "topic_domain": topic_domain,
                                "topic_label_en": topic_label_en,
                                "topic_label_vi": topic_label_vi,
                                "topic_slug": proposal.topic_slug,
                            }
                        )
                else:
                    for item in batch_res.items:
                        proposal = item.proposal
                        desired_filename = (
                            proposal.proposed_filename
                            if req.rename
                            else PurePosixPath(proposal.source_rel_path).name
                        )
                        desired_target = build_organized_rel_path(proposal.topic_slug, desired_filename)
                        if desired_target == proposal.source_rel_path:
                            reserved_targets.add(desired_target.lower())
                            already_organized += 1
                            continue

                        final_filename, final_target = _deduplicate_api_topic_target(
                            vault,
                            topic_slug=proposal.topic_slug,
                            filename=desired_filename,
                            source_rel_path=proposal.source_rel_path,
                            reserved_targets=reserved_targets,
                            nested_organized=True,
                        )
                        src_parent = PurePosixPath(proposal.source_rel_path).parent
                        dst_parent = PurePosixPath(final_target).parent
                        safe_op: SafeOpType = "rename" if src_parent == dst_parent else "move"

                        src_resolved = vault.resolve_path(proposal.source_rel_path)
                        dst_resolved = vault.resolve_path(final_target)
                        collision = dst_resolved.exists() or dst_resolved.is_symlink()
                        verdict = self._evaluate_dry_run_verdict(
                            verdict_cache=verdict_cache,
                            dst_exists=collision,
                            dst_inside_vault=True,
                            op_type=safe_op,
                            src_exists=src_resolved.is_file(),
                            src_inside_vault=True,
                        )
                        if collision:
                            preview = MoveDiffPreview(
                                collision=True,
                                diff=None,
                                error="Destination already exists; overwrite is forbidden.",
                                lean_verdict="BLOCK",
                                requires_human_approval=False,
                            )
                        elif verdict.verdict != "ALLOW":
                            preview = MoveDiffPreview(
                                collision=False,
                                diff=None,
                                error="; ".join(verdict.reasons) or "Mutation blocked by safety kernel.",
                                lean_verdict="BLOCK",
                                requires_human_approval=False,
                            )
                        else:
                            preview = MoveDiffPreview(
                                collision=False,
                                diff=MoveDiff(before=proposal.source_rel_path, after=final_target),
                                lean_verdict="ALLOW",
                                requires_human_approval=True,
                            )

                        topic_domain, topic_label_en, topic_label_vi = get_topic_label(proposal.topic_slug)
                        proposals.append(
                            {
                                "confidence": proposal.confidence,
                                "dst_rel_path": final_target,
                                "file_sha256": "",
                                "op_type": safe_op,
                                "preview": preview.model_dump(),
                                "proposed_filename": final_filename,
                                "reason": proposal.reason,
                                "source_stage": proposal.source_stage,
                                "src_rel_path": proposal.source_rel_path,
                                "topic_domain": topic_domain,
                                "topic_label_en": topic_label_en,
                                "topic_label_vi": topic_label_vi,
                                "topic_slug": proposal.topic_slug,
                            }
                        )

                cancelled = batch_res.cancelled or self._triage_cancel_event.is_set()
                elapsed_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
                payload: dict[str, Any] = {
                    "already_organized": already_organized,
                    "cancelled": cancelled,
                    "elapsed_ms": elapsed_ms,
                    "ignored_unsupported_count": ignored_unsupported_count,
                    "llm_batches_done": batch_res.llm_batches_done,
                    "llm_batches_total": batch_res.llm_batches_total,
                    "llm_cached_hits": batch_res.llm_cached_hits,
                    "llm_escalated_count": batch_res.llm_escalated_count,
                    "mode": "topic",
                    "ok": True,
                    "proposals": proposals,
                    "pruned_dirs_count": pruned_dirs_count,
                    "rename": req.rename,
                    "skipped_errors": skipped_errors,
                    "total_candidates": total_candidates,
                    "truncated": truncated,
                    "warnings": warnings,
                }
                if plan.inbox_dir_label is not None:
                    payload["inbox_dir"] = plan.inbox_dir_label
                if req.src_rel_path is not None and len(proposals) == 1:
                    payload["preview"] = proposals[0]["preview"]

                final_status = "cancelled" if cancelled else "done"
                self._update_triage_job(
                    {
                        "current_file": "",
                        "elapsed_ms": elapsed_ms,
                        "error": None,
                        "llm_batches_done": batch_res.llm_batches_done,
                        "llm_batches_total": batch_res.llm_batches_total,
                        "llm_cached_hits": batch_res.llm_cached_hits,
                        "llm_escalated_count": batch_res.llm_escalated_count,
                        "processed_files": len(batch_res.items) + len(skipped_errors),
                        "result": payload,
                        "running": False,
                        "status": final_status,
                        "total_files": len(target_entries),
                    }
                )
                return payload
            except Exception as exc:
                elapsed_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
                self._update_triage_job(
                    {
                        "current_file": "",
                        "elapsed_ms": elapsed_ms,
                        "error": str(exc),
                        "result": None,
                        "running": False,
                        "status": "error",
                    }
                )
                if raise_on_error:
                    raise
                logger.exception("Background triage preview job '%s' failed", job_id)
                return self.get_triage_status_snapshot()

    def start_triage_job_async(
        self,
        req: TriagePreviewRequest,
        plan: _TriageTopicPlan,
    ) -> tuple[str, bool]:
        """Start a non-blocking background Dry-Run triage thread; returns (job_id, already_running)."""
        with self._triage_state_lock:
            is_alive = self._triage_thread is not None and self._triage_thread.is_alive()
            if bool(self._triage_job.get("running")) and is_alive:
                return str(self._triage_job.get("job_id") or "trg_active"), True

            job_id = f"trg_{uuid.uuid4().hex[:12]}"
            self._triage_cancel_event.clear()
            self._triage_job = self._make_idle_triage_state()
            self._triage_job.update(
                {
                    "job_id": job_id,
                    "running": True,
                    "started_at": time.perf_counter(),
                    "status": "running",
                }
            )

        thread = threading.Thread(
            target=self._run_triage_preview_pipeline,
            kwargs={"req": req, "plan": plan, "job_id": job_id, "raise_on_error": False},
            name=f"sdesk-triage-{job_id}",
            daemon=True,
        )
        self._triage_thread = thread
        thread.start()
        return job_id, False

    def bump_vault_index_epoch(self) -> None:
        """Increment Vault index epoch and evict in-memory Q&A + Semantic Cache entries."""
        with self._qa_cache_lock:
            self._vault_index_epoch += 1
            self._qa_cache.clear()
            self._semantic_cache_mem.clear()

    def build_semantic_cache_zone(
        self,
        *,
        subject: str,
        mode: QAMode,
        top_k: int,
        agentic: bool,
        auto_supplement: bool,
        min_threshold_x1000: int,
    ) -> str:
        """Build deterministic scope/zone key for Semantic Cache isolation."""
        return (
            f"sub={subject}|mode={mode}|k={int(top_k)}|ag={int(bool(agentic))}"
            f"|sup={int(bool(auto_supplement))}|thr={int(min_threshold_x1000)}"
            f"|web={int(bool(self.web_fetcher.enabled))}"
        )

    def _embed_for_semantic_cache(self, text: str) -> list[float]:
        """Compute normalized query embedding for Semantic Cache without raising."""
        cleaned = " ".join(text.strip().casefold().split())
        if not cleaned:
            return []
        try:
            return self.retriever._embed_query_cached(cleaned)
        except Exception:
            return []

    def lookup_semantic_cache(
        self,
        *,
        query_hash: str,
        query_text: str,
        vault_epoch: str,
        zone: str,
        threshold: float = SEMANTIC_CACHE_SIMILARITY_THRESHOLD,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
        """Look up Semantic Cache (RAM vector index first, then SQLite `semantic_cache` via `connect_ro`)."""
        # 1. Exact hash RAM/SQLite check
        exact = self.lookup_qa_cache(query_hash, vault_epoch=vault_epoch)
        if exact is not None:
            sources = self._extract_sources_from_payload(exact)
            return exact, sources

        query_vec = self._embed_for_semantic_cache(query_text)
        if not query_vec:
            return None

        # 2. In-memory vector scan for current (vault_epoch, zone)
        bucket_key = (vault_epoch, zone)
        with self._qa_cache_lock:
            bucket = list(self._semantic_cache_mem.get(bucket_key, ()))
        best_sim = -1.0
        best_match: tuple[dict[str, Any], list[dict[str, Any]]] | None = None
        for _qh, cached_vec, cached_payload, cached_sources in bucket:
            sim = cosine_similarity(query_vec, cached_vec)
            if sim >= threshold and sim > best_sim:
                best_sim = sim
                best_match = (
                    json.loads(json.dumps(cached_payload, ensure_ascii=False)),
                    json.loads(json.dumps(cached_sources, ensure_ascii=False)),
                )
        if best_match is not None:
            return best_match

        # 3. Persistent SQLite `semantic_cache` lookup strictly via `connect_ro`
        db_hit = lookup_semantic_cache_entry(
            self.db_path,
            query_hash=query_hash,
            query_embedding=query_vec,
            vault_index_version=vault_epoch,
            zone=zone,
            threshold=threshold,
        )
        if db_hit is None:
            return None
        raw_payload, raw_sources, _sim = db_hit
        try:
            parsed_payload = json.loads(raw_payload)
            parsed_sources = json.loads(raw_sources) if raw_sources else []
            if not isinstance(parsed_payload, dict):
                return None
            if not isinstance(parsed_sources, list):
                parsed_sources = self._extract_sources_from_payload(parsed_payload)
        except json.JSONDecodeError:
            return None
        return parsed_payload, parsed_sources

    @staticmethod
    def _extract_sources_from_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
        answer = payload.get("answer")
        if isinstance(answer, dict) and isinstance(answer.get("citations"), list):
            return [c for c in answer["citations"] if isinstance(c, dict)]
        return []

    def store_semantic_cache(
        self,
        *,
        query_hash: str,
        normalized_query: str,
        vault_epoch: str,
        zone: str,
        payload: dict[str, Any],
        sources: list[dict[str, Any]] | None = None,
    ) -> None:
        """Persist response to both RAM vector cache and SQLite `semantic_cache` table."""
        self.store_qa_cache(query_hash, vault_epoch=vault_epoch, payload=payload)
        query_vec = self._embed_for_semantic_cache(normalized_query)
        if not query_vec:
            return
        resolved_sources = sources if sources is not None else self._extract_sources_from_payload(payload)
        snapshot = json.loads(json.dumps(payload, ensure_ascii=False))
        src_snapshot = json.loads(json.dumps(resolved_sources, ensure_ascii=False))
        bucket_key = (vault_epoch, zone)
        with self._qa_cache_lock:
            bucket = self._semantic_cache_mem.setdefault(bucket_key, [])
            bucket[:] = [item for item in bucket if item[0] != query_hash]
            bucket.append((query_hash, query_vec, snapshot, src_snapshot))
            if len(bucket) > self._qa_cache_max_entries:
                del bucket[:-self._qa_cache_max_entries]
            self._semantic_cache_mem.move_to_end(bucket_key)
            while len(self._semantic_cache_mem) > 32:
                self._semantic_cache_mem.popitem(last=False)
        try:
            put_semantic_cache_entry(
                self.db_path,
                query_hash=query_hash,
                normalized_query=normalized_query,
                query_embedding=query_vec,
                vault_index_version=vault_epoch,
                zone=zone,
                response_payload=json.dumps(snapshot, sort_keys=True, ensure_ascii=False),
                sources_json=json.dumps(src_snapshot, sort_keys=True, ensure_ascii=False),
            )
        except Exception:
            pass

    def current_vault_epoch(self) -> str:
        """Compute a fast Vault-versioned epoch string that changes on any Vault index update."""
        with self._qa_cache_lock:
            epoch_num = self._vault_index_epoch
        idx_ver = self.retriever.current_index_version()
        doc_fp = get_vault_documents_fingerprint(self.db_path)
        return f"e{epoch_num}|{idx_ver}|{doc_fp}"

    def build_qa_cache_key(
        self,
        *,
        question: str,
        subject: str,
        mode: QAMode,
        top_k: int,
        agentic: bool,
        auto_supplement: bool,
        min_threshold_x1000: int,
        history: list[tuple[str, str]] | None,
    ) -> str:
        """Compute deterministic SHA-256 cache key for normalized Q&A query parameters."""
        normalized_q = " ".join(question.strip().casefold().split())
        payload = {
            "agentic": bool(agentic),
            "auto_supplement": bool(auto_supplement),
            "history": [[role, content] for role, content in (history or [])],
            "min_threshold_x1000": int(min_threshold_x1000),
            "mode": mode,
            "q": normalized_q,
            "subject": subject,
            "top_k": int(top_k),
            "web_enabled": bool(self.web_fetcher.enabled),
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def lookup_qa_cache(self, cache_key: str, *, vault_epoch: str) -> dict[str, Any] | None:
        """Look up a Vault-versioned cached Q&A response (RAM LRU first, then SQLite `connect_ro`)."""
        mem_key = (vault_epoch, cache_key)
        with self._qa_cache_lock:
            cached = self._qa_cache.get(mem_key)
            if cached is not None:
                self._qa_cache.move_to_end(mem_key)
                return json.loads(json.dumps(cached, ensure_ascii=False))

        raw_json = get_qa_response_cache_entry(self.db_path, cache_key, vault_epoch=vault_epoch)
        if raw_json is None:
            return None
        try:
            parsed = json.loads(raw_json)
            if not isinstance(parsed, dict):
                return None
        except json.JSONDecodeError:
            return None

        with self._qa_cache_lock:
            self._qa_cache[mem_key] = parsed
            self._qa_cache.move_to_end(mem_key)
            while len(self._qa_cache) > self._qa_cache_max_entries:
                self._qa_cache.popitem(last=False)
        return json.loads(json.dumps(parsed, ensure_ascii=False))

    def store_qa_cache(self, cache_key: str, *, vault_epoch: str, payload: dict[str, Any]) -> None:
        """Store a completed Q&A response in RAM LRU and SQLite `qa_response_cache`."""
        mem_key = (vault_epoch, cache_key)
        snapshot = json.loads(json.dumps(payload, ensure_ascii=False))
        with self._qa_cache_lock:
            self._qa_cache[mem_key] = snapshot
            self._qa_cache.move_to_end(mem_key)
            while len(self._qa_cache) > self._qa_cache_max_entries:
                self._qa_cache.popitem(last=False)
        try:
            encoded = json.dumps(snapshot, sort_keys=True, ensure_ascii=False)
            put_qa_response_cache_entry(
                self.db_path,
                cache_key,
                vault_epoch=vault_epoch,
                response_json=encoded,
            )
        except Exception:
            pass

    def is_ask_active(self) -> bool:
        with self._ask_jobs_lock:
            return any(bool(job.get("running")) for job in self._ask_jobs.values())

    def get_ask_job_snapshot(self, job_id: str) -> dict[str, Any] | None:
        with self._ask_jobs_lock:
            job = self._ask_jobs.get(job_id)
            if job is None:
                return None
            snap = dict(job)
            started_at = snap.pop("started_at", None)
            if bool(snap.get("running")) and isinstance(started_at, (int, float)):
                snap["elapsed_ms"] = max(0, int(round((time.perf_counter() - float(started_at)) * 1000.0)))
            snap["ok"] = True
            return snap

    def _update_ask_job(self, job_id: str, updates: dict[str, Any]) -> None:
        with self._ask_jobs_lock:
            job = self._ask_jobs.get(job_id)
            if job is not None:
                job.update(updates)

    def request_ask_cancel(self, job_id: str) -> dict[str, Any] | None:
        with self._ask_jobs_lock:
            job = self._ask_jobs.get(job_id)
            if job is None:
                return None
            ev = self._ask_cancel_events.get(job_id)
            if ev is not None:
                ev.set()
            running = bool(job.get("running"))
            if running:
                job["status"] = "cancelled"
                job["stage"] = "cancelled"
                job["running"] = False
            status = str(job.get("status", "cancelled"))
        return {
            "cancelling": running,
            "job_id": job_id,
            "ok": True,
            "status": status,
        }

    def execute_ask_pipeline(
        self,
        *,
        req: AskRequest,
        cleaned_subject: str,
        target_llm_url: str,
        persist_session: bool,
        target_session_id: str | None,
        history: list[tuple[str, str]] | None,
        rolling_summary: str | None = None,
        chat_session_id: str | None = None,
        cancel_event: threading.Event | None = None,
        on_stage: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Run Vault-versioned cached Q&A + Lean 4 Zone 1 + automatic Web-First/Local Zone 3."""
        t0 = time.perf_counter()
        threshold_x1000 = (
            req.min_threshold_x1000
            if req.min_threshold_x1000 is not None
            else self.min_threshold_x1000
        )

        def _check_cancel() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise _AskJobCancelled("Q&A job cancelled by user.")

        def _persist_chat_turn(
            *,
            resolved_id: str | None,
            norm_q: str,
            payload_dict: dict[str, Any],
        ) -> str | None:
            if not self.db_path.is_file():
                return resolved_id
            chat_store = ChatSessionStore(self.db_path)
            effective_id = chat_session_id or resolved_id
            if effective_id is None:
                created_chat = chat_store.create_session(
                    title=DEFAULT_CHAT_TITLE,
                    subject=cleaned_subject,
                )
                effective_id = created_chat.id
            elif chat_store.get_session(effective_id) is None:
                chat_store.create_session(
                    title=DEFAULT_CHAT_TITLE,
                    subject=cleaned_subject,
                    session_id=effective_id,
                )
            payload_dict["session_id"] = effective_id
            effective_text = _extract_effective_assistant_text(payload_dict)
            chat_store.record_turn(
                effective_id,
                raw_question=req.question,
                normalized_question=norm_q,
                assistant_content=effective_text,
                response_payload=payload_dict,
                auto_title_if_default=True,
            )
            return effective_id

        # 0. Vault-versioned Semantic Cache lookup (< 100 ms) for standalone queries
        should_cache = (
            bool(req.use_cache)
            and not bool(history)
            and not bool(rolling_summary and rolling_summary.strip())
        )
        vault_epoch = self.current_vault_epoch()
        semantic_zone = self.build_semantic_cache_zone(
            subject=cleaned_subject,
            mode=req.mode,
            top_k=req.top_k,
            agentic=req.agentic,
            auto_supplement=req.auto_supplement,
            min_threshold_x1000=threshold_x1000,
        )
        cache_key = self.build_qa_cache_key(
            question=req.question,
            subject=cleaned_subject,
            mode=req.mode,
            top_k=req.top_k,
            agentic=req.agentic,
            auto_supplement=req.auto_supplement,
            min_threshold_x1000=threshold_x1000,
            history=history,
        )
        semantic_hit = (
            self.lookup_semantic_cache(
                query_hash=cache_key,
                query_text=req.question,
                vault_epoch=vault_epoch,
                zone=semantic_zone,
            )
            if should_cache
            else None
        )
        cached_payload = semantic_hit[0] if semantic_hit is not None else None
        if cached_payload is not None:
            _check_cancel()
            resolved_session_id = target_session_id or chat_session_id
            if persist_session and self.db_path.is_file():
                store = StudySessionStore(self.db_path)
                if resolved_session_id is None:
                    created = store.create_session(
                        subject=cleaned_subject,
                        title=req.question.strip()[:80] or f"{cleaned_subject} Study Session",
                    )
                    resolved_session_id = created.session_id
                elif store.get_session(resolved_session_id) is None:
                    store.create_session(
                        subject=cleaned_subject,
                        title=req.question.strip()[:80] or f"{cleaned_subject} Study Session",
                        session_id=resolved_session_id,
                    )
                try:
                    cached_model = QAResponse.model_validate(cached_payload)
                    from scholardesk.qa_engine import QAResult

                    store.record_qa_turn(
                        resolved_session_id,
                        question=req.question,
                        qa_result=QAResult(
                            answer=cached_model.answer,
                            trace=cached_model.trace,
                            mode=cached_model.mode,
                            missing_aspects=cached_model.missing_aspects,
                        ),
                    )
                except Exception:
                    pass
            cached_payload["cache_hit"] = True
            cached_payload["cached"] = True
            cached_payload["elapsed_ms"] = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
            cached_norm_q = str(cached_payload.get("normalized_question") or req.question)
            if chat_session_id is not None or persist_session:
                resolved_session_id = _persist_chat_turn(
                    resolved_id=resolved_session_id,
                    norm_q=cached_norm_q,
                    payload_dict=cached_payload,
                )
            elif self.db_path.is_file():
                # Keep warm cache hits well under 50 ms by deferring auto-created chat persistence
                # until after the HTTP response is flushed.
                async_sid = f"chat_{uuid.uuid4().hex[:16]}"
                resolved_session_id = async_sid
                cached_payload["session_id"] = async_sid
                payload_snapshot = dict(cached_payload)

                def _bg_persist_cached() -> None:
                    try:
                        _persist_chat_turn(
                            resolved_id=async_sid,
                            norm_q=cached_norm_q,
                            payload_dict=payload_snapshot,
                        )
                    except Exception:
                        pass

                bg_timer = threading.Timer(0.05, _bg_persist_cached)
                bg_timer.daemon = True
                bg_timer.start()
            cached_payload["session_id"] = resolved_session_id
            cached_payload["remaining_web_quota"] = self.web_fetcher.quota.remaining(resolved_session_id)
            return cached_payload

        _check_cancel()
        if on_stage is not None:
            on_stage("retrieving")

        # 1. 2-Layer Smart Input Preprocessor (0ms fast-path for clear queries; conditional <=2.5s Qwen rewrite)
        norm_result = normalize_query(
            req.question,
            llm_url=target_llm_url,
            enable_llm=True,
            history=history,
            rolling_summary=rolling_summary,
        )
        effective_question = norm_result.normalized_question or req.question
        outbound_web_query = norm_result.web_search_query or effective_question
        normalize_ms = norm_result.normalize_ms
        _check_cancel()

        # Speculative parallel ddgs search in Hybrid mode when Vault evidence is missing/weak.
        spec_executor: concurrent.futures.ThreadPoolExecutor | None = None
        spec_web_future: concurrent.futures.Future[tuple[list[Any], str, dict[str, int]]] | None = None
        spec_web_started_at: float = 0.0

        def _on_retrieval_complete(hits: list[RetrievalHit], retrieval_ok: bool, _top_score: float) -> None:
            nonlocal spec_executor, spec_web_future, spec_web_started_at
            if on_stage is not None and retrieval_ok:
                on_stage("synthesizing")
            if not (req.mode == "hybrid" and req.auto_supplement and self.web_fetcher.enabled):
                return
            best_score = max(
                (h.rerank_score if h.rerank_score is not None else h.rrf_score) for h in hits
            ) if hits else 0.0
            if (not retrieval_ok) or (best_score < HIGH_CONFIDENCE_GROUNDED_THRESHOLD):
                spec_web_started_at = time.perf_counter()
                spec_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="sdesk-spec-web",
                )
                spec_web_future = spec_executor.submit(
                    self.web_fetcher.search_auto_with_timings,
                    question=effective_question,
                    precomputed_query=outbound_web_query,
                    session_id=target_session_id,
                )

        lean_verifier = LeanGroundingVerifier(
            kernel_path=self.kernel_path,
            min_threshold_x1000=threshold_x1000,
        )
        gate = GroundingGate(external_verifier=lean_verifier)
        qa_engine = GroundedQAEngine(
            retriever=self.reranking_retriever,
            llm_url=target_llm_url,
            gate=gate,
            top_k=req.top_k,
        )

        vault_ms = 0
        search_ms = 0
        deep_fetch_ms = 0
        llm_ms = 0

        try:
            t_vault0 = time.perf_counter()
            qa_result = qa_engine.ask(
                effective_question,
                subject=cleaned_subject,
                top_k=req.top_k,
                history=history,
                agentic=req.agentic,
                mode=req.mode,
                search_keywords=norm_result.search_keywords or None,
                on_retrieval_complete=_on_retrieval_complete,
            )
            vault_ms = max(0, int(round((time.perf_counter() - t_vault0) * 1000.0)))
            _check_cancel()

            high_conf_grounded = is_high_confidence_grounded(
                qa_result.answer,
                qa_result.missing_aspects,
            )
            needs_zone3 = req.mode == "hybrid" and not high_conf_grounded
            remaining_quota = self.web_fetcher.quota.remaining(target_session_id)
            can_use_web = needs_zone3 and self.web_fetcher.enabled and (
                remaining_quota is None or remaining_quota > 0
            )

            web_supplement: WebSupplementResponse | None = None
            local_supplement: LocalSupplementResponse | None = None
            zone3_source: Literal["none", "web", "local_offline_fallback"] = "none"
            zone3_fallback_reason: str | None = None

            if needs_zone3 and req.auto_supplement:
                if on_stage is not None:
                    on_stage("supplementing")
                fallback_reason: str | None = None

                # Step 1 (Online Priority): Automatic ddgs Web-First search
                if self.web_fetcher.enabled:
                    t_web = spec_web_started_at if spec_web_started_at > 0 else time.perf_counter()
                    web_timings: dict[str, int] = {"search_ms": 0, "deep_fetch_ms": 0, "deep_fetched_count": 0}
                    try:
                        if spec_web_future is not None:
                            sources, clean_query, web_timings = spec_web_future.result(
                                timeout=max(self.web_fetcher.timeout_seconds + 4.5, 8.5)
                            )
                        else:
                            sources, clean_query, web_timings = self.web_fetcher.search_auto_with_timings(
                                question=effective_question,
                                missing_aspects=qa_result.missing_aspects,
                                precomputed_query=outbound_web_query,
                                session_id=target_session_id,
                            )
                    except (WebOfflineError, WebFetchError, concurrent.futures.TimeoutError, TimeoutError) as exc:
                        sources = []
                        clean_query = ""
                        fallback_reason = (
                            f"Không thể tìm kiếm Web ({exc}) — tự động chuyển sang AI Local (Qwen · Offline)."
                        )
                    except Exception as exc:
                        sources = []
                        clean_query = ""
                        fallback_reason = (
                            f"Tìm kiếm Web tạm gián đoạn ({type(exc).__name__}) — "
                            "tự động chuyển sang AI Local (Qwen · Offline)."
                        )

                    search_ms = int(web_timings.get("search_ms", 0))
                    deep_fetch_ms = int(web_timings.get("deep_fetch_ms", 0))
                    _check_cancel()
                    if sources:
                        t_llm0 = time.perf_counter()
                        summary = summarize_web_sources_locally(
                            question=effective_question,
                            missing_aspects=qa_result.missing_aspects,
                            sources=sources,
                            llm_url=target_llm_url,
                            history=history,
                            rolling_summary=rolling_summary,
                        )
                        llm_ms = max(0, int(round((time.perf_counter() - t_llm0) * 1000.0)))
                        web_elapsed_ms = max(0, int(round((time.perf_counter() - t_web) * 1000.0)))
                        remaining_quota = self.web_fetcher.quota.remaining(target_session_id)
                        deep_count = sum(1 for src in sources if src.deep_fetched)
                        web_supplement = WebSupplementResponse(
                            label="WEB_EXTERNAL_UNVERIFIED",
                            sanitized_query=clean_query,
                            summary=summary,
                            sources=sources,
                            deep_fetched_count=deep_count,
                            remaining_quota=remaining_quota,
                            warning=WEB_EXTERNAL_WARNING_VI,
                            elapsed_ms=web_elapsed_ms,
                            search_ms=search_ms,
                            deep_fetch_ms=deep_fetch_ms,
                            llm_ms=llm_ms,
                        )
                        zone3_source = "web"
                    elif fallback_reason is None:
                        fallback_reason = (
                            "Tìm kiếm Web không trả về kết quả phù hợp — "
                            "tự động chuyển sang AI Local (Qwen · Offline)."
                        )
                else:
                    fallback_reason = (
                        "Tra cứu Web đang tắt trong cấu hình — tự động sử dụng AI Local (Qwen · Offline)."
                    )

                # Step 2 (Automatic Offline Fallback): Local AI (Qwen · Offline) with zero extra clicks
                if web_supplement is None:
                    _check_cancel()
                    try:
                        t_llm0 = time.perf_counter()
                        local_supplement = generate_local_unverified_supplement(
                            question=effective_question,
                            missing_aspects=qa_result.missing_aspects,
                            grounded_summary=(
                                qa_result.answer.answer_markdown
                                if qa_result.answer.status == "GROUNDED"
                                else None
                            ),
                            llm_url=target_llm_url,
                            history=history,
                            rolling_summary=rolling_summary,
                        )
                        llm_ms = max(0, int(round((time.perf_counter() - t_llm0) * 1000.0)))
                        zone3_source = "local_offline_fallback"
                        zone3_fallback_reason = fallback_reason
                    except LlamaRuntimeError as exc:
                        zone3_source = "none"
                        zone3_fallback_reason = (
                            f"{fallback_reason} (AI cục bộ llama-server chưa sẵn sàng: {exc})"
                        )
        finally:
            if spec_web_future is not None and not spec_web_future.done():
                spec_web_future.cancel()
            if spec_executor is not None:
                spec_executor.shutdown(wait=False, cancel_futures=True)

        _check_cancel()

        resolved_session_id = target_session_id or chat_session_id
        if persist_session and self.db_path.is_file():
            store = StudySessionStore(self.db_path)
            if resolved_session_id is None:
                created = store.create_session(
                    subject=cleaned_subject,
                    title=req.question.strip()[:80] or f"{cleaned_subject} Study Session",
                )
                resolved_session_id = created.session_id
            elif store.get_session(resolved_session_id) is None:
                store.create_session(
                    subject=cleaned_subject,
                    title=req.question.strip()[:80] or f"{cleaned_subject} Study Session",
                    session_id=resolved_session_id,
                )
            store.record_qa_turn(
                resolved_session_id,
                question=req.question,
                qa_result=qa_result,
            )

        elapsed_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
        stage_timings = {
            "normalize_ms": normalize_ms,
            "vault_ms": vault_ms,
            "search_ms": search_ms,
            "deep_fetch_ms": deep_fetch_ms,
            "llm_ms": llm_ms,
            "total_ms": elapsed_ms,
        }
        response_model = QAResponse(
            answer=qa_result.answer,
            retrieved_count=len(qa_result.retrieved_hits),
            session_id=resolved_session_id,
            trace=qa_result.trace,
            agent_trace=qa_result.agent_trace,
            mode=req.mode,
            missing_aspects=qa_result.missing_aspects,
            can_use_local_supplement=qa_result.can_use_local_supplement,
            can_use_web_supplement=can_use_web,
            remaining_web_quota=remaining_quota,
            web_supplement=web_supplement,
            local_supplement=local_supplement,
            zone3_source=zone3_source,
            zone3_fallback_reason=zone3_fallback_reason,
            cache_hit=False,
            elapsed_ms=elapsed_ms,
            raw_question=req.question,
            normalized_question=effective_question,
            query_rewritten=norm_result.query_rewritten,
            normalize_ms=normalize_ms,
            stage_timings=stage_timings,
        )
        payload = response_model.model_dump()
        resolved_session_id = _persist_chat_turn(
            resolved_id=resolved_session_id,
            norm_q=effective_question,
            payload_dict=payload,
        )
        payload["session_id"] = resolved_session_id

        # Cache completed responses except transient local-LLM-offline refusals with no Zone 3 output.
        refusal_lower = (qa_result.answer.refusal_reason or "").lower()
        is_transient_llm_offline = (
            qa_result.answer.status == "REFUSED"
            and ("offline" in refusal_lower or "unreachable" in refusal_lower)
            and zone3_source == "none"
        )
        if should_cache and not is_transient_llm_offline:
            self.store_semantic_cache(
                query_hash=cache_key,
                normalized_query=effective_question,
                vault_epoch=vault_epoch,
                zone=semantic_zone,
                payload=payload,
            )

        return payload

    def start_ask_job_async(
        self,
        *,
        req: AskRequest,
        cleaned_subject: str,
        target_llm_url: str,
        persist_session: bool,
        target_session_id: str | None,
        history: list[tuple[str, str]] | None,
        rolling_summary: str | None = None,
        chat_session_id: str | None = None,
    ) -> str:
        """Launch a true background daemon thread for Q&A independent of HTTP socket or window focus."""
        job_id = f"ask_{uuid.uuid4().hex[:12]}"
        cancel_event = threading.Event()
        started_at = time.perf_counter()

        with self._ask_jobs_lock:
            self._ask_jobs[job_id] = {
                "elapsed_ms": 0,
                "error": None,
                "error_code": None,
                "job_id": job_id,
                "mode": req.mode,
                "question": req.question,
                "result": None,
                "running": True,
                "stage": "queued",
                "started_at": started_at,
                "status": "queued",
                "subject": cleaned_subject,
            }
            self._ask_cancel_events[job_id] = cancel_event
            while len(self._ask_jobs) > self._ask_jobs_max_entries:
                evict_id = next(
                    (jid for jid, item in self._ask_jobs.items() if not bool(item.get("running"))),
                    None,
                )
                if evict_id is None:
                    break
                self._ask_jobs.pop(evict_id, None)
                self._ask_cancel_events.pop(evict_id, None)

        def _worker() -> None:
            self._update_ask_job(job_id, {"stage": "retrieving", "status": "running"})

            def _on_stage(stage: str) -> None:
                if not cancel_event.is_set():
                    self._update_ask_job(job_id, {"stage": stage, "status": "running"})

            try:
                result = self.execute_ask_pipeline(
                    req=req,
                    cleaned_subject=cleaned_subject,
                    target_llm_url=target_llm_url,
                    persist_session=persist_session,
                    target_session_id=target_session_id,
                    history=history,
                    rolling_summary=rolling_summary,
                    chat_session_id=chat_session_id,
                    cancel_event=cancel_event,
                    on_stage=_on_stage,
                )
                elapsed_ms = max(0, int(round((time.perf_counter() - started_at) * 1000.0)))
                self._update_ask_job(
                    job_id,
                    {
                        "elapsed_ms": elapsed_ms,
                        "error": None,
                        "error_code": None,
                        "result": result,
                        "running": False,
                        "stage": "done",
                        "status": "done",
                    },
                )
            except _AskJobCancelled:
                elapsed_ms = max(0, int(round((time.perf_counter() - started_at) * 1000.0)))
                self._update_ask_job(
                    job_id,
                    {
                        "elapsed_ms": elapsed_ms,
                        "error": "Yêu cầu hỏi đáp đã được dừng.",
                        "error_code": "USER_CANCELLED",
                        "running": False,
                        "stage": "cancelled",
                        "status": "cancelled",
                    },
                )
            except (SubjectFilterRequiredError, LoopbackOnlyError, SubjectMismatchError, SessionNotFoundError) as exc:
                elapsed_ms = max(0, int(round((time.perf_counter() - started_at) * 1000.0)))
                self._update_ask_job(
                    job_id,
                    {
                        "elapsed_ms": elapsed_ms,
                        "error": str(exc),
                        "error_code": getattr(exc, "code", "INVALID_REQUEST"),
                        "running": False,
                        "stage": "error",
                        "status": "error",
                    },
                )
            except Exception as exc:
                logger.exception("Background Q&A job '%s' failed", job_id)
                elapsed_ms = max(0, int(round((time.perf_counter() - started_at) * 1000.0)))
                self._update_ask_job(
                    job_id,
                    {
                        "elapsed_ms": elapsed_ms,
                        "error": str(exc),
                        "error_code": "INTERNAL_ERROR",
                        "running": False,
                        "stage": "error",
                        "status": "error",
                    },
                )

        thread = threading.Thread(
            target=_worker,
            name=f"sdesk-ask-{job_id}",
            daemon=True,
        )
        thread.start()
        return job_id

    def refresh_llm_ready_async(self, *, ttl_seconds: float) -> bool:
        """Return cached `llm_ready` immediately and refresh asynchronously in a daemon thread when stale."""
        now_mono = time.monotonic()
        with self._llm_probe_lock:
            cached_ready = self._cached_llm_ready
            is_stale = self._cached_llm_checked_at <= 0.0 or (now_mono - self._cached_llm_checked_at) >= ttl_seconds
            if not is_stale or self._llm_probe_in_flight:
                return cached_ready
            self._llm_probe_in_flight = True

        def _probe_worker() -> None:
            try:
                ready = _probe_llm_ready(self.llm_url, timeout_seconds=LLM_HEALTH_PROBE_TIMEOUT_SECONDS)
            except Exception:
                ready = False
            with self._llm_probe_lock:
                self._cached_llm_ready = ready
                self._cached_llm_checked_at = time.monotonic()
                self._llm_probe_in_flight = False

        threading.Thread(
            target=_probe_worker,
            name="sdesk-llm-probe",
            daemon=True,
        ).start()
        return cached_ready

    def start_warmup_async(self) -> threading.Thread:
        """Launch a non-blocking daemon thread pre-loading LanceDB, BM25, embedder, and reranker."""
        self.refresh_llm_ready_async(ttl_seconds=0.0)
        if self._warmup_thread is not None and self._warmup_thread.is_alive():
            return self._warmup_thread

        def _run_warmup() -> None:
            try:
                self.retriever.warm_up(reranker=self.reranker)
            except Exception:
                pass

        thread = threading.Thread(
            target=_run_warmup,
            name="sdesk-startup-warmup",
            daemon=True,
        )
        self._warmup_thread = thread
        thread.start()
        return thread

    @property
    def base_url(self) -> str:
        host = str(self.server_address[0])
        port = int(self.server_address[1])
        if ":" in host:
            return f"http://[{host}]:{port}"
        return f"http://{host}:{port}"


class _LocalAPIHandler(BaseHTTPRequestHandler):
    """HTTP JSON request handler for the loopback-only ScholarDesk API bridge."""

    server: LocalAPIServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: object) -> None:
        return None

    def _apply_cors_headers(self) -> None:
        origin = self.headers.get("Origin")
        if origin and origin in ALLOWED_CORS_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PATCH, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        *,
        close_connection: bool = False,
    ) -> None:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        if close_connection:
            self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        if close_connection:
            self.send_header("Connection", "close")
        self._apply_cors_headers()
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def _send_error_json(
        self,
        status: int,
        code: str,
        message: str,
        extra: dict[str, Any] | None = None,
        *,
        close_connection: bool = False,
    ) -> None:
        payload: dict[str, Any] = {
            "code": code,
            "error": message,
            "ok": False,
        }
        if extra:
            payload.update(extra)
        self._send_json(status, payload, close_connection=close_connection)

    def _drain_optional_body(self) -> None:
        """Drain small POST body bytes on bodyless endpoints so Windows TCP never emits RST on close."""
        hdr = self.headers.get("Content-Length")
        if not hdr:
            return
        try:
            length = int(hdr)
        except ValueError:
            return
        if 0 < length <= MAX_REQUEST_BODY_BYTES:
            try:
                self.rfile.read(length)
            except OSError:
                pass

    def _drain_oversized_body(self, content_length: int) -> None:
        """Drain bounded unread bytes before closing on 413 so Windows sockets do not emit TCP RST."""
        remaining = min(content_length, MAX_REQUEST_BODY_BYTES * 2)
        chunk_size = 65536
        try:
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, chunk_size))
                if not chunk:
                    break
                remaining -= len(chunk)
        except OSError:
            pass

    def _read_json_body(self) -> dict[str, Any] | None:
        content_length_hdr = self.headers.get("Content-Length")
        if content_length_hdr is None:
            self._send_error_json(400, "INVALID_JSON", "Missing Content-Length header.")
            return None
        try:
            content_length = int(content_length_hdr)
        except ValueError:
            self._send_error_json(400, "INVALID_CONTENT_LENGTH", "Content-Length must be an integer.")
            return None
        if content_length < 0:
            self._send_error_json(400, "INVALID_CONTENT_LENGTH", "Content-Length must be non-negative.")
            return None
        if content_length > MAX_REQUEST_BODY_BYTES:
            self._drain_oversized_body(content_length)
            self._send_error_json(
                413,
                "PAYLOAD_TOO_LARGE",
                f"Request body exceeds limit of {MAX_REQUEST_BODY_BYTES} bytes.",
                close_connection=True,
            )
            return None

        raw = self.rfile.read(content_length)
        if len(raw) > MAX_REQUEST_BODY_BYTES:
            self._send_error_json(
                413,
                "PAYLOAD_TOO_LARGE",
                f"Request body exceeds limit of {MAX_REQUEST_BODY_BYTES} bytes.",
                close_connection=True,
            )
            return None

        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_error_json(400, "INVALID_JSON", "Request body must be valid UTF-8 JSON.")
            return None

        if not isinstance(decoded, dict):
            self._send_error_json(400, "INVALID_REQUEST", "JSON body must be an object.")
            return None
        return decoded

    def do_OPTIONS(self) -> None:  # noqa: N802
        origin = self.headers.get("Origin")
        if origin and origin not in ALLOWED_CORS_ORIGINS:
            self._send_error_json(
                403,
                "CORS_ORIGIN_FORBIDDEN",
                f"Origin '{origin}' is not in the ScholarDesk loopback/Tauri allowlist.",
            )
            return
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self._apply_cors_headers()
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        try:
            self._dispatch_get()
        except Exception as exc:
            logger.exception("Unhandled GET error on %s", self.path)
            self._send_error_json(500, "INTERNAL_ERROR", f"Internal server error ({type(exc).__name__}).")

    def do_POST(self) -> None:  # noqa: N802
        try:
            self._dispatch_post()
        except Exception as exc:
            logger.exception("Unhandled POST error on %s", self.path)
            self._send_error_json(500, "INTERNAL_ERROR", f"Internal server error ({type(exc).__name__}).")

    def do_DELETE(self) -> None:  # noqa: N802
        try:
            self._dispatch_delete()
        except Exception as exc:
            logger.exception("Unhandled DELETE error on %s", self.path)
            self._send_error_json(500, "INTERNAL_ERROR", f"Internal server error ({type(exc).__name__}).")

    def _dispatch_delete(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        segments = [seg for seg in path.split("/") if seg]
        if len(segments) == 2 and segments[0] == "sessions":
            self._handle_delete_session(urllib.parse.unquote(segments[1]))
            return
        if len(segments) == 3 and segments[0] == "chat" and segments[1] == "sessions":
            self._handle_delete_chat_session(urllib.parse.unquote(segments[2]))
            return
        self._send_error_json(
            405,
            "METHOD_NOT_ALLOWED",
            "HTTP DELETE is forbidden. HardDelete is unrepresentable in ScholarDesk.",
        )

    def do_PUT(self) -> None:  # noqa: N802
        self._send_error_json(405, "METHOD_NOT_ALLOWED", "HTTP PUT is not supported.")

    def do_PATCH(self) -> None:  # noqa: N802
        try:
            self._dispatch_patch()
        except Exception as exc:
            logger.exception("Unhandled PATCH error on %s", self.path)
            self._send_error_json(500, "INTERNAL_ERROR", f"Internal server error ({type(exc).__name__}).")

    def _dispatch_patch(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        segments = [seg for seg in path.split("/") if seg]
        if len(segments) == 3 and segments[0] == "chat" and segments[1] == "sessions":
            self._handle_rename_chat_session(urllib.parse.unquote(segments[2]))
            return
        self._send_error_json(405, "METHOD_NOT_ALLOWED", "HTTP PATCH is not supported.")

    def _dispatch_get(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        params = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)

        if path == "/health":
            self._handle_health()
            return
        if path == "/models/catalog":
            self._handle_models_catalog(params)
            return
        if path == "/chat/sessions":
            self._handle_list_chat_sessions(params)
            return
        if path.startswith("/chat/sessions/"):
            segments = [seg for seg in path.split("/") if seg]
            if len(segments) == 3 and segments[0] == "chat" and segments[1] == "sessions":
                self._handle_get_chat_session(urllib.parse.unquote(segments[2]))
                return
        if path == "/index/status":
            self._handle_index_status()
            return
        if path == "/triage/status":
            self._handle_triage_status()
            return
        if path.startswith("/ask/status/") or path.startswith("/ask/jobs/"):
            segments = [seg for seg in path.split("/") if seg]
            if len(segments) == 3 and segments[0] == "ask" and segments[1] in ("status", "jobs"):
                self._handle_ask_status(urllib.parse.unquote(segments[2]))
                return
        if path == "/topics":
            self._handle_list_topics()
            return
        if path == "/taxonomy":
            self._handle_get_taxonomy()
            return
        if path == "/file-ops/history":
            self._handle_file_ops_history(params)
            return
        if path == "/sessions":
            self._handle_list_sessions(params)
            return
        if path.startswith("/sessions/"):
            self._handle_get_session(path)
            return
        if path == "/evals":
            self._handle_list_evals(params)
            return
        if path == "/evals/latest":
            self._handle_latest_eval()
            return
        if path == "/documents/page":
            self._handle_document_page(params)
            return

        self._send_error_json(404, "NOT_FOUND", f"Unknown endpoint: {path}")

    def _dispatch_post(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"

        if path == "/chat/sessions":
            self._handle_create_chat_session()
            return
        if path == "/search":
            self._handle_search()
            return
        if path == "/ask":
            self._handle_ask(force_async=False)
            return
        if path == "/ask/stream":
            self._handle_ask_stream()
            return
        if path == "/ask/jobs":
            self._handle_ask(force_async=True)
            return
        if path.startswith("/ask/cancel/"):
            segments = [seg for seg in path.split("/") if seg]
            if len(segments) == 3 and segments[0] == "ask" and segments[1] == "cancel":
                self._handle_ask_cancel(urllib.parse.unquote(segments[2]))
                return
        if path.startswith("/ask/jobs/") and path.endswith("/cancel"):
            segments = [seg for seg in path.split("/") if seg]
            if len(segments) == 4 and segments[0] == "ask" and segments[1] == "jobs" and segments[3] == "cancel":
                self._handle_ask_cancel(urllib.parse.unquote(segments[2]))
                return
        if path == "/ask/supplement-local":
            self._handle_ask_supplement_local()
            return
        if path == "/web/preview":
            self._handle_web_preview()
            return
        if path == "/web/supplement":
            self._handle_web_supplement()
            return
        if path == "/inbox/save-note":
            self._handle_save_inbox_note()
            return
        if path == "/index":
            self._handle_index()
            return
        if path == "/index/cancel":
            self._handle_index_cancel()
            return
        if path == "/triage/preview":
            self._handle_triage_preview()
            return
        if path == "/triage/cancel":
            self._handle_triage_cancel()
            return
        if path == "/triage/approve":
            self._handle_triage_approve()
            return
        if path == "/triage/execute":
            self._handle_triage_execute()
            return
        if path == "/triage/undo":
            self._handle_triage_undo()
            return

        self._send_error_json(404, "NOT_FOUND", f"Unknown endpoint: {path}")

    def _handle_health(self) -> None:
        srv = self.server
        is_indexing = srv.is_indexing_active()
        is_triage = srv.is_triage_active()
        is_ask = srv.is_ask_active()
        vault_ready = srv.vault_root.is_dir()
        lancedb_ready = srv.lancedb_dir.exists()
        if is_indexing or is_triage or is_ask:
            # Never block /health on SQLite writes, LanceDB mutations, or LLM probes during background jobs.
            db_ready = srv.db_path.is_file()
            doc_count = srv._cached_doc_count
            chunk_count = srv._cached_chunk_count
            llm_ready = srv.refresh_llm_ready_async(ttl_seconds=LLM_HEALTH_BUSY_CACHE_TTL_SECONDS)
        else:
            db_ready = _check_db_readable(srv.db_path)
            llm_ready = srv.refresh_llm_ready_async(ttl_seconds=LLM_HEALTH_IDLE_CACHE_TTL_SECONDS)
            doc_count = _count_db_documents(srv.db_path) if db_ready else 0
            if lancedb_ready:
                try:
                    chunk_count = srv.retriever.count_chunks()
                except Exception:
                    chunk_count = srv._cached_chunk_count
            else:
                chunk_count = 0
            srv._cached_doc_count = doc_count
            srv._cached_chunk_count = chunk_count

        self._send_json(
            200,
            {
                "ask_running": is_ask,
                "chunk_count": chunk_count,
                "db_path": str(srv.db_path),
                "db_ready": db_ready,
                "document_count": doc_count,
                "inbox_dir": str(srv.inbox_dir),
                "indexing": is_indexing,
                "lancedb_dir": str(srv.lancedb_dir),
                "lancedb_ready": lancedb_ready,
                "llm_ready": llm_ready,
                "llm_url": srv.llm_url,
                "max_web_fetches_per_session": srv.web_fetcher.quota.max_per_session,
                "ok": True,
                "status": "ok" if (db_ready and vault_ready) else "degraded",
                "vault_ready": vault_ready,
                "vault_root": str(srv.vault_root),
                "web_fetch_enabled": srv.web_fetcher.enabled,
                "web_fetch_unlimited": srv.web_fetcher.quota.max_per_session is None,
            },
        )

    def _handle_list_topics(self) -> None:
        topics: set[str] = set()
        for subject in self.server.retriever.list_subjects():
            cleaned = subject.strip()
            if cleaned and cleaned.casefold() != ALL_VAULT_SUBJECT:
                topics.add(cleaned)

        if self.server.db_path.is_file():
            conn = connect_ro(self.server.db_path)
            try:
                for row in conn.execute("SELECT DISTINCT subject FROM documents WHERE subject != ''").fetchall():
                    cleaned = str(row["subject"]).strip()
                    if cleaned and cleaned.casefold() != ALL_VAULT_SUBJECT:
                        topics.add(cleaned)
                for row in conn.execute("SELECT DISTINCT subject FROM study_sessions WHERE subject != ''").fetchall():
                    cleaned = str(row["subject"]).strip()
                    if cleaned and cleaned.casefold() != ALL_VAULT_SUBJECT:
                        topics.add(cleaned)
            except sqlite3.Error:
                pass
            finally:
                conn.close()

        self._send_json(
            200,
            {
                "ok": True,
                "topics": sorted(topics),
            },
        )

    def _handle_get_taxonomy(self) -> None:
        self._send_json(
            200,
            {
                "domains": export_grouped_taxonomy(),
                "ok": True,
                "total_topics": len(UNIVERSAL_TOPIC_DEFINITIONS),
                "version": TAXONOMY_VERSION,
            },
        )

    def _handle_file_ops_history(self, params: dict[str, list[str]]) -> None:
        try:
            limit = _parse_positive_int_query(params, "limit", 20)
        except ValueError as exc:
            self._send_error_json(400, "INVALID_REQUEST", str(exc))
            return

        if not self.server.db_path.is_file():
            self._send_json(200, {"ok": True, "operations": []})
            return

        conn = connect_ro(self.server.db_path)
        try:
            rows = conn.execute(
                """
                SELECT
                    op_id,
                    file_sha256,
                    op_type,
                    src_rel_path,
                    dst_rel_path,
                    lean_verdict,
                    human_approved,
                    status,
                    error_detail,
                    created_at,
                    completed_at
                FROM file_ops_log
                ORDER BY rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        except sqlite3.Error as exc:
            self._send_error_json(400, "INVALID_REQUEST", str(exc))
            return
        finally:
            conn.close()

        operations = [
            {
                "completed_at": row["completed_at"],
                "created_at": str(row["created_at"]),
                "dst_rel_path": str(row["dst_rel_path"]),
                "error_detail": row["error_detail"],
                "file_sha256": str(row["file_sha256"]),
                "human_approved": bool(row["human_approved"]),
                "lean_verdict": str(row["lean_verdict"]),
                "op_id": str(row["op_id"]),
                "op_type": str(row["op_type"]),
                "src_rel_path": str(row["src_rel_path"]),
                "status": str(row["status"]),
            }
            for row in rows
        ]
        self._send_json(200, {"ok": True, "operations": operations})

    def _handle_index_status(self) -> None:
        self._send_json(200, self.server.get_index_status_snapshot())

    def _handle_index_cancel(self) -> None:
        self._drain_optional_body()
        self._send_json(200, self.server.request_index_cancel())

    def _handle_index(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        try:
            req = IndexRequest.model_validate(body)
        except ValidationError as exc:
            self._send_error_json(400, "INVALID_REQUEST", _format_validation_error(exc))
            return

        if not self.server.db_path.is_file():
            self._send_error_json(
                503,
                "DB_NOT_INITIALIZED",
                "SQLite database is not initialized. Run 'sdesk init' first.",
            )
            return

        if req.async_mode:
            job_id, already_running = self.server.start_index_job_async(req)
            payload: dict[str, Any] = {
                "job_id": job_id,
                "ok": True,
                "running": True,
                "status": "running",
            }
            if already_running:
                payload["already_running"] = True
            self._send_json(202, payload)
            return

        sync_job_id = f"idx_{uuid.uuid4().hex[:12]}"
        try:
            result = self.server._run_index_pipeline(req, job_id=sync_job_id, raise_on_error=True)
        except VaultJailViolation as exc:
            self._send_error_json(403, exc.code, str(exc))
            return
        except FileNotFoundError as exc:
            self._send_error_json(404, "FILE_NOT_FOUND", str(exc))
            return
        except LlamaRuntimeError as exc:
            self._send_error_json(503, "LOCAL_EMBEDDER_UNAVAILABLE", str(exc))
            return
        except ValueError as exc:
            self._send_error_json(400, "INVALID_REQUEST", str(exc))
            return

        self._send_json(200, result)

    def _handle_list_sessions(self, params: dict[str, list[str]]) -> None:
        try:
            limit = _parse_positive_int_query(params, "limit", 20)
        except ValueError as exc:
            self._send_error_json(400, "INVALID_REQUEST", str(exc))
            return

        subject: str | None = None
        if "subject" in params or "topic" in params:
            raw_subject = params["subject"][0] if "subject" in params else params["topic"][0]
            if not raw_subject.strip():
                self._send_error_json(
                    400,
                    "SUBJECT_FILTER_REQUIRED",
                    "Query parameter 'subject' (or 'topic') must be non-empty when provided.",
                )
                return
            subject = raw_subject.strip()

        if not self.server.db_path.is_file():
            self._send_json(200, {"ok": True, "sessions": []})
            return

        store = StudySessionStore(self.server.db_path)
        try:
            sessions = store.list_sessions(subject=subject, limit=limit)
        except SubjectFilterRequiredError as exc:
            self._send_error_json(400, exc.code, str(exc))
            return
        except (ValueError, sqlite3.Error) as exc:
            self._send_error_json(400, "INVALID_REQUEST", str(exc))
            return

        self._send_json(
            200,
            {
                "ok": True,
                "sessions": [s.model_dump() for s in sessions],
            },
        )

    def _handle_get_session(self, path: str) -> None:
        segments = [seg for seg in path.split("/") if seg]
        if len(segments) == 2 and segments[0] == "sessions":
            session_id = urllib.parse.unquote(segments[1])
        elif len(segments) == 3 and segments[0] == "sessions" and segments[2] == "messages":
            session_id = urllib.parse.unquote(segments[1])
        else:
            self._send_error_json(404, "NOT_FOUND", f"Unknown endpoint: {path}")
            return

        if not self.server.db_path.is_file():
            self._send_error_json(404, "SESSION_NOT_FOUND", f"Study session not found: {session_id}")
            return

        store = StudySessionStore(self.server.db_path)
        session = store.get_session(session_id)
        if session is None:
            self._send_error_json(404, "SESSION_NOT_FOUND", f"Study session not found: {session_id}")
            return

        messages = store.get_messages(session.session_id)
        self._send_json(
            200,
            {
                "messages": [m.model_dump() for m in messages],
                "ok": True,
                "session": session.model_dump(),
                "session_id": session.session_id,
            },
        )

    def _handle_delete_session(self, session_id: str) -> None:
        cleaned_id = session_id.strip()
        if not cleaned_id or "\x00" in cleaned_id:
            self._send_error_json(400, "INVALID_REQUEST", "Session ID must be non-empty.")
            return
        if not self.server.db_path.is_file():
            self._send_error_json(404, "SESSION_NOT_FOUND", f"Study session not found: {cleaned_id}")
            return

        store = StudySessionStore(self.server.db_path)
        try:
            deleted = store.delete_session(cleaned_id)
        except ValueError as exc:
            self._send_error_json(400, "INVALID_REQUEST", str(exc))
            return
        if not deleted:
            self._send_error_json(404, "SESSION_NOT_FOUND", f"Study session not found: {cleaned_id}")
            return

        self._send_json(
            200,
            {
                "deleted": True,
                "ok": True,
                "session_id": cleaned_id,
            },
        )

    def _handle_models_catalog(self, params: dict[str, list[str]]) -> None:
        raw_models_dir = params.get("models_dir", [None])[0]
        raw_active_path = params.get("active_model_path", [None])[0]

        primary_dir = (
            Path(raw_models_dir.strip()).expanduser().resolve(strict=False)
            if isinstance(raw_models_dir, str) and raw_models_dir.strip()
            else (self.server.models_dir or default_user_models_dir())
        )
        extra_dirs: list[Path] = []
        if self.server.models_dir is not None:
            extra_dirs.append(self.server.models_dir)
        vault_sibling_models = (self.server.vault_root.parent / "models").resolve(strict=False)
        extra_dirs.append(vault_sibling_models)
        extra_dirs.append(default_user_models_dir())

        active_model_path = (
            raw_active_path.strip()
            if isinstance(raw_active_path, str) and raw_active_path.strip()
            else self.server.active_model_path
        )
        catalog = build_model_catalog(
            models_dir=primary_dir,
            extra_search_dirs=extra_dirs,
            active_model_path=active_model_path,
        )
        self._send_json(200, catalog.model_dump())

    def _handle_list_chat_sessions(self, params: dict[str, list[str]]) -> None:
        try:
            limit = _parse_positive_int_query(params, "limit", 50)
        except ValueError as exc:
            self._send_error_json(400, "INVALID_REQUEST", str(exc))
            return

        if not self.server.db_path.is_file():
            self._send_json(200, {"ok": True, "sessions": []})
            return

        store = ChatSessionStore(self.server.db_path)
        sessions = store.list_sessions(limit=limit)
        self._send_json(
            200,
            {
                "ok": True,
                "sessions": [s.model_dump() for s in sessions],
            },
        )

    def _handle_create_chat_session(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        try:
            req = CreateChatSessionRequest.model_validate(body)
        except ValidationError as exc:
            self._send_error_json(400, "INVALID_REQUEST", _format_validation_error(exc))
            return

        if not self.server.db_path.is_file():
            self._send_error_json(
                503,
                "DB_NOT_INITIALIZED",
                "SQLite database is not initialized. Run 'sdesk init' first.",
            )
            return

        store = ChatSessionStore(self.server.db_path)
        title = req.title.strip() if req.title and req.title.strip() else DEFAULT_CHAT_TITLE
        subject = req.subject.strip() if req.subject and req.subject.strip() else ALL_VAULT_SUBJECT
        try:
            created = store.create_session(title=title, subject=subject)
        except ValueError as exc:
            self._send_error_json(400, "INVALID_REQUEST", str(exc))
            return
        self._send_json(
            201,
            {
                "ok": True,
                "session": created.model_dump(),
            },
        )

    def _handle_get_chat_session(self, session_id: str) -> None:
        cleaned_id = session_id.strip()
        if not cleaned_id or "\x00" in cleaned_id:
            self._send_error_json(400, "INVALID_REQUEST", "Session ID must be non-empty.")
            return
        if not self.server.db_path.is_file():
            self._send_error_json(404, "SESSION_NOT_FOUND", f"Chat session not found: {cleaned_id}")
            return

        store = ChatSessionStore(self.server.db_path)
        session = store.get_session(cleaned_id)
        if session is None:
            self._send_error_json(404, "SESSION_NOT_FOUND", f"Chat session not found: {cleaned_id}")
            return
        messages = store.get_messages(session.id)
        self._send_json(
            200,
            {
                "messages": [m.model_dump() for m in messages],
                "ok": True,
                "session": session.model_dump(),
                "session_id": session.id,
            },
        )

    def _handle_rename_chat_session(self, session_id: str) -> None:
        cleaned_id = session_id.strip()
        if not cleaned_id or "\x00" in cleaned_id:
            self._send_error_json(400, "INVALID_REQUEST", "Session ID must be non-empty.")
            return
        body = self._read_json_body()
        if body is None:
            return
        try:
            req = RenameChatSessionRequest.model_validate(body)
        except ValidationError as exc:
            self._send_error_json(400, "INVALID_REQUEST", _format_validation_error(exc))
            return
        if not self.server.db_path.is_file():
            self._send_error_json(404, "SESSION_NOT_FOUND", f"Chat session not found: {cleaned_id}")
            return

        store = ChatSessionStore(self.server.db_path)
        try:
            updated = store.rename_session(cleaned_id, req.title)
        except ValueError as exc:
            self._send_error_json(400, "INVALID_REQUEST", str(exc))
            return
        if updated is None:
            self._send_error_json(404, "SESSION_NOT_FOUND", f"Chat session not found: {cleaned_id}")
            return
        self._send_json(
            200,
            {
                "ok": True,
                "session": updated.model_dump(),
            },
        )

    def _handle_delete_chat_session(self, session_id: str) -> None:
        cleaned_id = session_id.strip()
        if not cleaned_id or "\x00" in cleaned_id:
            self._send_error_json(400, "INVALID_REQUEST", "Session ID must be non-empty.")
            return
        if not self.server.db_path.is_file():
            self._send_error_json(404, "SESSION_NOT_FOUND", f"Chat session not found: {cleaned_id}")
            return

        store = ChatSessionStore(self.server.db_path)
        try:
            deleted = store.delete_session(cleaned_id)
        except ValueError as exc:
            self._send_error_json(400, "INVALID_REQUEST", str(exc))
            return
        if not deleted:
            self._send_error_json(404, "SESSION_NOT_FOUND", f"Chat session not found: {cleaned_id}")
            return
        self._send_json(
            200,
            {
                "deleted": True,
                "ok": True,
                "session_id": cleaned_id,
            },
        )

    def _handle_list_evals(self, params: dict[str, list[str]]) -> None:
        try:
            limit = _parse_positive_int_query(params, "limit", 20)
        except ValueError as exc:
            self._send_error_json(400, "INVALID_REQUEST", str(exc))
            return

        if not self.server.db_path.is_file():
            self._send_json(200, {"ok": True, "runs": []})
            return

        runs = list_eval_runs(self.server.db_path, limit=limit)
        self._send_json(
            200,
            {
                "ok": True,
                "runs": [r.model_dump() for r in runs],
            },
        )

    def _handle_latest_eval(self) -> None:
        if not self.server.db_path.is_file():
            self._send_json(200, {"latest": None, "ok": True})
            return

        runs = list_eval_runs(self.server.db_path, limit=1)
        self._send_json(
            200,
            {
                "latest": runs[0].model_dump() if runs else None,
                "ok": True,
            },
        )

    def _handle_document_page(self, params: dict[str, list[str]]) -> None:
        """Vault-confined read-only page extractor (`GET /documents/page?path=<rel_path>&page=<int>`)."""
        raw_path_list = params.get("path")
        raw_path = raw_path_list[0].strip() if raw_path_list else ""
        if not raw_path:
            self._send_error_json(400, "INVALID_REQUEST", "Query parameter 'path' is required.")
            return

        raw_page_list = params.get("page")
        raw_page = raw_page_list[0].strip() if raw_page_list else "1"
        try:
            page_num = int(raw_page)
        except ValueError:
            self._send_error_json(400, "INVALID_REQUEST", "Query parameter 'page' must be a positive integer.")
            return
        if page_num < 1:
            self._send_error_json(400, "INVALID_REQUEST", "Query parameter 'page' must be >= 1.")
            return

        vault = self.server.file_ops.vault
        try:
            resolved = vault.resolve_path(raw_path)
            norm_rel = vault.to_rel_path(resolved)
        except VaultJailViolation as exc:
            self._send_error_json(403, exc.code, str(exc))
            return

        if not resolved.is_file():
            self._send_error_json(404, "FILE_NOT_FOUND", f"Vault file not found: {norm_rel}")
            return

        try:
            page_text, total_pages, doc_title = extract_single_page(resolved, page_num)
        except IndexError as exc:
            self._send_error_json(404, "PAGE_NOT_FOUND", str(exc))
            return
        except UNREADABLE_DOCUMENT_ERRORS as exc:
            self._send_error_json(422, "UNREADABLE_DOCUMENT", format_unreadable_file_reason(exc))
            return

        self._send_json(
            200,
            {
                "filename": resolved.name,
                "local_path": str(resolved),
                "ok": True,
                "page": page_num,
                "rel_path": norm_rel,
                "text": page_text,
                "title": doc_title,
                "total_pages": total_pages,
            },
        )

    def _handle_search(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        try:
            req = SearchRequest.model_validate(body)
        except ValidationError as exc:
            self._send_error_json(400, "INVALID_REQUEST", _format_validation_error(exc))
            return

        cleaned_subject, err = _resolve_subject_or_topic(req.subject, req.topic)
        if err is not None or cleaned_subject is None:
            status_code, code, message = err or (400, "SUBJECT_FILTER_REQUIRED", "Missing subject.")
            self._send_error_json(status_code, code, message)
            return

        try:
            hits = self.server.retriever.search(
                req.query,
                subject=cleaned_subject,
                top_k=req.top_k,
                doc_type=req.doc_type,
                reranker=self.server.reranker,
            )
        except SubjectFilterRequiredError as exc:
            self._send_error_json(400, exc.code, str(exc))
            return
        except LlamaRuntimeError as exc:
            self._send_error_json(503, "LOCAL_EMBEDDER_UNAVAILABLE", str(exc))
            return

        self._send_json(
            200,
            {
                "hits": [h.model_dump() for h in hits],
                "ok": True,
                "subject": cleaned_subject,
            },
        )

    def _handle_ask_status(self, job_id: str) -> None:
        cleaned = job_id.strip()
        if not cleaned:
            self._send_error_json(400, "INVALID_REQUEST", "Job ID must be non-empty.")
            return
        snap = self.server.get_ask_job_snapshot(cleaned)
        if snap is None:
            self._send_error_json(404, "JOB_NOT_FOUND", f"Ask job not found: {cleaned}")
            return
        self._send_json(200, snap)

    def _handle_ask_cancel(self, job_id: str) -> None:
        self._drain_optional_body()
        cleaned = job_id.strip()
        if not cleaned:
            self._send_error_json(400, "INVALID_REQUEST", "Job ID must be non-empty.")
            return
        res = self.server.request_ask_cancel(cleaned)
        if res is None:
            self._send_error_json(404, "JOB_NOT_FOUND", f"Ask job not found: {cleaned}")
            return
        self._send_json(200, res)

    def _start_sse_response(self) -> None:
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self._apply_cors_headers()
        self.end_headers()

    def _emit_sse(self, event_name: str, data: dict[str, Any]) -> bool:
        frame = (
            f"event: {event_name}\n"
            f"data: {json.dumps(data, sort_keys=True, ensure_ascii=False)}\n\n"
        ).encode()
        try:
            self.wfile.write(frame)
            self.wfile.flush()
            return True
        except OSError:
            return False

    @staticmethod
    def _hits_to_citations(hits: Sequence[RetrievalHit]) -> list[Citation]:
        citations: list[Citation] = []
        for hit in hits:
            clean_lines = [
                ln.strip()
                for ln in hit.text.splitlines()
                if ln.strip() and not ln.strip().startswith("[File:")
            ]
            excerpt_src = " ".join(clean_lines) if clean_lines else hit.text.strip()
            quote = excerpt_src[:240].strip() or hit.filename
            citations.append(
                Citation(
                    chunk_id=hit.chunk_id,
                    filename=hit.filename,
                    rel_path=hit.rel_path,
                    page_number=hit.page_start,
                    page_start=hit.page_start,
                    page_end=hit.page_end,
                    quote_span=quote,
                )
            )
        return citations

    def _handle_ask_stream(self) -> None:
        """End-to-end SSE streaming Q&A endpoint with Fast-Path Vault citations and idle-token timeout.

        Emits:
        1. `event: sources` — emitted immediately after Hybrid RAG (< 200ms) or Semantic Cache hit.
        2. `event: token`   — live Markdown deltas (`{"delta": "..."}`) with 20s idle-token timeout.
        3. `event: done`    — complete verified `QAResponse` payload after SQLite persistence.
        """
        t0 = time.perf_counter()
        body = self._read_json_body()
        if body is None:
            return
        try:
            req = AskRequest.model_validate(body)
        except ValidationError as exc:
            self._send_error_json(400, "INVALID_REQUEST", _format_validation_error(exc))
            return

        cleaned_subject, err = _resolve_subject_or_topic(req.subject, req.topic)
        if err is not None or cleaned_subject is None:
            status_code, code, message = err or (400, "SUBJECT_FILTER_REQUIRED", "Missing subject.")
            self._send_error_json(status_code, code, message)
            return

        target_llm_url = self.server.llm_url
        if req.llm_url is not None:
            try:
                target_llm_url = validate_loopback_url(req.llm_url)
            except LoopbackOnlyError as exc:
                self._send_error_json(400, exc.code, str(exc))
                return

        chat_session_id: str | None = None
        history: list[tuple[str, str]] | None = None
        rolling_summary: str | None = None

        if self.server.db_path.is_file():
            chat_store = ChatSessionStore(self.server.db_path)
            if req.session_id:
                existing_chat = chat_store.get_session(req.session_id)
                if existing_chat is not None:
                    chat_session_id = existing_chat.id
                    memory = chat_store.build_memory(
                        existing_chat.id,
                        max_turns=DEFAULT_MEMORY_MAX_TURNS,
                        max_chars=DEFAULT_MEMORY_MAX_CHARS,
                    )
                    if memory.recent_turns:
                        history = list(memory.recent_turns)
                    if memory.rolling_summary:
                        rolling_summary = memory.rolling_summary
                else:
                    created_chat = chat_store.create_session(
                        title=DEFAULT_CHAT_TITLE,
                        subject=cleaned_subject,
                        session_id=req.session_id,
                    )
                    chat_session_id = created_chat.id

        if not history and req.history:
            raw_turns: list[tuple[str, str]] = []
            for turn in req.history:
                raw_turns.append(("user", turn.question))
                raw_turns.append(("assistant", turn.answer))
            bounded = bound_conversation_history(raw_turns)
            if bounded:
                history = bounded

        threshold_x1000 = (
            req.min_threshold_x1000
            if req.min_threshold_x1000 is not None
            else self.server.min_threshold_x1000
        )

        self._start_sse_response()

        def _persist_chat(norm_q: str, payload_dict: dict[str, Any]) -> str | None:
            if not self.server.db_path.is_file():
                return chat_session_id
            store = ChatSessionStore(self.server.db_path)
            effective_id = chat_session_id or payload_dict.get("session_id")
            if not effective_id:
                effective_id = store.create_session(
                    title=DEFAULT_CHAT_TITLE,
                    subject=cleaned_subject,
                ).id
            elif store.get_session(str(effective_id)) is None:
                store.create_session(
                    title=DEFAULT_CHAT_TITLE,
                    subject=cleaned_subject,
                    session_id=str(effective_id),
                )
            payload_dict["session_id"] = str(effective_id)
            store.record_turn(
                str(effective_id),
                raw_question=req.question,
                normalized_question=norm_q,
                assistant_content=_extract_effective_assistant_text(payload_dict),
                response_payload=payload_dict,
                auto_title_if_default=True,
            )
            return str(effective_id)

        # 1. Semantic Cache Fast-Path (< 100 ms) for standalone queries
        should_cache = (
            bool(req.use_cache)
            and not bool(history)
            and not bool(rolling_summary and rolling_summary.strip())
        )
        vault_epoch = self.server.current_vault_epoch()
        semantic_zone = self.server.build_semantic_cache_zone(
            subject=cleaned_subject,
            mode=req.mode,
            top_k=req.top_k,
            agentic=req.agentic,
            auto_supplement=req.auto_supplement,
            min_threshold_x1000=threshold_x1000,
        )
        cache_key = self.server.build_qa_cache_key(
            question=req.question,
            subject=cleaned_subject,
            mode=req.mode,
            top_k=req.top_k,
            agentic=req.agentic,
            auto_supplement=req.auto_supplement,
            min_threshold_x1000=threshold_x1000,
            history=history,
        )
        if should_cache:
            sem_hit = self.server.lookup_semantic_cache(
                query_hash=cache_key,
                query_text=req.question,
                vault_epoch=vault_epoch,
                zone=semantic_zone,
            )
            if sem_hit is not None:
                cached_payload, cached_sources = sem_hit
                cached_payload["cache_hit"] = True
                cached_payload["cached"] = True
                cached_payload["elapsed_ms"] = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
                cached_norm = str(cached_payload.get("normalized_question") or req.question)
                self._emit_sse(
                    "sources",
                    {
                        "cached": True,
                        "normalized_question": cached_norm,
                        "query_rewritten": bool(cached_payload.get("query_rewritten")),
                        "raw_question": req.question,
                        "retrieved_count": int(cached_payload.get("retrieved_count", len(cached_sources))),
                        "sources": cached_sources,
                    },
                )
                cached_text = _extract_effective_assistant_text(cached_payload)
                if cached_text:
                    self._emit_sse("token", {"delta": cached_text, "zone": "cached"})
                if chat_session_id is not None or req.save_session:
                    _persist_chat(cached_norm, cached_payload)
                self._emit_sse("done", cached_payload)
                return

        # 2. Tier 1 Query Normalizer + Tier 3-5 Hybrid RAG Retrieval
        norm_result = normalize_query(
            req.question,
            llm_url=target_llm_url,
            enable_llm=True,
            history=history,
            rolling_summary=rolling_summary,
        )
        effective_question = norm_result.normalized_question or req.question
        outbound_web_query = norm_result.web_search_query or effective_question
        normalize_ms = norm_result.normalize_ms

        t_ret0 = time.perf_counter()
        hits = self.server.reranking_retriever.search(
            effective_question,
            subject=cleaned_subject,
            top_k=req.top_k,
            search_keywords=norm_result.search_keywords or None,
        )
        vault_ret_ms = max(0, int(round((time.perf_counter() - t_ret0) * 1000.0)))
        fast_citations = self._hits_to_citations(hits)
        fast_sources_dicts = [c.model_dump() for c in fast_citations]

        # Fast-Path UI: emit Vault citation cards IMMEDIATELY (< 200ms) before any LLM token generation!
        if not self._emit_sse(
            "sources",
            {
                "cached": False,
                "normalized_question": effective_question,
                "query_rewritten": norm_result.query_rewritten,
                "raw_question": req.question,
                "retrieval_ms": vault_ret_ms,
                "retrieved_count": len(hits),
                "search_keywords": norm_result.search_keywords,
                "sources": fast_sources_dicts,
            },
        ):
            return

        # 3. Tier 5 Early Refusal Check
        lean_verifier = LeanGroundingVerifier(
            kernel_path=self.server.kernel_path,
            min_threshold_x1000=threshold_x1000,
        )
        min_rerank_thr = min(DEFAULT_EARLY_REFUSAL_THRESHOLD, threshold_x1000 / 1000.0)
        gate = GroundingGate(
            min_rerank_threshold=min_rerank_thr,
            external_verifier=lean_verifier,
        )
        if req.mode == "hybrid":
            retrieval_ok, retrieval_reason = _check_hybrid_vault_relevance(
                effective_question,
                hits,
                min_score_threshold=gate.min_score_threshold,
                min_threshold_x1000=gate.effective_min_threshold_x1000(),
            )
            top_rrf = max((h.rrf_score for h in hits), default=0.0)
        else:
            retrieval_ok, top_rrf, retrieval_reason = gate.check_retrieval(hits)

        retrieved_chunk_ids = [h.chunk_id for h in hits]
        web_supplement: WebSupplementResponse | None = None
        local_supplement: LocalSupplementResponse | None = None
        zone3_source: Literal["none", "web", "local_offline_fallback"] = "none"
        zone3_fallback_reason: str | None = None
        search_ms = 0
        deep_fetch_ms = 0
        llm_ms = 0
        cycles_used = 0

        if retrieval_ok:
            # Grounded Vault streaming path
            t_llm0 = time.perf_counter()
            cycles_used = 1
            chunks_acc: list[str] = []
            try:
                for delta in stream_grounded_vault_answer(
                    subject=cleaned_subject,
                    question=effective_question,
                    hits=hits,
                    llm_url=target_llm_url,
                    history=history,
                    rolling_summary=rolling_summary,
                    idle_timeout_seconds=DEFAULT_STREAM_IDLE_TIMEOUT_SECONDS,
                ):
                    chunks_acc.append(delta)
                    if not self._emit_sse("token", {"delta": delta, "zone": "vault"}):
                        return
            except LlamaRuntimeError as exc:
                self._emit_sse("error", {"code": "LLM_STREAM_ERROR", "error": str(exc), "ok": False})
                return

            llm_ms = max(0, int(round((time.perf_counter() - t_llm0) * 1000.0)))
            raw_md = "".join(chunks_acc).strip()
            canonical_md = _canonicalize_inline_citations(raw_md, fast_citations)

            # Determine cited subset (or attach retrieved top citation if inline marker present)
            matched_cits = [
                cit
                for cit in fast_citations
                if f"[{cit.filename} - Page {cit.page_start}]".lower() in canonical_md.lower()
            ]
            active_cits = matched_cits if matched_cits else fast_citations[: min(3, len(fast_citations))]
            if active_cits and not matched_cits and canonical_md:
                tag = f"[{active_cits[0].filename} - Page {active_cits[0].page_start}]"
                canonical_md = f"{canonical_md} {tag}"

            top_conf = max(
                (h.rerank_score if h.rerank_score is not None else min(0.9, h.rrf_score * 25.0))
                for h in hits
            )
            candidate_answer = GroundedAnswer(
                answer_markdown=canonical_md or "No grounded answer generated.",
                citations=active_cits,
                confidence=min(1.0, max(0.0, float(top_conf))),
                refusal_reason=None,
                status="GROUNDED",
                subject=cleaned_subject,
            )
            ok_lean, lean_reason = lean_verifier(candidate_answer, hits)
            if ok_lean:
                final_answer = candidate_answer
            else:
                final_answer = _build_refusal_answer(
                    subject=cleaned_subject,
                    reason=lean_reason or "Lean GroundingKernel refused streamed answer",
                )
        else:
            # Early refusal short-circuit (0 Vault LLM calls)
            final_answer = _build_refusal_answer(
                subject=cleaned_subject,
                reason=retrieval_reason or "insufficient_evidence",
            )
            if req.mode == "strict":
                self._emit_sse("token", {"delta": final_answer.answer_markdown, "zone": "refused"})
            elif req.mode == "hybrid" and req.auto_supplement:
                # Stream Zone 3 (Web-First -> Local AI Offline fallback)
                fallback_reason: str | None = None
                if self.server.web_fetcher.enabled:
                    t_web = time.perf_counter()
                    try:
                        sources, clean_query, web_timings = self.server.web_fetcher.search_auto_with_timings(
                            question=effective_question,
                            precomputed_query=outbound_web_query,
                            session_id=chat_session_id,
                        )
                        search_ms = int(web_timings.get("search_ms", 0))
                        deep_fetch_ms = int(web_timings.get("deep_fetch_ms", 0))
                    except Exception as exc:
                        sources = []
                        clean_query = ""
                        fallback_reason = (
                            f"Không thể tìm kiếm Web ({exc}) — tự động chuyển sang AI Local (Qwen · Offline)."
                        )

                    if sources:
                        t_llm0 = time.perf_counter()
                        web_chunks: list[str] = []
                        try:
                            for delta in stream_web_sources_locally(
                                question=effective_question,
                                missing_aspects=[],
                                sources=sources,
                                llm_url=target_llm_url,
                                history=history,
                                rolling_summary=rolling_summary,
                                idle_timeout_seconds=DEFAULT_STREAM_IDLE_TIMEOUT_SECONDS,
                            ):
                                web_chunks.append(delta)
                                if not self._emit_sse("token", {"delta": delta, "zone": "web"}):
                                    return
                        except LlamaRuntimeError as exc:
                            self._emit_sse("error", {"code": "LLM_STREAM_ERROR", "error": str(exc), "ok": False})
                            return
                        llm_ms = max(0, int(round((time.perf_counter() - t_llm0) * 1000.0)))
                        web_elapsed_ms = max(0, int(round((time.perf_counter() - t_web) * 1000.0)))
                        web_supplement = WebSupplementResponse(
                            label="WEB_EXTERNAL_UNVERIFIED",
                            sanitized_query=clean_query,
                            summary="".join(web_chunks).strip() or "Web summary unavailable.",
                            sources=sources,
                            deep_fetched_count=sum(1 for s in sources if s.deep_fetched),
                            remaining_quota=self.server.web_fetcher.quota.remaining(chat_session_id),
                            warning=WEB_EXTERNAL_WARNING_VI,
                            elapsed_ms=web_elapsed_ms,
                            search_ms=search_ms,
                            deep_fetch_ms=deep_fetch_ms,
                            llm_ms=llm_ms,
                        )
                        zone3_source = "web"
                    elif fallback_reason is None:
                        fallback_reason = (
                            "Tìm kiếm Web không trả về kết quả phù hợp — "
                            "tự động chuyển sang AI Local (Qwen · Offline)."
                        )
                else:
                    fallback_reason = (
                        "Tra cứu Web đang tắt trong cấu hình — tự động sử dụng AI Local (Qwen · Offline)."
                    )

                if web_supplement is None:
                    t_llm0 = time.perf_counter()
                    local_chunks: list[str] = []
                    try:
                        for delta in stream_local_unverified_supplement(
                            question=effective_question,
                            missing_aspects=[],
                            llm_url=target_llm_url,
                            history=history,
                            rolling_summary=rolling_summary,
                            idle_timeout_seconds=DEFAULT_STREAM_IDLE_TIMEOUT_SECONDS,
                        ):
                            local_chunks.append(delta)
                            if not self._emit_sse("token", {"delta": delta, "zone": "local"}):
                                return
                        llm_ms = max(0, int(round((time.perf_counter() - t_llm0) * 1000.0)))
                        local_supplement = LocalSupplementResponse(
                            label="UNVERIFIED_LOCAL_AI",
                            text="".join(local_chunks).strip() or "Local AI response unavailable.",
                            warning=LOCAL_UNVERIFIED_WARNING_VI,
                            elapsed_ms=llm_ms,
                        )
                        zone3_source = "local_offline_fallback"
                        zone3_fallback_reason = fallback_reason
                    except LlamaRuntimeError as exc:
                        self._emit_sse("error", {"code": "LLM_STREAM_ERROR", "error": str(exc), "ok": False})
                        return

        elapsed_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
        missing_aspects = analyze_missing_aspects(
            question=effective_question,
            answer=final_answer,
            hits=hits,
            agent_trace=None,
        )
        trace = QATrace(
            events=["hybrid_search", *(("llm_complete",) if cycles_used else ()), "grounding_gate"],
            subject=cleaned_subject,
            retrieved_chunk_ids=retrieved_chunk_ids,
            top_rrf_score=top_rrf,
            cycles_used=cycles_used,
            gate_verdict=final_answer.status,
        )
        response_model = QAResponse(
            answer=final_answer,
            retrieved_count=len(hits),
            session_id=chat_session_id,
            trace=trace,
            mode=req.mode,
            missing_aspects=missing_aspects,
            can_use_local_supplement=(req.mode == "hybrid")
            and (final_answer.status == "REFUSED" or len(missing_aspects) > 0),
            can_use_web_supplement=(req.mode == "hybrid")
            and self.server.web_fetcher.enabled
            and not is_high_confidence_grounded(final_answer, missing_aspects),
            remaining_web_quota=self.server.web_fetcher.quota.remaining(chat_session_id),
            web_supplement=web_supplement,
            local_supplement=local_supplement,
            zone3_source=zone3_source,
            zone3_fallback_reason=zone3_fallback_reason,
            cache_hit=False,
            cached=False,
            elapsed_ms=elapsed_ms,
            raw_question=req.question,
            normalized_question=effective_question,
            query_rewritten=norm_result.query_rewritten,
            normalize_ms=normalize_ms,
            stage_timings={
                "normalize_ms": normalize_ms,
                "vault_ms": vault_ret_ms,
                "search_ms": search_ms,
                "deep_fetch_ms": deep_fetch_ms,
                "llm_ms": llm_ms,
                "total_ms": elapsed_ms,
            },
        )
        done_payload = response_model.model_dump()
        resolved_sid = _persist_chat(effective_question, done_payload)
        done_payload["session_id"] = resolved_sid

        if should_cache:
            self.server.store_semantic_cache(
                query_hash=cache_key,
                normalized_query=effective_question,
                vault_epoch=vault_epoch,
                zone=semantic_zone,
                payload=done_payload,
                sources=fast_sources_dicts,
            )

        self._emit_sse("done", done_payload)

    def _handle_ask(self, *, force_async: bool = False) -> None:
        body = self._read_json_body()
        if body is None:
            return
        try:
            req = AskRequest.model_validate(body)
        except ValidationError as exc:
            self._send_error_json(400, "INVALID_REQUEST", _format_validation_error(exc))
            return

        cleaned_subject, err = _resolve_subject_or_topic(req.subject, req.topic)
        if err is not None or cleaned_subject is None:
            status_code, code, message = err or (400, "SUBJECT_FILTER_REQUIRED", "Missing subject.")
            self._send_error_json(status_code, code, message)
            return

        target_llm_url = self.server.llm_url
        if req.llm_url is not None:
            try:
                target_llm_url = validate_loopback_url(req.llm_url)
            except LoopbackOnlyError as exc:
                self._send_error_json(400, exc.code, str(exc))
                return

        persist_session = bool(req.save_session)
        target_session_id: str | None = None
        chat_session_id: str | None = None
        history: list[tuple[str, str]] | None = None
        rolling_summary: str | None = None

        if self.server.db_path.is_file():
            chat_store = ChatSessionStore(self.server.db_path)
            study_store = StudySessionStore(self.server.db_path)

            if req.session_id:
                existing_chat = chat_store.get_session(req.session_id)
                existing_study = study_store.get_session(req.session_id)

                if existing_chat is not None:
                    chat_session_id = existing_chat.id
                    memory = chat_store.build_memory(
                        existing_chat.id,
                        max_turns=DEFAULT_MEMORY_MAX_TURNS,
                        max_chars=DEFAULT_MEMORY_MAX_CHARS,
                    )
                    if memory.recent_turns:
                        history = list(memory.recent_turns)
                    if memory.rolling_summary:
                        rolling_summary = memory.rolling_summary
                    if existing_study is not None and existing_study.subject == cleaned_subject:
                        persist_session = True
                        target_session_id = existing_study.session_id
                elif existing_study is not None:
                    if existing_study.subject != cleaned_subject:
                        self._send_error_json(
                            409,
                            "SUBJECT_MISMATCH",
                            f"Session '{existing_study.session_id}' is bound to '{existing_study.subject}', "
                            f"not '{cleaned_subject}'.",
                        )
                        return
                    persist_session = True
                    target_session_id = existing_study.session_id
                    chat_session_id = existing_study.session_id
                    history = study_store.get_history_for_prompt(
                        existing_study.session_id,
                        max_messages=MAX_HISTORY_TURNS * 2,
                    )
                else:
                    # Brand-new client-supplied session_id -> persist in chat_sessions
                    # (and study_sessions when save_session=True)
                    created_chat = chat_store.create_session(
                        title=DEFAULT_CHAT_TITLE,
                        subject=cleaned_subject,
                        session_id=req.session_id,
                    )
                    chat_session_id = created_chat.id
                    if persist_session:
                        created_study = study_store.create_session(
                            subject=cleaned_subject,
                            title=req.question.strip()[:80] or f"{cleaned_subject} Study Session",
                            session_id=req.session_id,
                        )
                        target_session_id = created_study.session_id
        elif persist_session or req.session_id:
            self._send_error_json(
                503,
                "DB_NOT_INITIALIZED",
                "SQLite database is not initialized. Run 'sdesk init' first.",
            )
            return

        if not history and req.history:
            explicit_history: list[tuple[str, str]] = []
            for turn in req.history[-MAX_HISTORY_TURNS:]:
                explicit_history.append(("user", turn.question))
                explicit_history.append(("assistant", turn.answer))
            history = bound_conversation_history(explicit_history)
        elif history is not None:
            history = bound_conversation_history(history, max_turns=DEFAULT_MEMORY_MAX_TURNS)

        if force_async or req.async_mode:
            job_id = self.server.start_ask_job_async(
                req=req,
                cleaned_subject=cleaned_subject,
                target_llm_url=target_llm_url,
                persist_session=persist_session,
                target_session_id=target_session_id,
                history=history,
                rolling_summary=rolling_summary,
                chat_session_id=chat_session_id,
            )
            self._send_json(
                202,
                {
                    "job_id": job_id,
                    "mode": req.mode,
                    "ok": True,
                    "running": True,
                    "stage": "queued",
                    "status": "queued",
                    "subject": cleaned_subject,
                },
            )
            return

        try:
            payload = self.server.execute_ask_pipeline(
                req=req,
                cleaned_subject=cleaned_subject,
                target_llm_url=target_llm_url,
                persist_session=persist_session,
                target_session_id=target_session_id,
                history=history,
                rolling_summary=rolling_summary,
                chat_session_id=chat_session_id,
            )
        except SubjectFilterRequiredError as exc:
            self._send_error_json(400, exc.code, str(exc))
            return
        except LoopbackOnlyError as exc:
            self._send_error_json(400, exc.code, str(exc))
            return
        except (SubjectMismatchError, SessionNotFoundError) as exc:
            self._send_error_json(409, exc.code, str(exc))
            return

        self._send_json(200, payload)

    def _handle_ask_supplement_local(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        try:
            req = LocalSupplementRequest.model_validate(body)
        except ValidationError as exc:
            self._send_error_json(400, "INVALID_REQUEST", _format_validation_error(exc))
            return

        target_llm_url = self.server.llm_url
        if req.llm_url is not None:
            try:
                target_llm_url = validate_loopback_url(req.llm_url)
            except LoopbackOnlyError as exc:
                self._send_error_json(400, exc.code, str(exc))
                return

        try:
            supplement = generate_local_unverified_supplement(
                question=req.question,
                missing_aspects=req.missing_aspects,
                grounded_summary=req.grounded_summary,
                llm_url=target_llm_url,
            )
        except LoopbackOnlyError as exc:
            self._send_error_json(400, exc.code, str(exc))
            return
        except LlamaRuntimeError as exc:
            self._send_error_json(503, "LLM_UNAVAILABLE", str(exc))
            return

        self._send_json(200, supplement.model_dump())

    def _handle_web_preview(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        try:
            req = WebPreviewRequest.model_validate(body)
        except ValidationError as exc:
            self._send_error_json(400, "INVALID_REQUEST", _format_validation_error(exc))
            return

        # Zero network calls: pure local sanitization, toggle, local-priority, and quota check.
        preview = self.server.web_fetcher.preview(
            question=req.question,
            missing_aspects=req.missing_aspects,
            session_id=req.session_id,
            local_satisfied=req.local_satisfied,
        )
        self._send_json(200, preview.model_dump())

    def _handle_web_supplement(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        try:
            req = WebSupplementRequest.model_validate(body)
        except ValidationError as exc:
            self._send_error_json(400, "INVALID_REQUEST", _format_validation_error(exc))
            return

        target_llm_url = self.server.llm_url
        if req.llm_url is not None:
            try:
                target_llm_url = validate_loopback_url(req.llm_url)
            except LoopbackOnlyError as exc:
                self._send_error_json(400, exc.code, str(exc))
                return

        t0 = time.perf_counter()
        try:
            sources, remaining_quota, clean_query, web_timings = self.server.web_fetcher.fetch_with_timings(
                sanitized_query=req.sanitized_query,
                confirmed=req.confirmed,
                session_id=req.session_id,
            )
        except WebFetchError as exc:
            self._send_error_json(exc.status_code, exc.code, str(exc))
            return

        t_llm0 = time.perf_counter()
        summary = summarize_web_sources_locally(
            question=req.question,
            missing_aspects=req.missing_aspects,
            sources=sources,
            llm_url=target_llm_url,
        )
        llm_ms = max(0, int(round((time.perf_counter() - t_llm0) * 1000.0)))
        elapsed_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
        deep_count = sum(1 for src in sources if src.deep_fetched)
        response_model = WebSupplementResponse(
            label="WEB_EXTERNAL_UNVERIFIED",
            sanitized_query=clean_query,
            summary=summary,
            sources=sources,
            deep_fetched_count=deep_count,
            remaining_quota=remaining_quota,
            warning=WEB_EXTERNAL_WARNING_VI,
            elapsed_ms=elapsed_ms,
            search_ms=int(web_timings.get("search_ms", 0)),
            deep_fetch_ms=int(web_timings.get("deep_fetch_ms", 0)),
            llm_ms=llm_ms,
        )
        self._send_json(200, response_model.model_dump())

    def _handle_save_inbox_note(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        try:
            req = SaveInboxNoteRequest.model_validate(body)
        except ValidationError as exc:
            self._send_error_json(400, "INVALID_REQUEST", _format_validation_error(exc))
            return

        if req.inbox_dir and req.inbox_dir.strip():
            target_inbox = Path(req.inbox_dir.strip()).expanduser().resolve(strict=False)
        else:
            target_inbox = self.server.inbox_dir

        try:
            target_inbox.mkdir(parents=True, exist_ok=True)
            dst_path, final_name = _resolve_non_colliding_inbox_note_path(target_inbox, req.title)
            dst_path.write_text(req.content, encoding="utf-8")
        except OSError as exc:
            self._send_error_json(500, "INBOX_WRITE_FAILED", f"Failed to save Markdown note to Inbox: {exc}")
            return

        response_model = SaveInboxNoteResponse(
            filename=final_name,
            saved_path=str(dst_path),
            inbox_dir=str(target_inbox),
        )
        self._send_json(200, response_model.model_dump())

    def _resolve_external_inbox_dir(self, req_inbox_dir: str | None) -> Path | None:
        """Return resolved custom inbox_dir when it lies outside Vault root, else None."""
        candidate = (
            Path(req_inbox_dir.strip()).expanduser().resolve(strict=False)
            if req_inbox_dir and req_inbox_dir.strip()
            else self.server.inbox_dir
        )
        vault_root = self.server.file_ops.vault.vault_root
        if candidate == vault_root or candidate.is_relative_to(vault_root):
            return None
        return candidate

    def _stage_external_inbox_file_for_approval(
        self,
        *,
        src_rel_path: str,
        file_sha256: str | None,
        external_inbox: Path,
        external_source_rel_path: str | None = None,
    ) -> str | None:
        """Safely stage-copy an SHA-256-verified file from custom external inbox_dir into vault/inbox.

        Computes SHA-256 strictly at Commit/staging time when omitted during Dry-Run preview.
        Non-destructive: copies only (zero hard deletes / zero overwrites), enabling standard
        VaultJail + Lean 4 FileSafetyKernel + atomic WAL rollback enforcement.
        """
        vault = self.server.file_ops.vault
        resolved_staged = vault.resolve_path(src_rel_path)
        norm_staged = vault.to_rel_path(resolved_staged)
        if not norm_staged.startswith("inbox/"):
            return file_sha256

        with self.server._staging_lock:
            if resolved_staged.is_file():
                staged_sha = compute_sha256(resolved_staged)
                if file_sha256 is None or staged_sha == file_sha256:
                    return staged_sha
                return file_sha256
            if resolved_staged.exists() or resolved_staged.is_symlink():
                return file_sha256
            if not external_inbox.is_dir():
                return file_sha256

            matched_source: Path | None = None
            resolved_sha: str | None = file_sha256

            if external_source_rel_path and external_source_rel_path.strip():
                ext_jail = VaultJail(external_inbox)
                candidate = ext_jail.resolve_path(external_source_rel_path.strip())
                if candidate.is_file():
                    cand_sha = compute_sha256(candidate)
                    if file_sha256 is None or cand_sha == file_sha256:
                        matched_source = candidate
                        resolved_sha = cand_sha

            if matched_source is None:
                target_name = resolved_staged.name.lower()
                for candidate in _scan_external_inbox_files(external_inbox):
                    if candidate.name.lower() == target_name:
                        cand_sha = compute_sha256(candidate)
                        if file_sha256 is None or cand_sha == file_sha256:
                            matched_source = candidate
                            resolved_sha = cand_sha
                            break
            if matched_source is None and file_sha256 is not None:
                for candidate in _scan_external_inbox_files(external_inbox):
                    if compute_sha256(candidate) == file_sha256:
                        matched_source = candidate
                        resolved_sha = file_sha256
                        break

            if matched_source is not None:
                resolved_staged.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(matched_source, resolved_staged)
                return resolved_sha
            return file_sha256

    def _handle_triage_status(self) -> None:
        self._send_json(200, self.server.get_triage_status_snapshot())

    def _handle_triage_cancel(self) -> None:
        self._drain_optional_body()
        self._send_json(200, self.server.request_triage_cancel())

    def _prepare_triage_topic_plan(self, req: TriagePreviewRequest) -> _TriageTopicPlan | None:
        """Validate Ring-1 URL/VaultJail constraints synchronously and build a read-only preview plan."""
        validated_llm_url: str | None = None
        if req.use_llm or req.llm_url is not None:
            raw_llm_url = req.llm_url if req.llm_url is not None else self.server.llm_url
            try:
                validated_llm_url = validate_loopback_url(raw_llm_url)
            except LoopbackOnlyError as exc:
                self._send_error_json(400, exc.code, str(exc))
                return None

        vault = self.server.file_ops.vault
        if req.src_rel_path is not None and req.source_dir is not None:
            self._send_error_json(
                400,
                "INVALID_REQUEST",
                "Cannot combine 'src_rel_path' and 'source_dir' in the same preview request.",
            )
            return None

        wants_inbox = (
            (req.inbox_dir is not None and req.inbox_dir.strip())
            or req.scope == "inbox"
            or (
                req.source_dir is not None
                and req.source_dir.strip().lower() == "inbox"
                and self._resolve_external_inbox_dir(None) is not None
            )
        )

        if req.src_rel_path is None and wants_inbox:
            target_inbox = (
                Path(req.inbox_dir.strip()).expanduser().resolve(strict=False)
                if req.inbox_dir and req.inbox_dir.strip()
                else self.server.inbox_dir
            )
            if not target_inbox.is_relative_to(vault.vault_root):
                if not target_inbox.is_dir():
                    return _TriageTopicPlan(
                        kind="empty",
                        validated_llm_url=validated_llm_url,
                        inbox_dir_label=str(target_inbox),
                    )
                return _TriageTopicPlan(
                    kind="external_inbox",
                    validated_llm_url=validated_llm_url,
                    target_dir=target_inbox,
                    inbox_dir_label=str(target_inbox),
                )
            if not target_inbox.is_dir():
                return _TriageTopicPlan(
                    kind="empty",
                    validated_llm_url=validated_llm_url,
                    inbox_dir_label=str(target_inbox),
                )
            return _TriageTopicPlan(
                kind="vault_dir",
                validated_llm_url=validated_llm_url,
                target_dir=target_inbox,
                inbox_dir_label=str(target_inbox),
            )

        if req.src_rel_path is not None:
            if not req.src_rel_path.strip():
                self._send_error_json(400, "INVALID_REQUEST", "Field 'src_rel_path' must be non-empty.")
                return None
            try:
                resolved = vault.resolve_path(req.src_rel_path)
            except VaultJailViolation as exc:
                self._send_error_json(403, exc.code, str(exc))
                return None
            if not resolved.is_file():
                self._send_error_json(404, "FILE_NOT_FOUND", f"Vault file not found: {req.src_rel_path}")
                return None
            return _TriageTopicPlan(
                kind="single_file",
                validated_llm_url=validated_llm_url,
                single_file_rel=vault.to_rel_path(resolved),
            )

        if req.source_dir is not None:
            if not req.source_dir.strip():
                self._send_error_json(400, "INVALID_REQUEST", "Field 'source_dir' must be non-empty.")
                return None
            try:
                resolved_dir = vault.resolve_path(req.source_dir)
            except VaultJailViolation as exc:
                self._send_error_json(403, exc.code, str(exc))
                return None
            if not resolved_dir.is_dir():
                if req.source_dir.strip().lower() == "inbox":
                    return _TriageTopicPlan(
                        kind="empty",
                        validated_llm_url=validated_llm_url,
                    )
                self._send_error_json(404, "DIR_NOT_FOUND", f"Vault directory not found: {req.source_dir}")
                return None
            return _TriageTopicPlan(
                kind="vault_dir",
                validated_llm_url=validated_llm_url,
                target_dir=resolved_dir,
            )

        return _TriageTopicPlan(
            kind="vault_root",
            validated_llm_url=validated_llm_url,
        )

    def _handle_triage_preview_topic(self, req: TriagePreviewRequest) -> None:
        plan = self._prepare_triage_topic_plan(req)
        if plan is None:
            return

        if req.async_mode:
            job_id, already_running = self.server.start_triage_job_async(req, plan)
            payload: dict[str, Any] = {
                "job_id": job_id,
                "ok": True,
                "running": True,
                "status": "running",
            }
            if already_running:
                payload["already_running"] = True
            self._send_json(202, payload)
            return

        sync_job_id = f"trg_{uuid.uuid4().hex[:12]}"
        try:
            result = self.server._run_triage_preview_pipeline(
                req,
                plan,
                job_id=sync_job_id,
                raise_on_error=True,
            )
        except LoopbackOnlyError as exc:
            self._send_error_json(400, exc.code, str(exc))
            return
        except VaultJailViolation as exc:
            self._send_error_json(403, exc.code, str(exc))
            return
        except FileNotFoundError as exc:
            self._send_error_json(404, "FILE_NOT_FOUND", str(exc))
            return

        self._send_json(200, result)

    def _handle_triage_preview(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        try:
            req = TriagePreviewRequest.model_validate(body)
        except ValidationError as exc:
            self._send_error_json(400, "INVALID_REQUEST", _format_validation_error(exc))
            return

        is_topic_preview = (
            req.mode == "topic"
            or req.scope is not None
            or (req.inbox_dir is not None and req.dst_rel_path is None)
        )
        if is_topic_preview:
            self._handle_triage_preview_topic(req)
            return

        if not req.src_rel_path or not req.dst_rel_path or not req.file_sha256:
            self._send_error_json(
                400,
                "INVALID_REQUEST",
                "Fields 'src_rel_path', 'dst_rel_path', and 'file_sha256' are required when mode != 'topic'.",
            )
            return

        preview = self.server.file_ops.preview_move_diff(
            src_rel_path=req.src_rel_path,
            dst_rel_path=req.dst_rel_path,
            file_sha256=req.file_sha256,
            op_type=req.op_type,
        )
        self._send_json(
            200,
            {
                "ok": True,
                "preview": preview.model_dump(),
            },
        )

    def _handle_triage_approve(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        try:
            req = TriageApproveRequest.model_validate(body)
        except ValidationError as exc:
            self._send_error_json(400, "INVALID_REQUEST", _format_validation_error(exc))
            return

        if req.human_confirmed is not True:
            self._send_error_json(
                403,
                "APPROVAL_REQUIRED",
                "Explicit human confirmation (human_confirmed=true) is required "
                "before issuing a Ring-4 approval token.",
            )
            return

        resolved_sha256: str | None = req.file_sha256

        # If approving a file from a custom external inbox_dir, safely stage-copy it into vault/inbox
        # (non-destructive, SHA-256 computed/verified on Commit/staging) before VaultJail + Lean 4.
        external_inbox = self._resolve_external_inbox_dir(req.inbox_dir)
        if external_inbox is not None:
            try:
                resolved_sha256 = self._stage_external_inbox_file_for_approval(
                    src_rel_path=req.src_rel_path,
                    file_sha256=resolved_sha256,
                    external_inbox=external_inbox,
                    external_source_rel_path=req.external_source_rel_path,
                )
            except VaultJailViolation as exc:
                self._send_error_json(403, exc.code, str(exc))
                return

        if resolved_sha256 is None:
            try:
                src_resolved = self.server.file_ops.vault.resolve_path(req.src_rel_path)
            except VaultJailViolation as exc:
                self._send_error_json(403, exc.code, str(exc))
                return
            if not src_resolved.is_file():
                self._send_error_json(
                    404,
                    "FILE_NOT_FOUND",
                    f"Source file not found in Vault: {req.src_rel_path}",
                )
                return
            resolved_sha256 = compute_sha256(src_resolved)

        preview = self.server.file_ops.preview_move_diff(
            src_rel_path=req.src_rel_path,
            dst_rel_path=req.dst_rel_path,
            file_sha256=resolved_sha256,
            op_type=req.op_type,
        )
        if preview.lean_verdict != "ALLOW" or preview.collision or preview.diff is None:
            self._send_error_json(
                403 if not preview.collision else 409,
                "MOVE_BLOCKED",
                preview.error or "File operation blocked by Lean 4 FileSafetyKernel.",
                extra={"preview": preview.model_dump()},
            )
            return

        token = self.server.file_ops.approval_store.issue(
            file_sha256=resolved_sha256,
            src_rel_path=preview.diff.before,
            dst_rel_path=preview.diff.after,
            op_type=req.op_type,
        )
        self._send_json(
            200,
            {
                "approval_token": token,
                "file_sha256": resolved_sha256,
                "ok": True,
                "preview": preview.model_dump(),
            },
        )

    def _handle_triage_execute(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        try:
            req = TriageExecuteRequest.model_validate(body)
        except ValidationError as exc:
            self._send_error_json(400, "INVALID_REQUEST", _format_validation_error(exc))
            return

        if req.human_approved is not True or len(req.approval_token.strip()) < 16:
            self._send_error_json(
                403,
                "APPROVAL_TOKEN_INVALID",
                "Ring-4 human approval token not verified.",
            )
            return

        move_req = ExecuteVerifiedMoveInput(
            approval_token=req.approval_token,
            dst_rel_path=req.dst_rel_path,
            file_sha256=req.file_sha256,
            human_approved=True,
            op_type=req.op_type,
            src_rel_path=req.src_rel_path,
        )
        result = self.server.file_ops.execute_verified_move(move_req)
        if result.status == "COMMITTED":
            self.server.bump_vault_index_epoch()
            self._send_json(
                200,
                {
                    "ok": True,
                    "result": result.model_dump(),
                },
            )
            return

        error_code = result.code or "MOVE_BLOCKED"
        http_status = 403 if error_code in ("APPROVAL_TOKEN_INVALID", "VAULT_JAIL_VIOLATION") else 409
        self._send_error_json(
            http_status,
            error_code,
            result.error or "File operation blocked.",
            extra={"result": result.model_dump()},
        )

    def _handle_triage_undo(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        try:
            req = TriageUndoRequest.model_validate(body)
        except ValidationError as exc:
            self._send_error_json(400, "INVALID_REQUEST", _format_validation_error(exc))
            return

        if not self.server.db_path.is_file():
            self._send_error_json(
                503,
                "DB_NOT_INITIALIZED",
                "SQLite database is not initialized. Run 'sdesk init' first.",
            )
            return

        target_op_id = req.op_id.strip() if req.op_id and req.op_id.strip() else None
        if target_op_id is None:
            target_op_id = _lookup_latest_committed_op_id(self.server.db_path)
            if target_op_id is None:
                self._send_error_json(
                    404,
                    "OP_NOT_FOUND",
                    "No committed file operations available to undo.",
                )
                return

        result = self.server.file_ops.rollback_file_op(target_op_id)
        if result.status == "ROLLED_BACK":
            self.server.bump_vault_index_epoch()
            self._send_json(
                200,
                {
                    "ok": True,
                    "result": result.model_dump(),
                },
            )
            return

        error_code = result.code or "ROLLBACK_FAILED"
        http_status = 404 if error_code == "OP_NOT_FOUND" else 409
        self._send_error_json(
            http_status,
            error_code,
            result.error or "Rollback failed.",
            extra={"result": result.model_dump()},
        )


def create_local_api_server(
    *,
    host: str = DEFAULT_API_HOST,
    port: int = DEFAULT_API_PORT,
    vault_root: Path | str,
    db_path: Path | str,
    lancedb_dir: Path | str,
    llm_url: str = DEFAULT_LLM_URL,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    min_threshold_x1000: int = DEFAULT_LIVE_GROUNDING_THRESHOLD_X1000,
    kernel_path: Path | str | None = None,
    warmup: bool = False,
    allow_web_fetch: bool = True,
    inbox_dir: Path | str | None = None,
    web_fetcher: WebFetchClient | None = None,
    models_dir: Path | str | None = None,
    active_model_path: str | None = None,
) -> LocalAPIServer:
    """Create a loopback-only `LocalAPIServer` after Ring-1 host and URL validation."""
    validated_host = validate_loopback_host(host)
    validated_llm_url = validate_loopback_url(llm_url)

    if port < 0 or port > 65535:
        raise ValueError(f"port must be in 0..65535; got {port}.")
    if min_threshold_x1000 < 0 or min_threshold_x1000 > 1000:
        raise ValueError(f"min_threshold_x1000 must be in 0..1000; got {min_threshold_x1000}.")

    resolved_vault = Path(vault_root).resolve()
    resolved_db = Path(db_path).resolve()
    resolved_lancedb = Path(lancedb_dir).resolve(strict=False)
    resolved_kernel = Path(kernel_path).resolve() if kernel_path is not None else None
    resolved_inbox = (
        Path(inbox_dir).expanduser().resolve(strict=False)
        if inbox_dir is not None and str(inbox_dir).strip()
        else (resolved_vault / "inbox").resolve(strict=False)
    )

    active_embedder = embedder if embedder is not None else DeterministicHashEmbedder()
    active_reranker = reranker if reranker is not None else build_best_available_reranker(models_dir=models_dir)
    active_web_fetcher = (
        web_fetcher
        if web_fetcher is not None
        else WebFetchClient(enabled=allow_web_fetch, max_per_session=MAX_WEB_FETCHES_PER_SESSION)
    )

    retriever = HybridRetriever(
        lancedb_dir=resolved_lancedb,
        vault_root=resolved_vault,
        db_path=resolved_db,
        embedder=active_embedder,
    )
    file_ops = FileOpsEngine(vault_root=resolved_vault, db_path=resolved_db)

    server = LocalAPIServer(
        (validated_host, port),
        _LocalAPIHandler,
        vault_root=resolved_vault,
        db_path=resolved_db,
        lancedb_dir=resolved_lancedb,
        llm_url=validated_llm_url,
        retriever=retriever,
        reranker=active_reranker,
        file_ops=file_ops,
        min_threshold_x1000=min_threshold_x1000,
        kernel_path=resolved_kernel,
        inbox_dir=resolved_inbox,
        web_fetcher=active_web_fetcher,
        models_dir=(
            Path(models_dir).expanduser().resolve(strict=False)
            if models_dir is not None and str(models_dir).strip()
            else None
        ),
        active_model_path=active_model_path,
    )
    if warmup:
        server.start_warmup_async()
    return server
