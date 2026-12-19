"""Loopback-only (`127.0.0.1`) local HTTP JSON API bridge for ScholarDesk.

Binding contracts:
- docs/ARCHITECTURE.md Sections 1.2, 3, 6, 7 (thin UI bridge, zero direct FS/DB mutation from UI)
- docs/SCHEMAS.md Sections 1-2 (strict `connect_ro` for read endpoints, WAL for writes)
- docs/HARNESS_AND_EVALS.md Section 1 (Ring-1 Containment, Ring-4 HITL permissions)
- plans/milestone-3-plan.md Slice 19
"""

from __future__ import annotations

import json
import socket
import sqlite3
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import Field, ValidationError

from scholardesk.db import connect_ro
from scholardesk.eval_runner import list_eval_runs
from scholardesk.file_ops import FileOpsEngine
from scholardesk.ingestion import VaultIngestor
from scholardesk.llm_runtime import (
    DEFAULT_HOST as DEFAULT_LLM_HOST,
)
from scholardesk.llm_runtime import (
    DEFAULT_PORT as DEFAULT_LLM_PORT,
)
from scholardesk.llm_runtime import (
    LlamaRuntimeError,
    LoopbackOnlyError,
    validate_loopback_host,
    validate_loopback_url,
)
from scholardesk.qa_engine import DEFAULT_TOP_K, GroundedQAEngine, GroundingGate
from scholardesk.rag_schemas import RetrievalHit
from scholardesk.reranker import (
    DEFAULT_LIVE_GROUNDING_THRESHOLD_X1000,
    LeanGroundingVerifier,
    LexicalOverlapReranker,
    Reranker,
)
from scholardesk.retrieval import (
    ALL_VAULT_SUBJECT,
    DeterministicHashEmbedder,
    Embedder,
    HybridRetriever,
    SubjectFilterRequiredError,
)
from scholardesk.schemas import DocType, ExecuteVerifiedMoveInput, SafeOpType, StrictSchema
from scholardesk.sessions import SessionNotFoundError, StudySessionStore, SubjectMismatchError
from scholardesk.topic_classifier import DEFAULT_MAX_FILENAME_LENGTH, classify_file_topic
from scholardesk.vault import VaultJail, VaultJailViolation, compute_sha256

DEFAULT_API_HOST = "127.0.0.1"
DEFAULT_API_PORT = 8765
DEFAULT_LLM_URL = f"http://{DEFAULT_LLM_HOST}:{DEFAULT_LLM_PORT}"
MAX_REQUEST_BODY_BYTES = 1024 * 1024  # 1 MiB hard ceiling
LLM_HEALTH_PROBE_TIMEOUT_SECONDS = 1.2
ALLOWED_CORS_ORIGINS: frozenset[str] = frozenset(
    {
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "tauri://localhost",
        "http://tauri.localhost",
    }
)


class SearchRequest(StrictSchema):
    """Strict JSON request schema for `POST /search`."""

    query: str = Field(min_length=1)
    subject: str | None = None
    topic: str | None = None
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=50)
    doc_type: DocType | None = None


class AskRequest(StrictSchema):
    """Strict JSON request schema for `POST /ask`."""

    question: str = Field(min_length=1)
    subject: str | None = None
    topic: str | None = None
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=50)
    llm_url: str | None = None
    session_id: str | None = None
    save_session: bool = False
    min_threshold_x1000: int | None = Field(default=None, ge=0, le=1000)
    agentic: bool = True


class IndexRequest(StrictSchema):
    """Strict JSON request schema for `POST /index` (incremental Vault indexing)."""

    rel_path: str | None = None
    subject: str | None = None
    force: bool = False


class TriageApproveRequest(StrictSchema):
    """Strict JSON request schema for `POST /triage/approve` (Ring-4 single-use token issuance)."""

    src_rel_path: str = Field(min_length=1)
    dst_rel_path: str = Field(min_length=1)
    file_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    op_type: SafeOpType = "move"
    human_confirmed: bool = False


class TriageUndoRequest(StrictSchema):
    """Strict JSON request schema for `POST /triage/undo` (transactional rollback)."""

    op_id: str | None = None


class TriagePreviewRequest(StrictSchema):
    """Strict JSON request schema for `POST /triage/preview` (read-only diff + Lean verdict)."""

    mode: Literal["direct", "course", "topic"] = "direct"
    src_rel_path: str | None = None
    dst_rel_path: str | None = None
    file_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    op_type: SafeOpType = "move"
    rename: bool = False
    source_dir: str | None = None
    use_llm: bool = False
    llm_url: str | None = None
    taxonomy: dict[str, dict[str, float] | list[str]] | None = None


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


class _RerankingRetrieverAdapter:
    """Adapter pairing `HybridRetriever` with a local `Reranker` for `GroundedQAEngine`."""

    def __init__(self, retriever: HybridRetriever, reranker: Reranker) -> None:
        self._retriever = retriever
        self._reranker = reranker

    def search(self, query: str, *, subject: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievalHit]:
        return self._retriever.search(
            query,
            subject=subject,
            top_k=top_k,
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


def _scan_api_vault_files(vault: VaultJail, *, source_dir: Path | None = None) -> list[str]:
    """Return sorted POSIX vault-relative paths for regular files inside Vault (excluding _archive)."""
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
        if parts[0] == "_archive":
            continue
        rel_paths.append(rel)
    return sorted(rel_paths)


def _deduplicate_api_topic_target(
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
    candidate_rel = f"{topic_slug}/{candidate_filename}"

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
            candidate_rel = f"{topic_slug}/{candidate_filename}"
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


class LocalAPIServer(ThreadingHTTPServer):
    """Loopback-only `ThreadingHTTPServer` holding validated ScholarDesk components."""

    daemon_threads = True
    allow_reuse_address = True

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
    ) -> None:
        self.address_family = socket.AF_INET6 if ":" in server_address[0] else socket.AF_INET
        self.vault_root = vault_root
        self.db_path = db_path
        self.lancedb_dir = lancedb_dir
        self.llm_url = llm_url
        self.retriever = retriever
        self.reranker = reranker
        self.reranking_retriever = _RerankingRetrieverAdapter(retriever, reranker)
        self.file_ops = file_ops
        self.min_threshold_x1000 = min_threshold_x1000
        self.kernel_path = kernel_path
        self._warmup_thread: threading.Thread | None = None
        super().__init__(server_address, handler_class)

    def start_warmup_async(self) -> threading.Thread:
        """Launch a non-blocking daemon thread pre-loading LanceDB, BM25, embedder, and reranker."""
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
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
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
        except Exception:
            self._send_error_json(500, "INTERNAL_ERROR", "Internal server error.")

    def do_POST(self) -> None:  # noqa: N802
        try:
            self._dispatch_post()
        except Exception:
            self._send_error_json(500, "INTERNAL_ERROR", "Internal server error.")

    def do_DELETE(self) -> None:  # noqa: N802
        self._send_error_json(
            405,
            "METHOD_NOT_ALLOWED",
            "HTTP DELETE is forbidden. HardDelete is unrepresentable in ScholarDesk.",
        )

    def do_PUT(self) -> None:  # noqa: N802
        self._send_error_json(405, "METHOD_NOT_ALLOWED", "HTTP PUT is not supported.")

    def do_PATCH(self) -> None:  # noqa: N802
        self._send_error_json(405, "METHOD_NOT_ALLOWED", "HTTP PATCH is not supported.")

    def _dispatch_get(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        params = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)

        if path == "/health":
            self._handle_health()
            return
        if path == "/topics":
            self._handle_list_topics()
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

        self._send_error_json(404, "NOT_FOUND", f"Unknown endpoint: {path}")

    def _dispatch_post(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"

        if path == "/search":
            self._handle_search()
            return
        if path == "/ask":
            self._handle_ask()
            return
        if path == "/index":
            self._handle_index()
            return
        if path == "/triage/preview":
            self._handle_triage_preview()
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
        db_ready = _check_db_readable(srv.db_path)
        vault_ready = srv.vault_root.is_dir()
        lancedb_ready = srv.lancedb_dir.exists()
        llm_ready = _probe_llm_ready(srv.llm_url)
        self._send_json(
            200,
            {
                "db_path": str(srv.db_path),
                "db_ready": db_ready,
                "lancedb_dir": str(srv.lancedb_dir),
                "lancedb_ready": lancedb_ready,
                "llm_ready": llm_ready,
                "llm_url": srv.llm_url,
                "ok": True,
                "status": "ok" if (db_ready and vault_ready) else "degraded",
                "vault_ready": vault_ready,
                "vault_root": str(srv.vault_root),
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

        ingestor = VaultIngestor(
            vault_root=self.server.vault_root,
            db_path=self.server.db_path,
        )
        indexed_count = 0
        reindexed_count = 0
        skipped_count = 0
        empty_count = 0
        chunks_written = 0
        subjects: set[str] = set()

        try:
            if req.rel_path is not None and req.rel_path.strip():
                res = ingestor.ingest_file(
                    req.rel_path.strip(),
                    subject=req.subject.strip() if req.subject and req.subject.strip() else None,
                    force=req.force,
                )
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
                    chunks_written += self.server.retriever.index_chunks(
                        res.chunks,
                        previous_sha256=res.previous_sha256,
                    )
            else:
                summary = ingestor.ingest_vault(
                    subject=req.subject.strip() if req.subject and req.subject.strip() else None,
                    force=req.force,
                )
                indexed_count = summary.indexed_count
                reindexed_count = summary.reindexed_count
                skipped_count = summary.skipped_count
                empty_count = summary.empty_count
                for item in summary.files:
                    subjects.add(item.subject)
                    if item.chunks or item.previous_sha256 is not None:
                        chunks_written += self.server.retriever.index_chunks(
                            item.chunks,
                            previous_sha256=item.previous_sha256,
                        )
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

        self._send_json(
            200,
            {
                "chunks_written": chunks_written,
                "empty_count": empty_count,
                "indexed_count": indexed_count,
                "ok": True,
                "reindexed_count": reindexed_count,
                "skipped_count": skipped_count,
                "subjects": sorted(subjects),
                "total_chunks": self.server.retriever.count_chunks(),
            },
        )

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

    def _handle_ask(self) -> None:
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

        persist_session = bool(req.session_id) or bool(req.save_session)
        store: StudySessionStore | None = None
        target_session_id: str | None = None
        history: list[tuple[str, str]] | None = None

        if persist_session:
            if not self.server.db_path.is_file():
                self._send_error_json(
                    503,
                    "DB_NOT_INITIALIZED",
                    "SQLite database is not initialized. Run 'sdesk init' first.",
                )
                return
            store = StudySessionStore(self.server.db_path)
            if req.session_id:
                existing = store.get_session(req.session_id)
                if existing is not None:
                    if existing.subject != cleaned_subject:
                        self._send_error_json(
                            409,
                            "SUBJECT_MISMATCH",
                            f"Session '{existing.session_id}' is bound to '{existing.subject}', "
                            f"not '{cleaned_subject}'.",
                        )
                        return
                    target_session_id = existing.session_id
                    history = store.get_history_for_prompt(existing.session_id)
                else:
                    created = store.create_session(
                        subject=cleaned_subject,
                        title=req.question.strip()[:80] or f"{cleaned_subject} Study Session",
                        session_id=req.session_id,
                    )
                    target_session_id = created.session_id

        threshold_x1000 = (
            req.min_threshold_x1000
            if req.min_threshold_x1000 is not None
            else self.server.min_threshold_x1000
        )
        lean_verifier = LeanGroundingVerifier(
            kernel_path=self.server.kernel_path,
            min_threshold_x1000=threshold_x1000,
        )
        gate = GroundingGate(external_verifier=lean_verifier)
        qa_engine = GroundedQAEngine(
            retriever=self.server.reranking_retriever,
            llm_url=target_llm_url,
            gate=gate,
            top_k=req.top_k,
        )

        try:
            qa_result = qa_engine.ask(
                req.question,
                subject=cleaned_subject,
                top_k=req.top_k,
                history=history,
                agentic=req.agentic,
            )
        except SubjectFilterRequiredError as exc:
            self._send_error_json(400, exc.code, str(exc))
            return
        except LoopbackOnlyError as exc:
            self._send_error_json(400, exc.code, str(exc))
            return

        if persist_session and store is not None:
            if target_session_id is None:
                created = store.create_session(
                    subject=cleaned_subject,
                    title=req.question.strip()[:80] or f"{cleaned_subject} Study Session",
                )
                target_session_id = created.session_id
            try:
                store.record_qa_turn(
                    target_session_id,
                    question=req.question,
                    qa_result=qa_result,
                )
            except (SubjectMismatchError, SessionNotFoundError) as exc:
                self._send_error_json(409, exc.code, str(exc))
                return

        self._send_json(
            200,
            {
                "agent_trace": (
                    qa_result.agent_trace.model_dump()
                    if qa_result.agent_trace is not None
                    else None
                ),
                "answer": qa_result.answer.model_dump(),
                "ok": True,
                "retrieved_count": len(qa_result.retrieved_hits),
                "session_id": target_session_id,
                "trace": qa_result.trace.model_dump(),
            },
        )

    def _handle_triage_preview_topic(self, req: TriagePreviewRequest) -> None:
        validated_llm_url: str | None = None
        if req.use_llm or req.llm_url is not None:
            raw_llm_url = req.llm_url if req.llm_url is not None else self.server.llm_url
            try:
                validated_llm_url = validate_loopback_url(raw_llm_url)
            except LoopbackOnlyError as exc:
                self._send_error_json(400, exc.code, str(exc))
                return

        vault = self.server.file_ops.vault
        if req.src_rel_path is not None and req.source_dir is not None:
            self._send_error_json(
                400,
                "INVALID_REQUEST",
                "Cannot combine 'src_rel_path' and 'source_dir' in the same preview request.",
            )
            return

        if req.src_rel_path is not None:
            if not req.src_rel_path.strip():
                self._send_error_json(400, "INVALID_REQUEST", "Field 'src_rel_path' must be non-empty.")
                return
            try:
                resolved = vault.resolve_path(req.src_rel_path)
            except VaultJailViolation as exc:
                self._send_error_json(403, exc.code, str(exc))
                return
            if not resolved.is_file():
                self._send_error_json(404, "FILE_NOT_FOUND", f"Vault file not found: {req.src_rel_path}")
                return
            target_files = [vault.to_rel_path(resolved)]
        elif req.source_dir is not None:
            if not req.source_dir.strip():
                self._send_error_json(400, "INVALID_REQUEST", "Field 'source_dir' must be non-empty.")
                return
            try:
                resolved_dir = vault.resolve_path(req.source_dir)
            except VaultJailViolation as exc:
                self._send_error_json(403, exc.code, str(exc))
                return
            if not resolved_dir.is_dir():
                self._send_error_json(404, "DIR_NOT_FOUND", f"Vault directory not found: {req.source_dir}")
                return
            target_files = _scan_api_vault_files(vault, source_dir=resolved_dir)
        else:
            target_files = _scan_api_vault_files(vault)

        proposals: list[dict[str, Any]] = []
        reserved_targets: set[str] = set()
        already_organized = 0

        for rel in target_files:
            resolved = vault.resolve_path(rel)
            file_sha256 = compute_sha256(resolved)
            try:
                proposal = classify_file_topic(
                    vault,
                    rel,
                    taxonomy=req.taxonomy,
                    llm_url=validated_llm_url if req.use_llm else None,
                )
            except LoopbackOnlyError as exc:
                self._send_error_json(400, exc.code, str(exc))
                return
            except VaultJailViolation as exc:
                self._send_error_json(403, exc.code, str(exc))
                return
            except (FileNotFoundError, ValueError) as exc:
                self._send_error_json(400, "INVALID_REQUEST", str(exc))
                return

            desired_filename = (
                proposal.proposed_filename
                if req.rename
                else PurePosixPath(proposal.source_rel_path).name
            )
            desired_target = f"{proposal.topic_slug}/{desired_filename}"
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
            )
            src_parent = PurePosixPath(proposal.source_rel_path).parent
            dst_parent = PurePosixPath(final_target).parent
            safe_op: SafeOpType = "rename" if src_parent == dst_parent else "move"

            preview = self.server.file_ops.preview_move_diff(
                src_rel_path=proposal.source_rel_path,
                dst_rel_path=final_target,
                file_sha256=file_sha256,
                op_type=safe_op,
            )
            proposals.append(
                {
                    "confidence": proposal.confidence,
                    "dst_rel_path": final_target,
                    "file_sha256": file_sha256,
                    "op_type": safe_op,
                    "preview": preview.model_dump(),
                    "proposed_filename": final_filename,
                    "reason": proposal.reason,
                    "source_stage": proposal.source_stage,
                    "src_rel_path": proposal.source_rel_path,
                    "topic_slug": proposal.topic_slug,
                }
            )

        payload: dict[str, Any] = {
            "already_organized": already_organized,
            "mode": "topic",
            "ok": True,
            "proposals": proposals,
            "rename": req.rename,
        }
        if req.src_rel_path is not None and len(proposals) == 1:
            payload["preview"] = proposals[0]["preview"]
        self._send_json(200, payload)

    def _handle_triage_preview(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        try:
            req = TriagePreviewRequest.model_validate(body)
        except ValidationError as exc:
            self._send_error_json(400, "INVALID_REQUEST", _format_validation_error(exc))
            return

        if req.mode == "topic":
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

        preview = self.server.file_ops.preview_move_diff(
            src_rel_path=req.src_rel_path,
            dst_rel_path=req.dst_rel_path,
            file_sha256=req.file_sha256,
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
            file_sha256=req.file_sha256,
            src_rel_path=preview.diff.before,
            dst_rel_path=preview.diff.after,
            op_type=req.op_type,
        )
        self._send_json(
            200,
            {
                "approval_token": token,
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

    active_embedder = embedder if embedder is not None else DeterministicHashEmbedder()
    active_reranker = reranker if reranker is not None else LexicalOverlapReranker()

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
    )
    if warmup:
        server.start_warmup_async()
    return server
