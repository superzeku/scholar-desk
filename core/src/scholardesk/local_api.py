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
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError

from scholardesk.db import connect_ro
from scholardesk.eval_runner import list_eval_runs
from scholardesk.file_ops import FileOpsEngine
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
    DEFAULT_GROUNDING_THRESHOLD_X1000,
    LeanGroundingVerifier,
    LexicalOverlapReranker,
    Reranker,
)
from scholardesk.retrieval import (
    DeterministicHashEmbedder,
    Embedder,
    HybridRetriever,
    SubjectFilterRequiredError,
)
from scholardesk.schemas import DocType, ExecuteVerifiedMoveInput, SafeOpType, StrictSchema
from scholardesk.sessions import SessionNotFoundError, StudySessionStore, SubjectMismatchError

DEFAULT_API_HOST = "127.0.0.1"
DEFAULT_API_PORT = 8765
DEFAULT_LLM_URL = f"http://{DEFAULT_LLM_HOST}:{DEFAULT_LLM_PORT}"
MAX_REQUEST_BODY_BYTES = 1024 * 1024  # 1 MiB hard ceiling


class SearchRequest(StrictSchema):
    """Strict JSON request schema for `POST /search`."""

    query: str = Field(min_length=1)
    subject: str = ""
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=50)
    doc_type: DocType | None = None


class AskRequest(StrictSchema):
    """Strict JSON request schema for `POST /ask`."""

    question: str = Field(min_length=1)
    subject: str = ""
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=50)
    llm_url: str | None = None
    session_id: str | None = None
    save_session: bool = False
    min_threshold_x1000: int | None = Field(default=None, ge=0, le=1000)


class TriagePreviewRequest(StrictSchema):
    """Strict JSON request schema for `POST /triage/preview` (read-only diff + Lean verdict)."""

    src_rel_path: str = Field(min_length=1)
    dst_rel_path: str = Field(min_length=1)
    file_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    op_type: SafeOpType = "move"


class TriageExecuteRequest(StrictSchema):
    """Strict JSON request schema for `POST /triage/execute` (Ring-4 HITL move execution)."""

    approval_token: str = ""
    src_rel_path: str = Field(min_length=1)
    dst_rel_path: str = Field(min_length=1)
    file_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    human_approved: bool = False
    op_type: SafeOpType = "move"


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
        self.file_ops = file_ops
        self.min_threshold_x1000 = min_threshold_x1000
        self.kernel_path = kernel_path
        super().__init__(server_address, handler_class)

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

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_error_json(
        self,
        status: int,
        code: str,
        message: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "code": code,
            "error": message,
            "ok": False,
        }
        if extra:
            payload.update(extra)
        self._send_json(status, payload)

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
            self._send_error_json(
                413,
                "PAYLOAD_TOO_LARGE",
                f"Request body exceeds limit of {MAX_REQUEST_BODY_BYTES} bytes.",
            )
            return None

        raw = self.rfile.read(content_length)
        if len(raw) > MAX_REQUEST_BODY_BYTES:
            self._send_error_json(
                413,
                "PAYLOAD_TOO_LARGE",
                f"Request body exceeds limit of {MAX_REQUEST_BODY_BYTES} bytes.",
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
        if path == "/triage/preview":
            self._handle_triage_preview()
            return
        if path == "/triage/execute":
            self._handle_triage_execute()
            return

        self._send_error_json(404, "NOT_FOUND", f"Unknown endpoint: {path}")

    def _handle_health(self) -> None:
        srv = self.server
        db_ready = _check_db_readable(srv.db_path)
        vault_ready = srv.vault_root.is_dir()
        lancedb_ready = srv.lancedb_dir.exists()
        self._send_json(
            200,
            {
                "db_ready": db_ready,
                "lancedb_ready": lancedb_ready,
                "ok": True,
                "status": "ok" if (db_ready and vault_ready) else "degraded",
                "vault_ready": vault_ready,
            },
        )

    def _handle_list_sessions(self, params: dict[str, list[str]]) -> None:
        try:
            limit = _parse_positive_int_query(params, "limit", 20)
        except ValueError as exc:
            self._send_error_json(400, "INVALID_REQUEST", str(exc))
            return

        subject: str | None = None
        if "subject" in params:
            raw_subject = params["subject"][0]
            if not raw_subject.strip():
                self._send_error_json(
                    400,
                    "SUBJECT_FILTER_REQUIRED",
                    "Query parameter 'subject' must be non-empty when provided.",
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

        cleaned_subject = req.subject.strip()
        if not cleaned_subject:
            self._send_error_json(
                400,
                "SUBJECT_FILTER_REQUIRED",
                "Field 'subject' must be a non-empty string.",
            )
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

        cleaned_subject = req.subject.strip()
        if not cleaned_subject:
            self._send_error_json(
                400,
                "SUBJECT_FILTER_REQUIRED",
                "Field 'subject' must be a non-empty string.",
            )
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
        adapter = _RerankingRetrieverAdapter(self.server.retriever, self.server.reranker)
        qa_engine = GroundedQAEngine(
            retriever=adapter,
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
                "answer": qa_result.answer.model_dump(),
                "ok": True,
                "retrieved_count": len(qa_result.retrieved_hits),
                "session_id": target_session_id,
                "trace": qa_result.trace.model_dump(),
            },
        )

    def _handle_triage_preview(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        try:
            req = TriagePreviewRequest.model_validate(body)
        except ValidationError as exc:
            self._send_error_json(400, "INVALID_REQUEST", _format_validation_error(exc))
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
    min_threshold_x1000: int = DEFAULT_GROUNDING_THRESHOLD_X1000,
    kernel_path: Path | str | None = None,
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

    return LocalAPIServer(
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
