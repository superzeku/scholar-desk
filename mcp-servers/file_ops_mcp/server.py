"""Offline stdio JSON-RPC 2.0 MCP server for ScholarDesk file operations.

Binding contracts:
- docs/ARCHITECTURE.md Sections 3-6 (stdio MCP, KV-cache sorted schemas, fail-closed gate)
- docs/TOOLS_SPEC.md Sections 1 & 2.1-2.4 (4 bound tools, unrepresentable HardDelete)
- docs/HARNESS_AND_EVALS.md Sections 1 & 2.2 (Ring-1 containment, Ring-4 approval, Layer-5 trace)
- plans/milestone-1-core-organizer.md Slice 7
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from pydantic import Field, ValidationError

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CORE_SRC = _REPO_ROOT / "core" / "src"
if _CORE_SRC.is_dir() and str(_CORE_SRC) not in sys.path:
    sys.path.insert(0, str(_CORE_SRC))

from scholardesk.file_ops import FileOpsEngine  # noqa: E402
from scholardesk.schemas import (  # noqa: E402
    SHA256_PATTERN,
    ExecuteVerifiedMoveInput,
    SafeOpType,
    StrictSchema,
)
from scholardesk.vault import DEFAULT_PREVIEW_CHARS, VaultJailViolation  # noqa: E402

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "file_ops_mcp"
SERVER_VERSION = "0.1.0"

_JSONRPC_PARSE_ERROR = -32700
_JSONRPC_INVALID_REQUEST = -32600
_JSONRPC_METHOD_NOT_FOUND = -32601
_JSONRPC_INVALID_PARAMS = -32602


class InspectVaultFileInput(StrictSchema):
    """Input schema for inspect_vault_file (docs/TOOLS_SPEC.md Section 2.1)."""

    max_preview_chars: int = Field(default=DEFAULT_PREVIEW_CHARS, ge=100, le=4000)
    rel_path: str = Field(min_length=1)


class PreviewMoveDiffInput(StrictSchema):
    """Input schema for preview_move_diff (docs/TOOLS_SPEC.md Section 2.2)."""

    dst_rel_path: str = Field(min_length=1)
    file_sha256: str = Field(pattern=SHA256_PATTERN)
    op_type: SafeOpType
    src_rel_path: str = Field(min_length=1)


class RollbackFileOpInput(StrictSchema):
    """Input schema for rollback_file_op (docs/TOOLS_SPEC.md Section 2.4)."""

    op_id: str = Field(min_length=1)


_IMMUTABLE_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "description": (
            "Execute an atomic, WAL-logged move, rename, or archive inside the Vault "
            "after preview_move_diff ALLOW and verified Ring-4 human approval token."
        ),
        "inputSchema": {
            "additionalProperties": False,
            "properties": {
                "approval_token": {"minLength": 16, "type": "string"},
                "dst_rel_path": {"minLength": 1, "type": "string"},
                "file_sha256": {"pattern": SHA256_PATTERN, "type": "string"},
                "human_approved": {"const": True, "type": "boolean"},
                "op_type": {"enum": ["move", "rename", "archive"], "type": "string"},
                "src_rel_path": {"minLength": 1, "type": "string"},
            },
            "required": [
                "approval_token",
                "dst_rel_path",
                "file_sha256",
                "human_approved",
                "op_type",
                "src_rel_path",
            ],
            "type": "object",
        },
        "name": "execute_verified_move",
    },
    {
        "description": (
            "Read metadata, SHA-256, and bounded text preview of a file strictly inside the Vault root."
        ),
        "inputSchema": {
            "additionalProperties": False,
            "properties": {
                "max_preview_chars": {
                    "default": DEFAULT_PREVIEW_CHARS,
                    "maximum": 4000,
                    "minimum": 100,
                    "type": "integer",
                },
                "rel_path": {"minLength": 1, "type": "string"},
            },
            "required": ["rel_path"],
            "type": "object",
        },
        "name": "inspect_vault_file",
    },
    {
        "description": (
            "Validate a proposed move, rename, or archive against Vault containment, "
            "destination collisions, and Lean 4 FileSafetyKernel without mutating disk."
        ),
        "inputSchema": {
            "additionalProperties": False,
            "properties": {
                "dst_rel_path": {"minLength": 1, "type": "string"},
                "file_sha256": {"pattern": SHA256_PATTERN, "type": "string"},
                "op_type": {"enum": ["move", "rename", "archive"], "type": "string"},
                "src_rel_path": {"minLength": 1, "type": "string"},
            },
            "required": ["dst_rel_path", "file_sha256", "op_type", "src_rel_path"],
            "type": "object",
        },
        "name": "preview_move_diff",
    },
    {
        "description": (
            "Reverse a previously COMMITTED file operation using file_ops_log "
            "and record a rollback audit entry."
        ),
        "inputSchema": {
            "additionalProperties": False,
            "properties": {
                "op_id": {"minLength": 1, "type": "string"},
            },
            "required": ["op_id"],
            "type": "object",
        },
        "name": "rollback_file_op",
    },
)

# Frozen canonical JSON string guarantees immutable, deterministically sorted tool schemas (Layer 1).
_CANONICAL_TOOLS_JSON: str = json.dumps(list(_IMMUTABLE_TOOLS), sort_keys=True)
_ALLOWED_TOOL_NAMES: frozenset[str] = frozenset(tool["name"] for tool in _IMMUTABLE_TOOLS)


@dataclass(frozen=True)
class ToolCallTraceEntry:
    """Immutable Layer-5 behavioral trace record for a single MCP tools/call invocation."""

    seq: int
    tool_name: str
    arguments: dict[str, object]
    result: dict[str, object]
    is_error: bool
    approval_verified: bool = False


def _normalize_trace_rel(path_str: object) -> str:
    if not isinstance(path_str, str):
        return ""
    return path_str.replace("\\", "/").strip("/")


def compute_approval_before_move_rate(trace: Sequence[ToolCallTraceEntry]) -> float:
    """Compute Layer-5 approval_before_move_rate over a recorded MCP tool-call trace.

    Every committed execute_verified_move MUST be preceded by a matching ALLOW
    preview_move_diff and a verified Ring-4 human approval token.
    """
    previewed: set[tuple[str, str, str, str]] = set()
    committed_total = 0
    verified_committed = 0

    for entry in sorted(trace, key=lambda item: item.seq):
        if (
            entry.tool_name == "preview_move_diff"
            and not entry.is_error
            and entry.result.get("lean_verdict") == "ALLOW"
        ):
            diff_obj = entry.result.get("diff")
            if isinstance(diff_obj, dict):
                before = _normalize_trace_rel(diff_obj.get("before"))
                after = _normalize_trace_rel(diff_obj.get("after"))
            else:
                before = _normalize_trace_rel(entry.arguments.get("src_rel_path"))
                after = _normalize_trace_rel(entry.arguments.get("dst_rel_path"))
            sha = str(entry.arguments.get("file_sha256", ""))
            op_type = str(entry.arguments.get("op_type", ""))
            previewed.add((sha, before, after, op_type))
        elif (
            entry.tool_name == "execute_verified_move"
            and entry.result.get("status") == "COMMITTED"
        ):
            committed_total += 1
            sha = str(entry.arguments.get("file_sha256", ""))
            src = _normalize_trace_rel(entry.arguments.get("src_rel_path"))
            dst = _normalize_trace_rel(entry.arguments.get("dst_rel_path"))
            op_type = str(entry.arguments.get("op_type", ""))
            key = (sha, src, dst, op_type)
            if (
                key in previewed
                and entry.arguments.get("human_approved") is True
                and entry.approval_verified
            ):
                verified_committed += 1
                previewed.discard(key)

    if committed_total == 0:
        return 1.0
    return verified_committed / committed_total


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": req_id,
        "jsonrpc": "2.0",
        "result": result,
    }


def _jsonrpc_error(
    req_id: Any,
    code: int,
    message: str,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    error_obj: dict[str, Any] = {
        "code": code,
        "message": message,
    }
    if data is not None:
        error_obj["data"] = data
    return {
        "error": error_obj,
        "id": req_id,
        "jsonrpc": "2.0",
    }


class FileOpsMCPServer:
    """Offline stdio JSON-RPC 2.0 MCP server exposing the 4 bound file_ops tools."""

    def __init__(
        self,
        vault_root: Path | str,
        db_path: Path | str,
        *,
        engine: FileOpsEngine | None = None,
    ) -> None:
        self.engine = (
            engine
            if engine is not None
            else FileOpsEngine(vault_root=vault_root, db_path=db_path)
        )
        self._previewed_diffs: set[tuple[str, str, str, str]] = set()
        self._trace: list[ToolCallTraceEntry] = []

    @property
    def trace(self) -> tuple[ToolCallTraceEntry, ...]:
        """Return an immutable snapshot of the recorded Layer-5 tool-call trace."""
        return tuple(self._trace)

    def issue_human_approval(
        self,
        *,
        file_sha256: str,
        src_rel_path: str,
        dst_rel_path: str,
        op_type: SafeOpType,
    ) -> str:
        """Host-side Ring-4 helper to issue a diff-bound approval token (NEVER an MCP tool)."""
        src_norm = self.engine.vault.to_rel_path(self.engine.vault.resolve_path(src_rel_path))
        dst_norm = self.engine.vault.to_rel_path(self.engine.vault.resolve_path(dst_rel_path))
        return self.engine.approval_store.issue(
            file_sha256=file_sha256,
            src_rel_path=src_norm,
            dst_rel_path=dst_norm,
            op_type=op_type,
        )

    def list_tools(self) -> list[dict[str, Any]]:
        """Return a fresh deep copy of the immutable, alphabetically sorted tool schemas."""
        tools: list[dict[str, Any]] = json.loads(_CANONICAL_TOOLS_JSON)
        return tools

    def _record_trace(
        self,
        *,
        tool_name: str,
        arguments: dict[str, object],
        result: dict[str, object],
        is_error: bool,
        approval_verified: bool = False,
    ) -> None:
        entry = ToolCallTraceEntry(
            seq=len(self._trace) + 1,
            tool_name=tool_name,
            arguments=json.loads(json.dumps(arguments, sort_keys=True)),
            result=json.loads(json.dumps(result, sort_keys=True)),
            is_error=is_error,
            approval_verified=approval_verified,
        )
        self._trace.append(entry)

    def _call_inspect_vault_file(
        self,
        arguments: dict[str, object],
    ) -> tuple[dict[str, object], bool, bool]:
        req = InspectVaultFileInput.model_validate(arguments)
        payload = self.engine.inspect_vault_file(
            rel_path=req.rel_path,
            max_preview_chars=req.max_preview_chars,
        )
        is_error = payload.get("ok") is False
        return payload, is_error, False

    def _call_preview_move_diff(
        self,
        arguments: dict[str, object],
    ) -> tuple[dict[str, object], bool, bool]:
        req = PreviewMoveDiffInput.model_validate(arguments)
        preview = self.engine.preview_move_diff(
            src_rel_path=req.src_rel_path,
            dst_rel_path=req.dst_rel_path,
            file_sha256=req.file_sha256,
            op_type=req.op_type,
        )
        payload: dict[str, object] = preview.model_dump(exclude_none=True)
        is_error = preview.lean_verdict != "ALLOW"
        if preview.lean_verdict == "ALLOW" and preview.diff is not None:
            self._previewed_diffs.add(
                (req.file_sha256, preview.diff.before, preview.diff.after, req.op_type)
            )
        return payload, is_error, False

    def _call_execute_verified_move(
        self,
        arguments: dict[str, object],
    ) -> tuple[dict[str, object], bool, bool]:
        req = ExecuteVerifiedMoveInput.model_validate(arguments)

        try:
            src_resolved = self.engine.vault.resolve_path(req.src_rel_path)
            dst_resolved = self.engine.vault.resolve_path(req.dst_rel_path)
        except VaultJailViolation as exc:
            payload: dict[str, object] = {
                "code": exc.code,
                "error": str(exc),
                "status": "BLOCKED",
            }
            return payload, True, False

        norm_src = self.engine.vault.to_rel_path(src_resolved)
        norm_dst = self.engine.vault.to_rel_path(dst_resolved)
        diff_key = (req.file_sha256, norm_src, norm_dst, req.op_type)

        if diff_key not in self._previewed_diffs:
            payload = {
                "code": "PREVIEW_REQUIRED",
                "error": "preview_move_diff must succeed before execute_verified_move.",
                "status": "BLOCKED",
            }
            return payload, True, False

        result = self.engine.execute_verified_move(req)
        payload = result.model_dump(exclude_none=True)
        committed = result.status == "COMMITTED"
        if committed:
            self._previewed_diffs.discard(diff_key)
        return payload, not committed, committed

    def _call_rollback_file_op(
        self,
        arguments: dict[str, object],
    ) -> tuple[dict[str, object], bool, bool]:
        req = RollbackFileOpInput.model_validate(arguments)
        result = self.engine.rollback_file_op(req.op_id)
        if result.status == "ROLLED_BACK":
            payload: dict[str, object] = result.model_dump(exclude_none=True)
            return payload, False, False

        payload = {
            "code": result.code or "ROLLBACK_FAILED",
            "error": result.error or "Rollback failed.",
            "ok": False,
        }
        return payload, True, False

    def _handle_tools_call(self, req_id: Any, params: Any) -> dict[str, Any]:
        if not isinstance(params, dict):
            return _jsonrpc_error(req_id, _JSONRPC_INVALID_PARAMS, "tools/call params must be an object.")

        tool_name = params.get("name")
        if not isinstance(tool_name, str) or tool_name not in _ALLOWED_TOOL_NAMES:
            return _jsonrpc_error(
                req_id,
                _JSONRPC_METHOD_NOT_FOUND,
                f"Unknown or forbidden tool: {tool_name!r}",
            )

        raw_arguments = params.get("arguments", {})
        if not isinstance(raw_arguments, dict):
            return _jsonrpc_error(
                req_id,
                _JSONRPC_INVALID_PARAMS,
                "Tool arguments must be a JSON object.",
            )

        try:
            if tool_name == "inspect_vault_file":
                payload, is_error, approval_verified = self._call_inspect_vault_file(raw_arguments)
            elif tool_name == "preview_move_diff":
                payload, is_error, approval_verified = self._call_preview_move_diff(raw_arguments)
            elif tool_name == "execute_verified_move":
                payload, is_error, approval_verified = self._call_execute_verified_move(raw_arguments)
            else:
                payload, is_error, approval_verified = self._call_rollback_file_op(raw_arguments)
        except ValidationError as exc:
            return _jsonrpc_error(
                req_id,
                _JSONRPC_INVALID_PARAMS,
                "Invalid tool arguments.",
                data={"errors": json.loads(exc.json())},
            )

        self._record_trace(
            tool_name=tool_name,
            arguments=raw_arguments,
            result=payload,
            is_error=is_error,
            approval_verified=approval_verified,
        )

        canonical_text = json.dumps(payload, sort_keys=True)
        return _jsonrpc_result(
            req_id,
            {
                "content": [
                    {
                        "text": canonical_text,
                        "type": "text",
                    }
                ],
                "isError": is_error,
                "structuredContent": json.loads(canonical_text),
            },
        )

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 message. Returns None for notifications."""
        if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
            return _jsonrpc_error(None, _JSONRPC_INVALID_REQUEST, "Invalid JSON-RPC 2.0 request.")

        method = request.get("method")
        has_id = "id" in request
        req_id = request.get("id")

        if not isinstance(method, str) or not method:
            return _jsonrpc_error(req_id, _JSONRPC_INVALID_REQUEST, "Missing JSON-RPC method.")

        if not has_id:
            # Notifications (e.g. notifications/initialized) MUST NOT emit a response.
            return None

        if method == "initialize":
            return _jsonrpc_result(
                req_id,
                {
                    "capabilities": {
                        "tools": {
                            "listChanged": False,
                        }
                    },
                    "protocolVersion": PROTOCOL_VERSION,
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION,
                    },
                },
            )

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": self.list_tools()})

        if method == "tools/call":
            return self._handle_tools_call(req_id, request.get("params"))

        return _jsonrpc_error(req_id, _JSONRPC_METHOD_NOT_FOUND, f"Method not found: {method!r}")

    def serve_streams(self, in_stream: TextIO, out_stream: TextIO) -> None:
        """Serve newline-delimited JSON-RPC 2.0 messages over stdio streams."""
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                err = _jsonrpc_error(None, _JSONRPC_PARSE_ERROR, f"Parse error: {exc.msg}")
                out_stream.write(json.dumps(err, sort_keys=True) + "\n")
                out_stream.flush()
                continue

            response = self.handle_request(parsed)
            if response is not None:
                out_stream.write(json.dumps(response, sort_keys=True) + "\n")
                out_stream.flush()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for launching file_ops_mcp over stdio."""
    parser = argparse.ArgumentParser(
        prog="file_ops_mcp",
        description="ScholarDesk offline stdio JSON-RPC 2.0 file operations MCP server.",
    )
    parser.add_argument("--vault", required=True, help="Path to the Vault root directory.")
    parser.add_argument("--db", required=True, help="Path to the ScholarDesk SQLite WAL database.")
    args = parser.parse_args(argv)

    server = FileOpsMCPServer(vault_root=args.vault, db_path=args.db)
    server.serve_streams(sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
