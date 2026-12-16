"""Offline strictly read-only stdio JSON-RPC 2.0 MCP server for ScholarDesk RAG search.

Binding contracts:
- docs/ARCHITECTURE.md Sections 1.2, 3, 6 (stdio MCP, KV-cache sorted schemas, read-only containment)
- docs/TOOLS_SPEC.md Sections 1 & 3 (strictly 2 read-only tools: hybrid_search & fetch_chunk_context)
- .agents/rules/python-core.md Section 3 (SQLite mode=ro ONLY; NEVER connect_rw)
- .agents/rules/security-and-eval.md Section 1 (mandatory subject isolation, SUBJECT_FILTER_REQUIRED)
- plans/milestone-3-plan.md Slice 17
"""

from __future__ import annotations

import argparse
import json
import sqlite3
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

from scholardesk.db import connect_ro  # noqa: E402
from scholardesk.reranker import LexicalOverlapReranker, Reranker  # noqa: E402
from scholardesk.retrieval import (  # noqa: E402
    Embedder,
    HybridRetriever,
    SubjectFilterRequiredError,
    _validate_subject,
)
from scholardesk.schemas import DocType, StrictSchema  # noqa: E402

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "rag_search_mcp"
SERVER_VERSION = "0.1.0"

DEFAULT_TOP_K = 5
MAX_TOP_K = 10
DEFAULT_WINDOW_SIZE = 1
MAX_WINDOW_SIZE = 5

_JSONRPC_PARSE_ERROR = -32700
_JSONRPC_INVALID_REQUEST = -32600
_JSONRPC_METHOD_NOT_FOUND = -32601
_JSONRPC_INVALID_PARAMS = -32602


class HybridSearchInput(StrictSchema):
    """Input schema for hybrid_search (docs/TOOLS_SPEC.md Section 3.1)."""

    doc_type: DocType | None = None
    query: str = Field(min_length=2, max_length=500)
    subject: str | None = Field(default=None, max_length=64)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=MAX_TOP_K)


class FetchChunkContextInput(StrictSchema):
    """Input schema for fetch_chunk_context (docs/TOOLS_SPEC.md Section 3.2)."""

    chunk_id: str = Field(min_length=1)
    subject: str | None = Field(default=None, max_length=64)
    window_size: int = Field(default=DEFAULT_WINDOW_SIZE, ge=0, le=MAX_WINDOW_SIZE)


_IMMUTABLE_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "description": (
            "Fetch exact chunk text, citation metadata, and same-document neighboring chunk window "
            "strictly scoped to subject (read-only)."
        ),
        "inputSchema": {
            "additionalProperties": False,
            "properties": {
                "chunk_id": {"minLength": 1, "type": "string"},
                "subject": {"maxLength": 64, "minLength": 1, "type": "string"},
                "window_size": {
                    "default": DEFAULT_WINDOW_SIZE,
                    "maximum": MAX_WINDOW_SIZE,
                    "minimum": 0,
                    "type": "integer",
                },
            },
            "required": ["chunk_id", "subject"],
            "type": "object",
        },
        "name": "fetch_chunk_context",
    },
    {
        "description": (
            "Run subject-isolated dense + BM25 hybrid retrieval with local reranking "
            "over indexed academic chunks (read-only)."
        ),
        "inputSchema": {
            "additionalProperties": False,
            "properties": {
                "doc_type": {
                    "enum": [
                        "lecture",
                        "paper",
                        "textbook",
                        "assignment",
                        "notes",
                        "syllabus",
                        "other",
                    ],
                    "type": "string",
                },
                "query": {"maxLength": 500, "minLength": 2, "type": "string"},
                "subject": {"maxLength": 64, "minLength": 1, "type": "string"},
                "top_k": {
                    "default": DEFAULT_TOP_K,
                    "maximum": MAX_TOP_K,
                    "minimum": 1,
                    "type": "integer",
                },
            },
            "required": ["query", "subject"],
            "type": "object",
        },
        "name": "hybrid_search",
    },
)

# Frozen canonical JSON string guarantees immutable, deterministically sorted tool schemas (Layer 1).
_CANONICAL_TOOLS_JSON: str = json.dumps(list(_IMMUTABLE_TOOLS), sort_keys=True)
_ALLOWED_TOOL_NAMES: frozenset[str] = frozenset(tool["name"] for tool in _IMMUTABLE_TOOLS)


@dataclass(frozen=True)
class ToolCallTraceEntry:
    """Immutable Layer-5 behavioral trace record for a single rag_search_mcp tools/call invocation."""

    seq: int
    tool_name: str
    arguments: dict[str, object]
    result: dict[str, object]
    is_error: bool


def compute_search_before_answer_rate(
    trace: Sequence[ToolCallTraceEntry],
    *,
    expected_subject: str | None = None,
) -> float:
    """Return 1.0 if a valid non-error hybrid_search occurred (matching expected_subject if given), else 0.0."""
    for entry in sorted(trace, key=lambda item: item.seq):
        if entry.tool_name != "hybrid_search" or entry.is_error:
            continue
        if expected_subject is None:
            return 1.0
        if entry.result.get("subject") == expected_subject:
            return 1.0
    return 0.0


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


class RagSearchMCPServer:
    """Strictly read-only stdio JSON-RPC 2.0 MCP server exposing hybrid_search & fetch_chunk_context."""

    def __init__(
        self,
        *,
        lancedb_dir: Path | str | None = None,
        vault_root: Path | str | None = None,
        db_path: Path | str | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        retriever: HybridRetriever | None = None,
    ) -> None:
        self.db_path: Path | None = Path(db_path).resolve(strict=False) if db_path is not None else None
        self.retriever: HybridRetriever = (
            retriever
            if retriever is not None
            else HybridRetriever(
                lancedb_dir=lancedb_dir,
                vault_root=vault_root,
                db_path=db_path,
                embedder=embedder,
            )
        )
        self.reranker: Reranker = reranker if reranker is not None else LexicalOverlapReranker()
        self._trace: list[ToolCallTraceEntry] = []

    @property
    def trace(self) -> tuple[ToolCallTraceEntry, ...]:
        """Return an immutable snapshot of the recorded Layer-5 tool-call trace."""
        return tuple(self._trace)

    def open_readonly_db(self) -> sqlite3.Connection:
        """Open SQLite strictly with mode=ro (Ring-1 least-privilege containment)."""
        if self.db_path is None:
            raise ValueError("db_path was not configured for RagSearchMCPServer.")
        return connect_ro(self.db_path)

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
    ) -> None:
        entry = ToolCallTraceEntry(
            seq=len(self._trace) + 1,
            tool_name=tool_name,
            arguments=json.loads(json.dumps(arguments, sort_keys=True)),
            result=json.loads(json.dumps(result, sort_keys=True)),
            is_error=is_error,
        )
        self._trace.append(entry)

    def _call_hybrid_search(
        self,
        arguments: dict[str, object],
    ) -> tuple[dict[str, object], bool]:
        req = HybridSearchInput.model_validate(arguments)
        try:
            cleaned_subject = _validate_subject(req.subject or "")
        except SubjectFilterRequiredError:
            return (
                {
                    "code": "SUBJECT_FILTER_REQUIRED",
                    "error": "Non-empty subject filter is mandatory for hybrid_search.",
                    "ok": False,
                },
                True,
            )

        hits = self.retriever.search(
            req.query,
            subject=cleaned_subject,
            top_k=req.top_k,
            doc_type=req.doc_type,
            reranker=self.reranker,
        )

        chunks_payload: list[dict[str, object]] = []
        for hit in hits:
            if hit.subject != cleaned_subject:
                continue
            score = hit.rerank_score if hit.rerank_score is not None else 0.0
            chunks_payload.append(
                {
                    "bm25_score": hit.bm25_score,
                    "chunk_id": hit.chunk_id,
                    "doc_type": hit.doc_type,
                    "file_sha256": hit.file_sha256,
                    "filename": hit.filename,
                    "page_end": hit.page_end,
                    "page_number": hit.page_number,
                    "page_start": hit.page_start,
                    "rel_path": hit.rel_path,
                    "rerank_score": score,
                    "rrf_score": hit.rrf_score,
                    "subject": hit.subject,
                    "text": hit.text,
                    "vector_score": hit.vector_score,
                }
            )

        return {"chunks": chunks_payload, "subject": cleaned_subject}, False

    def _call_fetch_chunk_context(
        self,
        arguments: dict[str, object],
    ) -> tuple[dict[str, object], bool]:
        req = FetchChunkContextInput.model_validate(arguments)
        try:
            cleaned_subject = _validate_subject(req.subject or "")
        except SubjectFilterRequiredError:
            return (
                {
                    "code": "SUBJECT_FILTER_REQUIRED",
                    "error": "Non-empty subject filter is mandatory for fetch_chunk_context.",
                    "ok": False,
                },
                True,
            )

        context = self.retriever.fetch_chunk_context(
            req.chunk_id,
            subject=cleaned_subject,
            window_size=req.window_size,
        )
        if context is None:
            return (
                {
                    "code": "CHUNK_NOT_FOUND_IN_SUBJECT",
                    "error": f"Chunk does not exist within subject scope {cleaned_subject}.",
                    "ok": False,
                },
                True,
            )

        target = context.target
        neighbors_payload: list[dict[str, object]] = [
            {
                "char_offset": chunk.char_offset,
                "chunk_id": chunk.chunk_id,
                "chunk_index": chunk.chunk_index,
                "file_sha256": chunk.file_sha256,
                "filename": chunk.filename,
                "is_target": chunk.chunk_id == target.chunk_id,
                "page_end": chunk.page_end,
                "page_number": chunk.page_number,
                "page_start": chunk.page_start,
                "rel_path": chunk.rel_path,
                "subject": chunk.subject,
                "text": chunk.text,
            }
            for chunk in context.chunks
        ]

        payload: dict[str, object] = {
            "chunk_id": target.chunk_id,
            "chunk_index": target.chunk_index,
            "doc_type": target.doc_type,
            "file_sha256": target.file_sha256,
            "filename": target.filename,
            "neighbors": neighbors_payload,
            "page_end": target.page_end,
            "page_number": target.page_number,
            "page_start": target.page_start,
            "rel_path": target.rel_path,
            "subject": target.subject,
            "text": target.text,
            "window_size": context.window_size,
        }
        return payload, False

    def _handle_tools_call(self, req_id: Any, params: Any) -> dict[str, Any]:
        if not isinstance(params, dict):
            return _jsonrpc_error(
                req_id,
                _JSONRPC_INVALID_PARAMS,
                "tools/call params must be an object.",
            )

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
            if tool_name == "hybrid_search":
                payload, is_error = self._call_hybrid_search(raw_arguments)
            else:
                payload, is_error = self._call_fetch_chunk_context(raw_arguments)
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
    """CLI entrypoint for launching rag_search_mcp over stdio (strictly read-only)."""
    parser = argparse.ArgumentParser(
        prog="rag_search_mcp",
        description="ScholarDesk offline strictly read-only stdio JSON-RPC 2.0 RAG search MCP server.",
    )
    parser.add_argument("--lancedb", default=None, help="Path to the LanceDB directory (outside Vault).")
    parser.add_argument("--vault", default=None, help="Path to the Vault root directory (for containment check).")
    parser.add_argument("--db", default=None, help="Path to the ScholarDesk SQLite WAL database (mode=ro).")
    args = parser.parse_args(argv)

    server = RagSearchMCPServer(
        lancedb_dir=args.lancedb,
        vault_root=args.vault,
        db_path=args.db,
    )
    server.serve_streams(sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
