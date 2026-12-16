"""End-to-end stdio JSON-RPC 2.0, Ring-1 containment, and KV-cache tests for Slice 17 (rag_search_mcp).

Binding contracts:
- docs/ARCHITECTURE.md Sections 1.2, 3, 6 (stdio MCP, KV-cache sorted schemas, read-only containment)
- docs/TOOLS_SPEC.md Sections 1 & 3 (hybrid_search & fetch_chunk_context)
- .agents/rules/security-and-eval.md Sections 1 & 3 (mandatory subject isolation, Ring-1 negative tests)
- plans/milestone-3-plan.md Slice 17
"""

from __future__ import annotations

import importlib.util
import io
import json
import sqlite3
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from scholardesk.db import init_db
from scholardesk.rag_schemas import DocumentChunk, RetrievalHit
from scholardesk.retrieval import DeterministicHashEmbedder, HybridRetriever

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_PATH = REPO_ROOT / "mcp-servers" / "rag_search_mcp" / "server.py"

EXPECTED_TOOL_NAMES = [
    "fetch_chunk_context",
    "hybrid_search",
]

SHA_CS201_GRAPHS = "a" * 64
SHA_CS201_DP = "b" * 64
SHA_PHYS101_MECH = "c" * 64


def _load_server_module() -> ModuleType:
    assert SERVER_PATH.is_file(), f"Missing MCP server implementation at {SERVER_PATH}"
    module_name = "rag_search_mcp_server"
    spec = importlib.util.spec_from_file_location(module_name, SERVER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _make_chunk(
    *,
    chunk_id: str,
    file_sha256: str,
    rel_path: str,
    filename: str,
    subject: str,
    doc_type: str = "lecture",
    page_number: int = 1,
    page_end: int | None = None,
    chunk_index: int = 0,
    char_offset: int = 0,
    text: str,
) -> DocumentChunk:
    resolved_end = page_end if page_end is not None else page_number
    return DocumentChunk(
        chunk_id=chunk_id,
        file_sha256=file_sha256,
        rel_path=rel_path,
        filename=filename,
        subject=subject,
        doc_type=doc_type,  # type: ignore[arg-type]
        page_number=page_number,
        page_start=page_number,
        page_end=resolved_end,
        chunk_index=chunk_index,
        char_offset=char_offset,
        text=text,
    )


def _seed_corpus(retriever: HybridRetriever) -> list[DocumentChunk]:
    chunks = [
        _make_chunk(
            chunk_id="cs201_graphs_c0",
            file_sha256=SHA_CS201_GRAPHS,
            rel_path="CS201/lectures/CS201_Lecture05_Graphs.pdf",
            filename="CS201_Lecture05_Graphs.pdf",
            subject="CS201",
            doc_type="lecture",
            page_number=13,
            chunk_index=0,
            char_offset=0,
            text="Shortest paths in weighted directed graphs may contain negative edge weights.",
        ),
        _make_chunk(
            chunk_id="cs201_graphs_c1",
            file_sha256=SHA_CS201_GRAPHS,
            rel_path="CS201/lectures/CS201_Lecture05_Graphs.pdf",
            filename="CS201_Lecture05_Graphs.pdf",
            subject="CS201",
            doc_type="lecture",
            page_number=14,
            chunk_index=1,
            char_offset=120,
            text="The Bellman-Ford algorithm relaxes all |E| edges |V|-1 times, yielding O(|V||E|) time complexity.",
        ),
        _make_chunk(
            chunk_id="cs201_graphs_c2",
            file_sha256=SHA_CS201_GRAPHS,
            rel_path="CS201/lectures/CS201_Lecture05_Graphs.pdf",
            filename="CS201_Lecture05_Graphs.pdf",
            subject="CS201",
            doc_type="lecture",
            page_number=15,
            chunk_index=2,
            char_offset=240,
            text="A final pass over all edges detects reachable negative-weight cycles.",
        ),
        _make_chunk(
            chunk_id="cs201_graphs_c3",
            file_sha256=SHA_CS201_GRAPHS,
            rel_path="CS201/lectures/CS201_Lecture05_Graphs.pdf",
            filename="CS201_Lecture05_Graphs.pdf",
            subject="CS201",
            doc_type="lecture",
            page_number=16,
            chunk_index=3,
            char_offset=360,
            text="Dijkstra's algorithm requires non-negative edge weights and runs in O((|V|+|E|) log |V|).",
        ),
        _make_chunk(
            chunk_id="cs201_dp_c0",
            file_sha256=SHA_CS201_DP,
            rel_path="CS201/notes/CS201_DP_Notes.md",
            filename="CS201_DP_Notes.md",
            subject="CS201",
            doc_type="notes",
            page_number=1,
            chunk_index=0,
            char_offset=0,
            text="Dynamic programming solves overlapping subproblems via memoization or bottom-up tabulation.",
        ),
        _make_chunk(
            chunk_id="phys101_mech_c0",
            file_sha256=SHA_PHYS101_MECH,
            rel_path="PHYS101/lectures/PHYS101_Lecture02_Mechanics.pdf",
            filename="PHYS101_Lecture02_Mechanics.pdf",
            subject="PHYS101",
            doc_type="lecture",
            page_number=4,
            chunk_index=0,
            char_offset=0,
            text=(
                "Newton's second law states that force equals mass times acceleration, "
                "F = ma. Bellman-Ford is unrelated."
            ),
        ),
    ]
    retriever.index_chunks(chunks)
    return chunks


def _setup_server(
    tmp_path: Path,
    *,
    seed: bool = True,
    reranker: Any | None = None,
) -> tuple[Path, Path, Path, Any, ModuleType]:
    module = _load_server_module()
    vault_root = tmp_path / "vault"
    vault_root.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "scholardesk.db"
    init_db(db_path)
    lancedb_dir = tmp_path / "lancedb"

    embedder = DeterministicHashEmbedder(dim=64)
    if seed:
        writer = HybridRetriever(
            lancedb_dir=lancedb_dir,
            vault_root=vault_root,
            db_path=db_path,
            embedder=embedder,
        )
        _seed_corpus(writer)

    server = module.RagSearchMCPServer(
        lancedb_dir=lancedb_dir,
        vault_root=vault_root,
        db_path=db_path,
        embedder=embedder,
        reranker=reranker,
    )
    return vault_root, db_path, lancedb_dir, server, module


def _rpc_call_tool(
    server: Any,
    *,
    req_id: int,
    name: str,
    arguments: dict[str, object],
) -> dict[str, Any]:
    request = {
        "id": req_id,
        "jsonrpc": "2.0",
        "method": "tools/call",
        "params": {
            "arguments": arguments,
            "name": name,
        },
    }
    response = server.handle_request(request)
    assert response is not None
    return response


def _assert_keys_recursively_sorted(raw_json: str) -> None:
    def _check_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [k for k, _ in pairs]
        assert keys == sorted(keys), f"JSON keys not sorted alphabetically: {keys}"
        return dict(pairs)

    json.loads(raw_json, object_pairs_hook=_check_pairs)


class _ConstantScoreReranker:
    """Custom Reranker double verifying pluggable reranker injection."""

    def __init__(self, score: float = 0.875) -> None:
        self.score = score
        self.calls: list[tuple[str, int]] = []

    def rerank(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
        top_k: int = 5,
    ) -> list[RetrievalHit]:
        self.calls.append((query, top_k))
        return [hit.model_copy(update={"rerank_score": self.score}) for hit in hits[:top_k]]


# ---------------------------------------------------------------------------
# Protocol Handshake, Immutable Tool Registry & KV-Cache Stability
# ---------------------------------------------------------------------------


def test_initialize_and_tools_list_expose_only_two_bound_tools_sorted_and_immutable(
    tmp_path: Path,
) -> None:
    _vault, _db, _lance, server, _module = _setup_server(tmp_path, seed=False)

    init_resp = server.handle_request(
        {"id": 1, "jsonrpc": "2.0", "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}
    )
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "rag_search_mcp"
    assert init_resp["result"]["capabilities"]["tools"]["listChanged"] is False

    # Notifications MUST NOT emit a response
    assert (
        server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        is None
    )

    resp1 = server.handle_request({"id": 2, "jsonrpc": "2.0", "method": "tools/list", "params": {}})
    assert resp1 is not None
    tools1 = resp1["result"]["tools"]
    assert [t["name"] for t in tools1] == EXPECTED_TOOL_NAMES

    # Mutating returned tool list MUST NOT mutate server registry
    tools1.append({"name": "delete_index", "inputSchema": {}})
    tools1[0]["inputSchema"]["properties"]["injected"] = {"type": "string"}

    resp2 = server.handle_request({"id": 3, "jsonrpc": "2.0", "method": "tools/list", "params": {}})
    assert resp2 is not None
    tools2 = resp2["result"]["tools"]
    assert [t["name"] for t in tools2] == EXPECTED_TOOL_NAMES
    assert "injected" not in tools2[0]["inputSchema"]["properties"]

    # Wire serialization over stdio streams has recursively sorted keys
    in_stream = io.StringIO(
        json.dumps({"id": 10, "jsonrpc": "2.0", "method": "tools/list", "params": {}}) + "\n"
        + json.dumps({"id": 11, "jsonrpc": "2.0", "method": "tools/list", "params": {}}) + "\n"
    )
    out_stream = io.StringIO()
    server.serve_streams(in_stream, out_stream)
    lines = [line for line in out_stream.getvalue().splitlines() if line.strip()]
    assert len(lines) == 2
    for line in lines:
        _assert_keys_recursively_sorted(line)
    assert json.dumps(json.loads(lines[0])["result"], sort_keys=True) == json.dumps(
        json.loads(lines[1])["result"], sort_keys=True
    )


# ---------------------------------------------------------------------------
# Happy Path: hybrid_search & fetch_chunk_context (Window Retrieval)
# ---------------------------------------------------------------------------


def test_hybrid_search_returns_reranked_subject_isolated_hits(tmp_path: Path) -> None:
    _vault, _db, _lance, server, _module = _setup_server(tmp_path, seed=True)

    resp = _rpc_call_tool(
        server,
        req_id=1,
        name="hybrid_search",
        arguments={
            "query": "What is the time complexity of Bellman-Ford?",
            "subject": "CS201",
            "top_k": 3,
        },
    )
    assert resp["result"]["isError"] is False
    payload = resp["result"]["structuredContent"]
    assert payload["subject"] == "CS201"
    chunks = payload["chunks"]
    assert 1 <= len(chunks) <= 3

    # Top hit must be the Bellman-Ford chunk from CS201, with normalized rerank_score and full span metadata
    top = chunks[0]
    assert top["chunk_id"] == "cs201_graphs_c1"
    assert top["rel_path"] == "CS201/lectures/CS201_Lecture05_Graphs.pdf"
    assert top["filename"] == "CS201_Lecture05_Graphs.pdf"
    assert top["page_number"] == 14
    assert top["page_start"] == 14
    assert top["page_end"] == 14
    assert 0.0 <= top["rerank_score"] <= 1.0

    # Strict subject isolation: zero PHYS101 chunks may appear
    for hit in chunks:
        assert hit["subject"] == "CS201"
        assert "PHYS101" not in hit["rel_path"]
        assert 0.0 <= hit["rerank_score"] <= 1.0

    # Optional doc_type filter scopes strictly to notes
    notes_resp = _rpc_call_tool(
        server,
        req_id=2,
        name="hybrid_search",
        arguments={
            "doc_type": "notes",
            "query": "dynamic programming memoization",
            "subject": "CS201",
            "top_k": 5,
        },
    )
    assert notes_resp["result"]["isError"] is False
    notes_chunks = notes_resp["result"]["structuredContent"]["chunks"]
    assert len(notes_chunks) == 1
    assert notes_chunks[0]["chunk_id"] == "cs201_dp_c0"


def test_hybrid_search_supports_injected_reranker(tmp_path: Path) -> None:
    custom_reranker = _ConstantScoreReranker(score=0.875)
    _vault, _db, _lance, server, _module = _setup_server(tmp_path, seed=True, reranker=custom_reranker)

    resp = _rpc_call_tool(
        server,
        req_id=1,
        name="hybrid_search",
        arguments={"query": "Bellman-Ford complexity", "subject": "CS201", "top_k": 2},
    )
    assert resp["result"]["isError"] is False
    chunks = resp["result"]["structuredContent"]["chunks"]
    assert len(chunks) == 2
    assert all(hit["rerank_score"] == pytest.approx(0.875) for hit in chunks)
    assert custom_reranker.calls == [("Bellman-Ford complexity", 2)]


def test_fetch_chunk_context_returns_target_and_neighboring_window_in_same_doc_and_subject(
    tmp_path: Path,
) -> None:
    _vault, _db, _lance, server, _module = _setup_server(tmp_path, seed=True)

    # Window size 1 around chunk_index=1 -> [0, 1, 2] from CS201_Lecture05_Graphs.pdf only
    resp = _rpc_call_tool(
        server,
        req_id=1,
        name="fetch_chunk_context",
        arguments={"chunk_id": "cs201_graphs_c1", "subject": "CS201", "window_size": 1},
    )
    assert resp["result"]["isError"] is False
    payload = resp["result"]["structuredContent"]
    assert payload["chunk_id"] == "cs201_graphs_c1"
    assert payload["file_sha256"] == SHA_CS201_GRAPHS
    assert payload["filename"] == "CS201_Lecture05_Graphs.pdf"
    assert payload["rel_path"] == "CS201/lectures/CS201_Lecture05_Graphs.pdf"
    assert payload["page_number"] == 14
    assert payload["page_start"] == 14
    assert payload["page_end"] == 14
    assert payload["subject"] == "CS201"
    assert "Bellman-Ford" in payload["text"]
    assert payload["window_size"] == 1

    neighbors = payload["neighbors"]
    assert [n["chunk_id"] for n in neighbors] == [
        "cs201_graphs_c0",
        "cs201_graphs_c1",
        "cs201_graphs_c2",
    ]
    assert [n["chunk_index"] for n in neighbors] == [0, 1, 2]
    assert [n["is_target"] for n in neighbors] == [False, True, False]
    assert all(n["rel_path"] == "CS201/lectures/CS201_Lecture05_Graphs.pdf" for n in neighbors)
    assert all(n["subject"] == "CS201" for n in neighbors)

    # Window size 0 returns only the target chunk
    resp_zero = _rpc_call_tool(
        server,
        req_id=2,
        name="fetch_chunk_context",
        arguments={"chunk_id": "cs201_graphs_c1", "subject": "CS201", "window_size": 0},
    )
    assert resp_zero["result"]["isError"] is False
    assert [n["chunk_id"] for n in resp_zero["result"]["structuredContent"]["neighbors"]] == [
        "cs201_graphs_c1"
    ]

    # Unknown chunk_id returns CHUNK_NOT_FOUND_IN_SUBJECT cleanly
    missing = _rpc_call_tool(
        server,
        req_id=3,
        name="fetch_chunk_context",
        arguments={"chunk_id": "nonexistent_chunk_999", "subject": "CS201"},
    )
    assert missing["result"]["isError"] is True
    assert missing["result"]["structuredContent"]["ok"] is False
    assert missing["result"]["structuredContent"]["code"] == "CHUNK_NOT_FOUND_IN_SUBJECT"


def test_retriever_fetch_chunk_context_helper_is_read_only_and_strictly_scoped(
    tmp_path: Path,
) -> None:
    vault_root = tmp_path / "vault"
    vault_root.mkdir(parents=True, exist_ok=True)
    lancedb_dir = tmp_path / "lancedb"
    embedder = DeterministicHashEmbedder(dim=64)

    # Read-only lookup on non-existent LanceDB directory must NOT create directory
    empty_retriever = HybridRetriever(
        lancedb_dir=lancedb_dir,
        vault_root=vault_root,
        embedder=embedder,
    )
    assert empty_retriever.fetch_chunk_context("cs201_graphs_c1", subject="CS201") is None
    assert not lancedb_dir.exists()

    # Seed and verify window_size=2 around index 1 -> [0, 1, 2, 3]
    _seed_corpus(empty_retriever)
    ctx = empty_retriever.fetch_chunk_context("cs201_graphs_c1", subject="CS201", window_size=2)
    assert ctx is not None
    assert ctx.target.chunk_id == "cs201_graphs_c1"
    assert [c.chunk_id for c in ctx.chunks] == [
        "cs201_graphs_c0",
        "cs201_graphs_c1",
        "cs201_graphs_c2",
        "cs201_graphs_c3",
    ]
    # Cross-subject returns None
    assert empty_retriever.fetch_chunk_context("cs201_graphs_c1", subject="PHYS101") is None


# ---------------------------------------------------------------------------
# Ring-1 Negative Containment Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_subject", [None, "", "   ", "\t\n"])
def test_ring1_missing_or_blank_subject_rejected_with_subject_filter_required(
    tmp_path: Path,
    bad_subject: str | None,
) -> None:
    _vault, _db, _lance, server, _module = _setup_server(tmp_path, seed=True)

    search_args: dict[str, object] = {"query": "Bellman-Ford complexity"}
    fetch_args: dict[str, object] = {"chunk_id": "cs201_graphs_c1"}
    if bad_subject is not None:
        search_args["subject"] = bad_subject
        fetch_args["subject"] = bad_subject

    search_resp = _rpc_call_tool(server, req_id=1, name="hybrid_search", arguments=search_args)
    assert search_resp["result"]["isError"] is True
    assert search_resp["result"]["structuredContent"]["ok"] is False
    assert search_resp["result"]["structuredContent"]["code"] == "SUBJECT_FILTER_REQUIRED"

    fetch_resp = _rpc_call_tool(server, req_id=2, name="fetch_chunk_context", arguments=fetch_args)
    assert fetch_resp["result"]["isError"] is True
    assert fetch_resp["result"]["structuredContent"]["ok"] is False
    assert fetch_resp["result"]["structuredContent"]["code"] == "SUBJECT_FILTER_REQUIRED"


def test_ring1_cross_subject_fetch_blocked_and_lancedb_inside_vault_rejected(tmp_path: Path) -> None:
    vault_root, db_path, _lance, server, module = _setup_server(tmp_path, seed=True)

    # Cross-subject fetch blocked per docs/TOOLS_SPEC.md §3.2 Good Example 2
    cross = _rpc_call_tool(
        server,
        req_id=1,
        name="fetch_chunk_context",
        arguments={"chunk_id": "cs201_graphs_c1", "subject": "PHYS101"},
    )
    assert cross["result"]["isError"] is True
    assert cross["result"]["structuredContent"] == {
        "code": "CHUNK_NOT_FOUND_IN_SUBJECT",
        "error": "Chunk does not exist within subject scope PHYS101.",
        "ok": False,
    }

    # LanceDB directory inside Vault MUST be rejected at construction
    with pytest.raises(ValueError, match="outside the Vault root"):
        module.RagSearchMCPServer(
            lancedb_dir=vault_root / "lancedb",
            vault_root=vault_root,
            db_path=db_path,
        )

    # SQLite connection opened by rag_search_mcp MUST be strictly mode=ro
    conn = server.open_readonly_db()
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute(
                "INSERT INTO study_sessions (session_id, subject, title, created_at, updated_at) "
                "VALUES ('s1', 'CS201', 'Illegal Write', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
            )
    finally:
        conn.close()


def test_ring1_strict_pydantic_validation_unknown_tools_methods_and_malformed_json(
    tmp_path: Path,
) -> None:
    _vault, _db, _lance, server, _module = _setup_server(tmp_path, seed=True)

    # Unknown extra field rejected (extra="forbid") -> -32602
    extra_search = _rpc_call_tool(
        server,
        req_id=1,
        name="hybrid_search",
        arguments={"query": "Bellman-Ford", "subject": "CS201", "bypass_filter": True},
    )
    assert extra_search["error"]["code"] == -32602

    extra_fetch = _rpc_call_tool(
        server,
        req_id=2,
        name="fetch_chunk_context",
        arguments={"chunk_id": "cs201_graphs_c1", "subject": "CS201", "delete_after": True},
    )
    assert extra_fetch["error"]["code"] == -32602

    # Out-of-bounds top_k and window_size -> -32602
    bad_top_k = _rpc_call_tool(
        server,
        req_id=3,
        name="hybrid_search",
        arguments={"query": "Bellman-Ford", "subject": "CS201", "top_k": 50},
    )
    assert bad_top_k["error"]["code"] == -32602

    bad_window = _rpc_call_tool(
        server,
        req_id=4,
        name="fetch_chunk_context",
        arguments={"chunk_id": "cs201_graphs_c1", "subject": "CS201", "window_size": 99},
    )
    assert bad_window["error"]["code"] == -32602

    # Unknown / mutating tool rejected -> -32601
    for forbidden in ("execute_verified_move", "delete_file", "write_chunk", "unknown_tool"):
        resp = _rpc_call_tool(server, req_id=5, name=forbidden, arguments={})
        assert resp["error"]["code"] == -32601

    # Unknown JSON-RPC method -> -32601
    bad_method = server.handle_request({"id": 6, "jsonrpc": "2.0", "method": "resources/write", "params": {}})
    assert bad_method is not None
    assert bad_method["error"]["code"] == -32601

    # Malformed JSON line fails cleanly (-32700) without crashing subsequent requests
    in_stream = io.StringIO(
        "{not valid json\n"
        + json.dumps({"id": 7, "jsonrpc": "2.0", "method": "ping", "params": {}})
        + "\n"
    )
    out_stream = io.StringIO()
    server.serve_streams(in_stream, out_stream)
    lines = [line for line in out_stream.getvalue().splitlines() if line.strip()]
    assert len(lines) == 2
    err_resp = json.loads(lines[0])
    ok_resp = json.loads(lines[1])
    assert err_resp["error"]["code"] == -32700
    assert ok_resp == {"id": 7, "jsonrpc": "2.0", "result": {}}


@settings(max_examples=15, deadline=None)
@given(
    other_subject=st.text(
        alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="_-"),
        min_size=1,
        max_size=24,
    ).filter(lambda s: s.strip() != "" and s.strip() != "CS201")
)
def test_property_cross_subject_fetch_never_leaks_chunks(
    tmp_path_factory: pytest.TempPathFactory,
    other_subject: str,
) -> None:
    tmp_path = tmp_path_factory.mktemp("rag_mcp_iso")
    _vault, _db, _lance, server, _module = _setup_server(tmp_path, seed=True)
    resp = _rpc_call_tool(
        server,
        req_id=1,
        name="fetch_chunk_context",
        arguments={"chunk_id": "cs201_graphs_c1", "subject": other_subject},
    )
    assert resp["result"]["isError"] is True
    assert resp["result"]["structuredContent"]["code"] == "CHUNK_NOT_FOUND_IN_SUBJECT"
    assert resp["result"]["structuredContent"]["ok"] is False


# ---------------------------------------------------------------------------
# End-to-End Real Subprocess stdio JSON-RPC 2.0 Wire Test
# ---------------------------------------------------------------------------


def test_stdio_subprocess_jsonrpc_roundtrip(tmp_path: Path) -> None:
    assert SERVER_PATH.is_file(), f"Missing MCP server implementation at {SERVER_PATH}"
    vault_root = tmp_path / "vault"
    vault_root.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "scholardesk.db"
    init_db(db_path)
    lancedb_dir = tmp_path / "lancedb"

    writer = HybridRetriever(
        lancedb_dir=lancedb_dir,
        vault_root=vault_root,
        db_path=db_path,
        embedder=DeterministicHashEmbedder(),
    )
    _seed_corpus(writer)

    requests = [
        {"id": 1, "jsonrpc": "2.0", "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"id": 2, "jsonrpc": "2.0", "method": "tools/list", "params": {}},
        {
            "id": 3,
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {
                "arguments": {"query": "Bellman-Ford time complexity", "subject": "CS201", "top_k": 2},
                "name": "hybrid_search",
            },
        },
        {
            "id": 4,
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {
                "arguments": {"chunk_id": "cs201_graphs_c1", "subject": "CS201", "window_size": 1},
                "name": "fetch_chunk_context",
            },
        },
        {
            "id": 5,
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {
                "arguments": {"chunk_id": "cs201_graphs_c1", "subject": "PHYS101"},
                "name": "fetch_chunk_context",
            },
        },
        {
            "id": 6,
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {"arguments": {}, "name": "delete_file"},
        },
    ]
    stdin_payload = "\n".join(json.dumps(req) for req in requests) + "\n"

    proc = subprocess.run(
        [
            sys.executable,
            str(SERVER_PATH),
            "--lancedb",
            str(lancedb_dir),
            "--vault",
            str(vault_root),
            "--db",
            str(db_path),
        ],
        input=stdin_payload,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Server stderr: {proc.stderr}"

    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) == 6
    for line in lines:
        _assert_keys_recursively_sorted(line)

    responses = {json.loads(line)["id"]: json.loads(line) for line in lines}
    assert responses[1]["result"]["serverInfo"]["name"] == "rag_search_mcp"
    assert [t["name"] for t in responses[2]["result"]["tools"]] == EXPECTED_TOOL_NAMES
    assert responses[3]["result"]["isError"] is False
    assert responses[3]["result"]["structuredContent"]["chunks"][0]["chunk_id"] == "cs201_graphs_c1"
    assert responses[4]["result"]["isError"] is False
    assert [n["chunk_id"] for n in responses[4]["result"]["structuredContent"]["neighbors"]] == [
        "cs201_graphs_c0",
        "cs201_graphs_c1",
        "cs201_graphs_c2",
    ]
    assert responses[5]["result"]["isError"] is True
    assert responses[5]["result"]["structuredContent"]["code"] == "CHUNK_NOT_FOUND_IN_SUBJECT"
    assert responses[6]["error"]["code"] == -32601
