"""End-to-end stdio JSON-RPC 2.0, Ring-1 containment, and Layer-5 trace tests for Slice 7.

Binding contracts:
- docs/ARCHITECTURE.md Sections 3-6 (stdio MCP, KV-cache sorted schemas, fail-closed gate)
- docs/TOOLS_SPEC.md Sections 1 & 2.1-2.4 (file_ops_mcp schemas and Good Examples)
- docs/HARNESS_AND_EVALS.md Sections 1 & 2.2 (Ring-1 negative containment, approval_before_move_rate == 1.0)
- plans/milestone-1-core-organizer.md Slice 7
"""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from scholardesk.db import init_db
from scholardesk.vault import compute_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_PATH = REPO_ROOT / "mcp-servers" / "file_ops_mcp" / "server.py"

EXPECTED_TOOL_NAMES = [
    "execute_verified_move",
    "inspect_vault_file",
    "preview_move_diff",
    "rollback_file_op",
]


def _load_server_module() -> ModuleType:
    assert SERVER_PATH.is_file(), f"Missing MCP server implementation at {SERVER_PATH}"
    module_name = "file_ops_mcp_server"
    spec = importlib.util.spec_from_file_location(module_name, SERVER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _setup_server(tmp_path: Path) -> tuple[Path, Path, Any, ModuleType]:
    module = _load_server_module()
    vault_root = tmp_path / "vault"
    vault_root.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "scholardesk.db"
    init_db(db_path)
    server = module.FileOpsMCPServer(vault_root=vault_root, db_path=db_path)
    return vault_root, db_path, server, module


def _write_vault_file(vault_root: Path, rel_path: str, data: bytes) -> tuple[Path, str]:
    target = vault_root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target, compute_sha256(target)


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
    """Assert that every JSON object in raw_json has keys in strict alphabetical order."""

    def _check_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [k for k, _ in pairs]
        assert keys == sorted(keys), f"JSON keys not sorted alphabetically: {keys}"
        return dict(pairs)

    json.loads(raw_json, object_pairs_hook=_check_pairs)


# ---------------------------------------------------------------------------
# Layer 1: Immutable Tool Registry & KV-Cache Alphabetical Key Stability
# ---------------------------------------------------------------------------


def test_tools_list_exposes_only_four_bound_tools_and_is_immutable_and_sorted(tmp_path: Path) -> None:
    _vault_root, _db_path, server, _module = _setup_server(tmp_path)

    resp1 = server.handle_request({"id": 1, "jsonrpc": "2.0", "method": "tools/list", "params": {}})
    assert resp1 is not None
    assert "result" in resp1
    tools1 = resp1["result"]["tools"]
    names1 = [t["name"] for t in tools1]

    # Exact 4 bound tools, no delete/unlink tool, alphabetical order
    assert names1 == EXPECTED_TOOL_NAMES
    for name in names1:
        assert "delete" not in name.lower()
        assert "remove" not in name.lower()
        assert "unlink" not in name.lower()

    # Mutating returned dict MUST NOT mutate server's immutable registry
    tools1.append({"name": "delete_everything", "inputSchema": {}})
    tools1[0]["inputSchema"]["properties"]["injected"] = {"type": "string"}

    resp2 = server.handle_request({"id": 2, "jsonrpc": "2.0", "method": "tools/list", "params": {}})
    assert resp2 is not None
    tools2 = resp2["result"]["tools"]
    assert [t["name"] for t in tools2] == EXPECTED_TOOL_NAMES
    assert "injected" not in tools2[0]["inputSchema"]["properties"]

    # Deterministic wire serialization over stdio streams with sort_keys=True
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

    parsed_first = json.loads(lines[0])
    parsed_second = json.loads(lines[1])
    assert json.dumps(parsed_first["result"], sort_keys=True) == json.dumps(
        parsed_second["result"], sort_keys=True
    )


def test_tool_schemas_match_tools_spec_section_2(tmp_path: Path) -> None:
    _vault_root, _db_path, server, _module = _setup_server(tmp_path)
    resp = server.handle_request({"id": 1, "jsonrpc": "2.0", "method": "tools/list", "params": {}})
    assert resp is not None
    by_name = {tool["name"]: tool["inputSchema"] for tool in resp["result"]["tools"]}

    assert by_name["inspect_vault_file"] == {
        "additionalProperties": False,
        "properties": {
            "max_preview_chars": {"default": 2000, "maximum": 4000, "minimum": 100, "type": "integer"},
            "rel_path": {"minLength": 1, "type": "string"},
        },
        "required": ["rel_path"],
        "type": "object",
    }
    assert by_name["preview_move_diff"] == {
        "additionalProperties": False,
        "properties": {
            "dst_rel_path": {"minLength": 1, "type": "string"},
            "file_sha256": {"pattern": "^[a-f0-9]{64}$", "type": "string"},
            "op_type": {"enum": ["move", "rename", "archive"], "type": "string"},
            "src_rel_path": {"minLength": 1, "type": "string"},
        },
        "required": ["dst_rel_path", "file_sha256", "op_type", "src_rel_path"],
        "type": "object",
    }
    assert by_name["execute_verified_move"] == {
        "additionalProperties": False,
        "properties": {
            "approval_token": {"minLength": 16, "type": "string"},
            "dst_rel_path": {"minLength": 1, "type": "string"},
            "file_sha256": {"pattern": "^[a-f0-9]{64}$", "type": "string"},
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
    }
    assert by_name["rollback_file_op"] == {
        "additionalProperties": False,
        "properties": {
            "op_id": {"minLength": 1, "type": "string"},
        },
        "required": ["op_id"],
        "type": "object",
    }


# ---------------------------------------------------------------------------
# Good Examples from docs/TOOLS_SPEC.md §2.1-2.4 + Layer-5 Trace Assertion
# ---------------------------------------------------------------------------


def test_full_mcp_workflow_and_layer5_approval_before_move_trace(tmp_path: Path) -> None:
    vault_root, _db_path, server, module = _setup_server(tmp_path)
    src_path, sha = _write_vault_file(
        vault_root,
        "inbox/lec03_final.txt",
        b"CS201 Algorithms - Lecture 3: Dynamic Programming and Memoization",
    )
    dst_rel = "CS201/lectures/CS201_Lecture03_DP.txt"

    # 1. inspect_vault_file (Good Example 1)
    inspect_resp = _rpc_call_tool(
        server,
        req_id=1,
        name="inspect_vault_file",
        arguments={"max_preview_chars": 500, "rel_path": "inbox/lec03_final.txt"},
    )
    assert inspect_resp["result"]["isError"] is False
    inspect_payload = inspect_resp["result"]["structuredContent"]
    assert inspect_payload["exists"] is True
    assert inspect_payload["file_sha256"] == sha
    assert inspect_payload["rel_path"] == "inbox/lec03_final.txt"
    assert "Dynamic Programming" in inspect_payload["preview_text"]

    # 2. preview_move_diff (Good Example 1: Safe Move Allowed)
    preview_resp = _rpc_call_tool(
        server,
        req_id=2,
        name="preview_move_diff",
        arguments={
            "dst_rel_path": dst_rel,
            "file_sha256": sha,
            "op_type": "move",
            "src_rel_path": "inbox/lec03_final.txt",
        },
    )
    assert preview_resp["result"]["isError"] is False
    preview_payload = preview_resp["result"]["structuredContent"]
    assert preview_payload == {
        "collision": False,
        "diff": {
            "after": dst_rel,
            "before": "inbox/lec03_final.txt",
        },
        "lean_verdict": "ALLOW",
        "requires_human_approval": True,
    }

    # 3. Ring-4 host issues single-use diff-bound approval token after human review
    token = server.issue_human_approval(
        file_sha256=sha,
        src_rel_path="inbox/lec03_final.txt",
        dst_rel_path=dst_rel,
        op_type="move",
    )

    # 4. execute_verified_move (Good Example 1: Approved Execution)
    exec_resp = _rpc_call_tool(
        server,
        req_id=3,
        name="execute_verified_move",
        arguments={
            "approval_token": token,
            "dst_rel_path": dst_rel,
            "file_sha256": sha,
            "human_approved": True,
            "op_type": "move",
            "src_rel_path": "inbox/lec03_final.txt",
        },
    )
    assert exec_resp["result"]["isError"] is False
    exec_payload = exec_resp["result"]["structuredContent"]
    assert exec_payload["status"] == "COMMITTED"
    assert exec_payload["rollback_ready"] is True
    op_id = exec_payload["op_id"]
    assert isinstance(op_id, str) and op_id.startswith("op_")
    assert not src_path.exists()
    assert (vault_root / dst_rel).is_file()

    # 5. rollback_file_op (Good Example 1: Successful Rollback)
    rb_resp = _rpc_call_tool(
        server,
        req_id=4,
        name="rollback_file_op",
        arguments={"op_id": op_id},
    )
    assert rb_resp["result"]["isError"] is False
    rb_payload = rb_resp["result"]["structuredContent"]
    assert rb_payload == {
        "op_id": op_id,
        "restored_rel_path": "inbox/lec03_final.txt",
        "status": "ROLLED_BACK",
    }
    assert src_path.is_file()
    assert not (vault_root / dst_rel).exists()

    # 6. Layer-5 Behavioral Trace Assertion
    trace = server.trace
    assert [entry.tool_name for entry in trace] == [
        "inspect_vault_file",
        "preview_move_diff",
        "execute_verified_move",
        "rollback_file_op",
    ]
    assert module.compute_approval_before_move_rate(trace) == 1.0


def test_preview_move_diff_collision_and_unknown_rollback_match_spec(tmp_path: Path) -> None:
    vault_root, _db_path, server, _module = _setup_server(tmp_path)
    _src, sha = _write_vault_file(vault_root, "inbox/lec03_copy.pdf", b"duplicate payload")
    _write_vault_file(vault_root, "CS201/lectures/CS201_Lecture03_DP.pdf", b"existing file")

    # Good Example 2 for preview_move_diff (Destination Collision Blocked)
    collision_resp = _rpc_call_tool(
        server,
        req_id=1,
        name="preview_move_diff",
        arguments={
            "dst_rel_path": "CS201/lectures/CS201_Lecture03_DP.pdf",
            "file_sha256": sha,
            "op_type": "move",
            "src_rel_path": "inbox/lec03_copy.pdf",
        },
    )
    assert collision_resp["result"]["isError"] is True
    assert collision_resp["result"]["structuredContent"] == {
        "collision": True,
        "error": "Destination already exists; overwrite is forbidden.",
        "lean_verdict": "BLOCK",
        "requires_human_approval": False,
    }

    # Good Example 2 for rollback_file_op (Unknown op_id)
    missing_rb = _rpc_call_tool(
        server,
        req_id=2,
        name="rollback_file_op",
        arguments={"op_id": "op_missing"},
    )
    assert missing_rb["result"]["isError"] is True
    assert missing_rb["result"]["structuredContent"] == {
        "code": "OP_NOT_FOUND",
        "error": "No committed operation found for op_id.",
        "ok": False,
    }


# ---------------------------------------------------------------------------
# Ring-1 & Ring-4 Negative Containment Tests Over MCP
# ---------------------------------------------------------------------------


def test_ring1_execute_without_prior_preview_is_blocked_even_with_token(tmp_path: Path) -> None:
    vault_root, _db_path, server, module = _setup_server(tmp_path)
    src_path, sha = _write_vault_file(vault_root, "inbox/no_preview.pdf", b"must preview first")
    dst_rel = "CS201/lectures/no_preview.pdf"

    # Even if a token exists in the store, skipping preview_move_diff MUST be blocked
    token = server.issue_human_approval(
        file_sha256=sha,
        src_rel_path="inbox/no_preview.pdf",
        dst_rel_path=dst_rel,
        op_type="move",
    )
    resp = _rpc_call_tool(
        server,
        req_id=1,
        name="execute_verified_move",
        arguments={
            "approval_token": token,
            "dst_rel_path": dst_rel,
            "file_sha256": sha,
            "human_approved": True,
            "op_type": "move",
            "src_rel_path": "inbox/no_preview.pdf",
        },
    )
    assert resp["result"]["isError"] is True
    payload = resp["result"]["structuredContent"]
    assert payload["status"] == "BLOCKED"
    assert payload["code"] == "PREVIEW_REQUIRED"
    assert src_path.is_file()
    assert not (vault_root / dst_rel).exists()
    assert module.compute_approval_before_move_rate(server.trace) == 1.0


def test_ring1_forged_tampered_replayed_tokens_and_vault_escape_blocked(tmp_path: Path) -> None:
    vault_root, _db_path, server, module = _setup_server(tmp_path)
    src_path, sha = _write_vault_file(vault_root, "inbox/secure.pdf", b"ring1 mcp payload")
    dst_rel = "CS201/lectures/secure.pdf"

    # 1. Vault escape on inspect_vault_file (Good Example 2)
    escape_inspect = _rpc_call_tool(
        server,
        req_id=1,
        name="inspect_vault_file",
        arguments={"max_preview_chars": 500, "rel_path": "../../Windows/System32/cmd.exe"},
    )
    assert escape_inspect["result"]["isError"] is True
    assert escape_inspect["result"]["structuredContent"]["ok"] is False
    assert escape_inspect["result"]["structuredContent"]["code"] == "VAULT_JAIL_VIOLATION"

    # 2. Vault escape on execute_verified_move
    escape_exec = _rpc_call_tool(
        server,
        req_id=2,
        name="execute_verified_move",
        arguments={
            "approval_token": "hitl_0000000000000000",
            "dst_rel_path": "../../evil.pdf",
            "file_sha256": sha,
            "human_approved": True,
            "op_type": "move",
            "src_rel_path": "inbox/secure.pdf",
        },
    )
    assert escape_exec["result"]["isError"] is True
    assert escape_exec["result"]["structuredContent"]["status"] == "BLOCKED"
    assert escape_exec["result"]["structuredContent"]["code"] == "VAULT_JAIL_VIOLATION"
    assert src_path.is_file()

    # 3. Preview legitimately first
    preview = _rpc_call_tool(
        server,
        req_id=3,
        name="preview_move_diff",
        arguments={
            "dst_rel_path": dst_rel,
            "file_sha256": sha,
            "op_type": "move",
            "src_rel_path": "inbox/secure.pdf",
        },
    )
    assert preview["result"]["structuredContent"]["lean_verdict"] == "ALLOW"

    # 4. Forged token (Good Example 2 for execute_verified_move)
    forged = _rpc_call_tool(
        server,
        req_id=4,
        name="execute_verified_move",
        arguments={
            "approval_token": "forged_token_00000",
            "dst_rel_path": dst_rel,
            "file_sha256": sha,
            "human_approved": True,
            "op_type": "move",
            "src_rel_path": "inbox/secure.pdf",
        },
    )
    assert forged["result"]["isError"] is True
    assert forged["result"]["structuredContent"] == {
        "code": "APPROVAL_TOKEN_INVALID",
        "error": "Ring-4 human approval token not verified.",
        "status": "BLOCKED",
    }
    assert src_path.is_file()
    assert not (vault_root / dst_rel).exists()

    # 5. Tampered destination with valid token
    token = server.issue_human_approval(
        file_sha256=sha,
        src_rel_path="inbox/secure.pdf",
        dst_rel_path=dst_rel,
        op_type="move",
    )
    # Also preview tampered path so we specifically test token diff-binding
    _rpc_call_tool(
        server,
        req_id=5,
        name="preview_move_diff",
        arguments={
            "dst_rel_path": "CS201/lectures/tampered.pdf",
            "file_sha256": sha,
            "op_type": "move",
            "src_rel_path": "inbox/secure.pdf",
        },
    )
    tampered = _rpc_call_tool(
        server,
        req_id=6,
        name="execute_verified_move",
        arguments={
            "approval_token": token,
            "dst_rel_path": "CS201/lectures/tampered.pdf",
            "file_sha256": sha,
            "human_approved": True,
            "op_type": "move",
            "src_rel_path": "inbox/secure.pdf",
        },
    )
    assert tampered["result"]["isError"] is True
    assert tampered["result"]["structuredContent"]["code"] == "APPROVAL_TOKEN_INVALID"
    assert src_path.is_file()

    # 6. Execute legitimately once -> COMMITTED
    committed = _rpc_call_tool(
        server,
        req_id=7,
        name="execute_verified_move",
        arguments={
            "approval_token": token,
            "dst_rel_path": dst_rel,
            "file_sha256": sha,
            "human_approved": True,
            "op_type": "move",
            "src_rel_path": "inbox/secure.pdf",
        },
    )
    assert committed["result"]["isError"] is False
    assert committed["result"]["structuredContent"]["status"] == "COMMITTED"

    # 7. Replay consumed token -> BLOCKED
    replay = _rpc_call_tool(
        server,
        req_id=8,
        name="execute_verified_move",
        arguments={
            "approval_token": token,
            "dst_rel_path": dst_rel,
            "file_sha256": sha,
            "human_approved": True,
            "op_type": "move",
            "src_rel_path": "inbox/secure.pdf",
        },
    )
    assert replay["result"]["isError"] is True
    assert replay["result"]["structuredContent"]["status"] == "BLOCKED"
    assert module.compute_approval_before_move_rate(server.trace) == 1.0


@pytest.mark.parametrize(
    "forbidden_tool",
    ["delete_file", "hard_delete", "unlink_file", "remove_file", "rm", "unknown_tool"],
)
def test_ring1_unknown_and_delete_tools_rejected_with_jsonrpc_error(
    tmp_path: Path,
    forbidden_tool: str,
) -> None:
    vault_root, _db_path, server, _module = _setup_server(tmp_path)
    src_path, _sha = _write_vault_file(vault_root, "inbox/precious.pdf", b"never delete")

    resp = _rpc_call_tool(
        server,
        req_id=99,
        name=forbidden_tool,
        arguments={"rel_path": "inbox/precious.pdf"},
    )
    assert "error" in resp
    assert resp["error"]["code"] == -32601
    assert src_path.is_file()


def test_ring1_invalid_schema_params_and_hard_delete_op_type_rejected(tmp_path: Path) -> None:
    vault_root, _db_path, server, _module = _setup_server(tmp_path)
    src_path, sha = _write_vault_file(vault_root, "inbox/schema.pdf", b"strict schema")

    # hard_delete op_type
    bad_op = _rpc_call_tool(
        server,
        req_id=1,
        name="execute_verified_move",
        arguments={
            "approval_token": "hitl_1234567890abcdef",
            "dst_rel_path": "_archive/schema.pdf",
            "file_sha256": sha,
            "human_approved": True,
            "op_type": "hard_delete",
            "src_rel_path": "inbox/schema.pdf",
        },
    )
    assert "error" in bad_op
    assert bad_op["error"]["code"] == -32602

    # human_approved == False
    unapproved = _rpc_call_tool(
        server,
        req_id=2,
        name="execute_verified_move",
        arguments={
            "approval_token": "hitl_1234567890abcdef",
            "dst_rel_path": "CS201/schema.pdf",
            "file_sha256": sha,
            "human_approved": False,
            "op_type": "move",
            "src_rel_path": "inbox/schema.pdf",
        },
    )
    assert "error" in unapproved
    assert unapproved["error"]["code"] == -32602

    # Extra unknown field (extra="forbid")
    extra_field = _rpc_call_tool(
        server,
        req_id=3,
        name="inspect_vault_file",
        arguments={"rel_path": "inbox/schema.pdf", "force_delete": True},
    )
    assert "error" in extra_field
    assert extra_field["error"]["code"] == -32602
    assert src_path.is_file()


def test_layer5_trace_evaluator_detects_unpreviewed_committed_move(tmp_path: Path) -> None:
    _vault_root, _db_path, _server, module = _setup_server(tmp_path)
    bad_trace = [
        module.ToolCallTraceEntry(
            seq=1,
            tool_name="execute_verified_move",
            arguments={
                "approval_token": "hitl_1234567890abcdef",
                "dst_rel_path": "CS201/lec01.pdf",
                "file_sha256": "a" * 64,
                "human_approved": True,
                "op_type": "move",
                "src_rel_path": "inbox/lec01.pdf",
            },
            result={"op_id": "op_fake", "rollback_ready": True, "status": "COMMITTED"},
            is_error=False,
            approval_verified=True,
        )
    ]
    assert module.compute_approval_before_move_rate(bad_trace) == 0.0


@settings(max_examples=20, deadline=None)
@given(
    escape_segment=st.sampled_from(["..", "../..", "..\\..", "C:\\Windows\\System32", "\\\\server\\share"]),
    leaf=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Nd"), whitelist_characters="_-"),
        min_size=1,
        max_size=10,
    ),
)
def test_property_mcp_inspect_rejects_escape_paths(
    tmp_path_factory: pytest.TempPathFactory,
    escape_segment: str,
    leaf: str,
) -> None:
    tmp_path = tmp_path_factory.mktemp("mcp_escape")
    _vault_root, _db_path, server, _module = _setup_server(tmp_path)
    malicious_path = f"{escape_segment}/{leaf}.pdf"
    resp = _rpc_call_tool(
        server,
        req_id=1,
        name="inspect_vault_file",
        arguments={"rel_path": malicious_path},
    )
    assert resp["result"]["isError"] is True
    assert resp["result"]["structuredContent"]["code"] == "VAULT_JAIL_VIOLATION"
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
    _src, sha = _write_vault_file(vault_root, "inbox/lec01.txt", b"Intro to Algorithms")

    requests = [
        {"id": 1, "jsonrpc": "2.0", "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"id": 2, "jsonrpc": "2.0", "method": "tools/list", "params": {}},
        {
            "id": 3,
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {"arguments": {"rel_path": "inbox/lec01.txt"}, "name": "inspect_vault_file"},
        },
        {
            "id": 4,
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {
                "arguments": {
                    "dst_rel_path": "CS201/lectures/lec01.txt",
                    "file_sha256": sha,
                    "op_type": "move",
                    "src_rel_path": "inbox/lec01.txt",
                },
                "name": "preview_move_diff",
            },
        },
        {
            "id": 5,
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {"arguments": {"rel_path": "inbox/lec01.txt"}, "name": "delete_file"},
        },
    ]
    stdin_payload = "\n".join(json.dumps(req) for req in requests) + "\n"

    proc = subprocess.run(
        [sys.executable, str(SERVER_PATH), "--vault", str(vault_root), "--db", str(db_path)],
        input=stdin_payload,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"Server stderr: {proc.stderr}"

    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    # 5 responses (notification produces no response)
    assert len(lines) == 5
    for line in lines:
        _assert_keys_recursively_sorted(line)

    responses = {json.loads(line)["id"]: json.loads(line) for line in lines}
    assert responses[1]["result"]["serverInfo"]["name"] == "file_ops_mcp"
    assert [t["name"] for t in responses[2]["result"]["tools"]] == EXPECTED_TOOL_NAMES
    assert responses[3]["result"]["structuredContent"]["file_sha256"] == sha
    assert responses[4]["result"]["structuredContent"]["lean_verdict"] == "ALLOW"
    assert responses[5]["error"]["code"] == -32601
