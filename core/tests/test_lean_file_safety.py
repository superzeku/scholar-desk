"""End-to-end tests for the compiled Pure Lean 4 Core FileSafetyKernel binary.

Binding contracts:
- docs/TOOLS_SPEC.md Section 4.1 (FileSafetyKernel stdin/stdout JSON contract)
- docs/HARNESS_AND_EVALS.md Section 1 (Ring-1 Containment & Ring-4 Permissions)
- plans/milestone-1-core-organizer.md Slice 3
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from scholardesk.schemas import FileSafetyInput, FileSafetyVerdict

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNEL_BIN = REPO_ROOT / "formal-spec" / ".lake" / "build" / "bin" / "file_safety_kernel.exe"


def _run_kernel(raw_stdin: str) -> FileSafetyVerdict:
    assert KERNEL_BIN.is_file(), f"Compiled Lean binary not found at {KERNEL_BIN}"
    proc = subprocess.run(
        [str(KERNEL_BIN)],
        input=raw_stdin,
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert proc.returncode == 0, f"Kernel exited {proc.returncode}: stderr={proc.stderr!r}"
    payload = json.loads(proc.stdout.strip())
    return FileSafetyVerdict.model_validate(payload)


def _valid_payload(op_type: str = "move", **overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "dst_exists": False,
        "dst_inside_vault": True,
        "human_approved": True,
        "op_type": op_type,
        "rollback_logged": True,
        "src_exists": True,
        "src_inside_vault": True,
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize("op_type", ["move", "rename", "archive"])
def test_valid_approved_safe_ops_return_allow(op_type: str) -> None:
    payload = _valid_payload(op_type=op_type)
    FileSafetyInput.model_validate(payload)
    verdict = _run_kernel(json.dumps(payload, sort_keys=True))
    assert verdict.verdict == "ALLOW"
    assert verdict.reasons == []


@pytest.mark.parametrize(
    ("field", "bad_value", "expected_reason"),
    [
        ("src_inside_vault", False, "SRC_OUTSIDE_VAULT"),
        ("dst_inside_vault", False, "DST_OUTSIDE_VAULT"),
        ("src_exists", False, "SRC_NOT_FOUND"),
        ("dst_exists", True, "DST_ALREADY_EXISTS"),
        ("rollback_logged", False, "ROLLBACK_NOT_LOGGED"),
        ("human_approved", False, "HUMAN_APPROVAL_REQUIRED"),
    ],
)
def test_single_violated_precondition_blocks_with_reason(
    field: str,
    bad_value: bool,
    expected_reason: str,
) -> None:
    payload = _valid_payload(**{field: bad_value})
    verdict = _run_kernel(json.dumps(payload, sort_keys=True))
    assert verdict.verdict == "BLOCK"
    assert verdict.reasons == [expected_reason]


def test_multiple_violated_preconditions_report_all_reasons() -> None:
    payload = _valid_payload(
        src_inside_vault=False,
        dst_exists=True,
        rollback_logged=False,
        human_approved=False,
    )
    verdict = _run_kernel(json.dumps(payload, sort_keys=True))
    assert verdict.verdict == "BLOCK"
    assert verdict.reasons == [
        "SRC_OUTSIDE_VAULT",
        "DST_ALREADY_EXISTS",
        "ROLLBACK_NOT_LOGGED",
        "HUMAN_APPROVAL_REQUIRED",
    ]


@pytest.mark.parametrize(
    "forbidden_op",
    ["hard_delete", "HardDelete", "delete", "unlink", "rmtree", ""],
)
def test_hard_delete_and_unknown_ops_are_blocked(forbidden_op: str) -> None:
    payload = _valid_payload(op_type=forbidden_op)
    verdict = _run_kernel(json.dumps(payload, sort_keys=True))
    assert verdict.verdict == "BLOCK"
    assert verdict.reasons == ["UNSUPPORTED_OP_TYPE"]


@pytest.mark.parametrize(
    "malformed_input",
    [
        "",
        "   \n\t ",
        "not json at all",
        "{",
        "[]",
        "{}",
        json.dumps({"op_type": "move"}),
        json.dumps(_valid_payload(extra_field=True)),
        json.dumps(_valid_payload(human_approved="true")),
        json.dumps(_valid_payload(op_type=True)),
        json.dumps(_valid_payload(), sort_keys=True) + " trailing",
        (
            '{"dst_exists":false,"dst_exists":false,"dst_inside_vault":true,'
            '"human_approved":true,"op_type":"move","rollback_logged":true,'
            '"src_exists":true,"src_inside_vault":true}'
        ),
    ],
)
def test_malformed_or_incomplete_json_fails_closed(malformed_input: str) -> None:
    verdict = _run_kernel(malformed_input)
    assert verdict.verdict == "BLOCK"
    assert len(verdict.reasons) >= 1


@settings(max_examples=40, deadline=None)
@given(
    op_type=st.sampled_from(["move", "rename", "archive"]),
    src_inside_vault=st.booleans(),
    dst_inside_vault=st.booleans(),
    src_exists=st.booleans(),
    dst_exists=st.booleans(),
    rollback_logged=st.booleans(),
    human_approved=st.booleans(),
)
def test_property_verdict_matches_ring1_invariants(
    op_type: str,
    src_inside_vault: bool,
    dst_inside_vault: bool,
    src_exists: bool,
    dst_exists: bool,
    rollback_logged: bool,
    human_approved: bool,
) -> None:
    payload = {
        "dst_exists": dst_exists,
        "dst_inside_vault": dst_inside_vault,
        "human_approved": human_approved,
        "op_type": op_type,
        "rollback_logged": rollback_logged,
        "src_exists": src_exists,
        "src_inside_vault": src_inside_vault,
    }
    verdict = _run_kernel(json.dumps(payload, sort_keys=True))
    expected_allow = (
        src_inside_vault
        and dst_inside_vault
        and src_exists
        and (not dst_exists)
        and rollback_logged
        and human_approved
    )
    if expected_allow:
        assert verdict.verdict == "ALLOW"
        assert verdict.reasons == []
    else:
        assert verdict.verdict == "BLOCK"
        assert len(verdict.reasons) >= 1
