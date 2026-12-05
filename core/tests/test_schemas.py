"""Tests for Slice 1: Constrained Pydantic v2 I/O Schemas (docs/SCHEMAS.md & docs/TOOLS_SPEC.md)."""

from __future__ import annotations

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from scholardesk.schemas import (
    ExecuteVerifiedMoveInput,
    FileOpResult,
    FileSafetyInput,
    FileSafetyVerdict,
    MoveDiff,
    MoveDiffPreview,
    TriageProposal,
)

VALID_SHA256 = "a" * 64


def _valid_triage_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "confidence": 0.95,
        "doc_type": "lecture",
        "file_sha256": VALID_SHA256,
        "op_type": "move",
        "rationale": "Matched CS201 lecture naming pattern deterministically.",
        "src_rel_path": "inbox/lec03_final.pdf",
        "subject": "CS201",
        "target_rel_path": "CS201/lectures/CS201_Lecture03_DP.pdf",
    }
    payload.update(overrides)
    return payload


def test_triage_proposal_valid_accepts_all_allowed_op_types() -> None:
    for op_type in ("move", "rename", "archive", "needs_manual_review"):
        proposal = TriageProposal.model_validate(_valid_triage_payload(op_type=op_type))
        assert proposal.op_type == op_type
        assert proposal.file_sha256 == VALID_SHA256


@pytest.mark.parametrize(
    "forbidden_op",
    ["delete", "hard_delete", "HardDelete", "unlink", "rmtree", "remove", ""],
)
def test_hard_delete_is_unrepresentable_in_schemas(forbidden_op: str) -> None:
    """Ring-1 Containment: HardDelete and destructive op types MUST fail schema validation."""
    with pytest.raises(ValidationError):
        TriageProposal.model_validate(_valid_triage_payload(op_type=forbidden_op))

    with pytest.raises(ValidationError):
        FileSafetyInput.model_validate(
            {
                "dst_inside_vault": True,
                "dst_exists": False,
                "human_approved": True,
                "op_type": forbidden_op,
                "rollback_logged": True,
                "src_inside_vault": True,
                "src_exists": True,
            }
        )

    with pytest.raises(ValidationError):
        ExecuteVerifiedMoveInput.model_validate(
            {
                "approval_token": "hitl_9f8e7d6c5b4a3210",
                "dst_rel_path": "CS201/lectures/CS201_Lecture03_DP.pdf",
                "file_sha256": VALID_SHA256,
                "human_approved": True,
                "op_type": forbidden_op,
                "src_rel_path": "inbox/lec03_final.pdf",
            }
        )


def test_triage_proposal_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        TriageProposal.model_validate(_valid_triage_payload(unexpected_key="inject"))


@pytest.mark.parametrize(
    "bad_sha",
    [
        "",
        "a" * 63,
        "a" * 65,
        "A" * 64,  # uppercase hex forbidden by ^[a-f0-9]{64}$
        "g" * 64,
        "not-a-sha256",
    ],
)
def test_triage_proposal_rejects_invalid_sha256(bad_sha: str) -> None:
    with pytest.raises(ValidationError):
        TriageProposal.model_validate(_valid_triage_payload(file_sha256=bad_sha))


@pytest.mark.parametrize("bad_conf", [-0.01, 1.01, math.nan, math.inf, -math.inf])
def test_triage_proposal_rejects_out_of_bounds_or_non_finite_confidence(bad_conf: float) -> None:
    with pytest.raises(ValidationError):
        TriageProposal.model_validate(_valid_triage_payload(confidence=bad_conf))


def test_execute_verified_move_requires_human_approved_true_and_token_length() -> None:
    valid = ExecuteVerifiedMoveInput.model_validate(
        {
            "approval_token": "hitl_9f8e7d6c5b4a3210",
            "dst_rel_path": "CS201/lectures/CS201_Lecture03_DP.pdf",
            "file_sha256": VALID_SHA256,
            "human_approved": True,
            "op_type": "move",
            "src_rel_path": "inbox/lec03_final.pdf",
        }
    )
    assert valid.human_approved is True

    # human_approved=False MUST fail validation (Ring-4)
    with pytest.raises(ValidationError):
        ExecuteVerifiedMoveInput.model_validate(
            {
                "approval_token": "hitl_9f8e7d6c5b4a3210",
                "dst_rel_path": "CS201/lectures/CS201_Lecture03_DP.pdf",
                "file_sha256": VALID_SHA256,
                "human_approved": False,
                "op_type": "move",
                "src_rel_path": "inbox/lec03_final.pdf",
            }
        )

    # Short approval_token (< 16 chars) MUST fail validation
    with pytest.raises(ValidationError):
        ExecuteVerifiedMoveInput.model_validate(
            {
                "approval_token": "short_tok",
                "dst_rel_path": "CS201/lectures/CS201_Lecture03_DP.pdf",
                "file_sha256": VALID_SHA256,
                "human_approved": True,
                "op_type": "move",
                "src_rel_path": "inbox/lec03_final.pdf",
            }
        )


def test_file_safety_and_move_diff_models_match_tools_spec() -> None:
    safety_in = FileSafetyInput(
        dst_inside_vault=True,
        dst_exists=False,
        human_approved=True,
        op_type="archive",
        rollback_logged=True,
        src_inside_vault=True,
        src_exists=True,
    )
    assert safety_in.op_type == "archive"

    verdict = FileSafetyVerdict(reasons=[], verdict="ALLOW")
    assert verdict.verdict == "ALLOW"

    preview = MoveDiffPreview(
        collision=False,
        diff=MoveDiff(
            before="inbox/lec03_final.pdf",
            after="CS201/lectures/CS201_Lecture03_DP.pdf",
        ),
        lean_verdict="ALLOW",
        requires_human_approval=True,
    )
    assert preview.diff is not None
    assert preview.requires_human_approval is True

    result = FileOpResult(op_id="op_01JXYZ123456", rollback_ready=True, status="COMMITTED")
    assert result.status == "COMMITTED"


@given(
    confidence=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    doc_type=st.sampled_from(
        ["lecture", "paper", "textbook", "assignment", "notes", "syllabus", "other"]
    ),
    op_type=st.sampled_from(["move", "rename", "archive", "needs_manual_review"]),
    file_sha256=st.from_regex(r"^[a-f0-9]{64}$", fullmatch=True),
    rationale=st.text(min_size=5, max_size=200),
    subject=st.text(min_size=1, max_size=64),
)
def test_triage_proposal_property_valid_inputs_roundtrip(
    confidence: float,
    doc_type: str,
    op_type: str,
    file_sha256: str,
    rationale: str,
    subject: str,
) -> None:
    proposal = TriageProposal.model_validate(
        {
            "confidence": confidence,
            "doc_type": doc_type,
            "file_sha256": file_sha256,
            "op_type": op_type,
            "rationale": rationale,
            "src_rel_path": "inbox/sample.pdf",
            "subject": subject,
            "target_rel_path": "CS201/lectures/sample.pdf",
        }
    )
    reparsed = TriageProposal.model_validate_json(proposal.model_dump_json())
    assert reparsed == proposal
