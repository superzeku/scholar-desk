"""Constrained Pydantic v2 I/O schemas for ScholarDesk Milestone 1.

Binding contracts:
- docs/SCHEMAS.md Section 4.1 (TriageProposal)
- docs/TOOLS_SPEC.md Sections 2.2, 2.3, 2.4, and 4.1
- HardDelete is structurally unrepresentable across all operation enums.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DocType = Literal[
    "lecture",
    "paper",
    "textbook",
    "assignment",
    "notes",
    "syllabus",
    "other",
]
SafeOpType = Literal["move", "rename", "archive"]
TriageOpType = Literal["move", "rename", "archive", "needs_manual_review"]
LeanVerdict = Literal["ALLOW", "BLOCK"]
FileOpStatus = Literal["PENDING", "COMMITTED", "ROLLED_BACK", "BLOCKED", "FAILED"]
TopicSourceStage = Literal["deterministic", "local_llm", "fallback"]

SHA256_PATTERN = r"^[a-f0-9]{64}$"
TOPIC_SLUG_PATTERN = r"^[a-z0-9]+(?:-[a-z0-9]+)*$"


class StrictSchema(BaseModel):
    """Base schema enforcing extra='forbid' on all structured I/O."""

    model_config = ConfigDict(extra="forbid")


class TriageProposal(StrictSchema):
    """Structured triage proposal matching docs/SCHEMAS.md Section 4.1."""

    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    doc_type: DocType
    file_sha256: str = Field(pattern=SHA256_PATTERN)
    op_type: TriageOpType
    rationale: str = Field(min_length=5, max_length=500)
    src_rel_path: str = Field(min_length=1)
    subject: str = Field(min_length=1, max_length=64)
    target_rel_path: str = Field(min_length=1)


class FileSafetyInput(StrictSchema):
    """Input JSON contract for Lean 4 FileSafetyKernel (docs/TOOLS_SPEC.md Section 4.1)."""

    dst_inside_vault: bool
    dst_exists: bool
    human_approved: bool
    op_type: SafeOpType
    rollback_logged: bool
    src_inside_vault: bool
    src_exists: bool


class FileSafetyVerdict(StrictSchema):
    """Output JSON contract from Lean 4 FileSafetyKernel (docs/TOOLS_SPEC.md Section 4.1)."""

    reasons: list[str] = Field(default_factory=list)
    verdict: LeanVerdict


class MoveDiff(StrictSchema):
    """Before/After relative paths for Ring-4 human review."""

    after: str = Field(min_length=1)
    before: str = Field(min_length=1)


class MoveDiffPreview(StrictSchema):
    """Dry-run output contract for preview_move_diff (docs/TOOLS_SPEC.md Section 2.2)."""

    collision: bool
    diff: MoveDiff | None = None
    error: str | None = None
    lean_verdict: LeanVerdict
    requires_human_approval: bool


class ExecuteVerifiedMoveInput(StrictSchema):
    """Mutating input contract for execute_verified_move (docs/TOOLS_SPEC.md Section 2.3)."""

    approval_token: str = Field(min_length=16)
    dst_rel_path: str = Field(min_length=1)
    file_sha256: str = Field(pattern=SHA256_PATTERN)
    human_approved: Literal[True]
    op_type: SafeOpType
    src_rel_path: str = Field(min_length=1)


class FileOpResult(StrictSchema):
    """Result contract for execute_verified_move and rollback_file_op."""

    code: str | None = None
    error: str | None = None
    op_id: str | None = None
    restored_rel_path: str | None = None
    rollback_ready: bool | None = None
    status: FileOpStatus


class TopicProposal(StrictSchema):
    """Immutable content-aware topic and filename proposal (zero Vault mutations)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    proposed_filename: str = Field(min_length=1, max_length=255)
    reason: str = Field(min_length=5, max_length=500)
    source_rel_path: str = Field(min_length=1)
    source_stage: TopicSourceStage
    target_rel_path: str = Field(min_length=1)
    topic_slug: str = Field(min_length=1, max_length=64, pattern=TOPIC_SLUG_PATTERN)


class TopicLLMRefinement(StrictSchema):
    """Strict JSON output contract for optional loopback-only local LLM topic refinement."""

    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    proposed_filename: str = Field(min_length=1, max_length=255)
    reason: str = Field(min_length=5, max_length=500)
    topic_slug: str = Field(min_length=1, max_length=64)
