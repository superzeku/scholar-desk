"""Layer-2b Stage-B Local LLM Triage Classifier with GBNF Constrained Decoding.

Binding contracts:
- docs/ARCHITECTURE.md Sections 4 (KV-Cache Static Prefix), 5 (Bounded Loop max 3 cycles), 6 (Fail-Closed Gate)
- docs/SCHEMAS.md Section 4.1 (TriageProposal)
- plans/milestone-1-core-organizer.md Slice 9
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import Field, ValidationError

from scholardesk.llm_runtime import LlamaRuntimeError, LlamaServerClient
from scholardesk.schemas import StrictSchema, TriageProposal
from scholardesk.vault import DEFAULT_PREVIEW_CHARS, VaultJail

MAX_STAGE_B_CYCLES = 3
DEFAULT_MIN_CONFIDENCE = 0.70

# Layer-1 Static System Prompt: strictly immutable, ZERO dynamic timestamps or UUIDs
# to preserve llama-server KV-cache prefix hits across turns.
STAGE_B_SYSTEM_PROMPT = (
    "You are ScholarDesk's offline academic file triage classifier. "
    "Classify the provided Vault file into a single strict JSON TriageProposal object. "
    "Allowed op_type values are strictly: move, rename, archive, needs_manual_review. "
    "Deletion is structurally forbidden and unrepresentable. "
    "Allowed doc_type values are strictly: lecture, paper, textbook, assignment, notes, syllabus, other. "
    "Preserve exact file_sha256 and src_rel_path from the file metadata. "
    "Keep target_rel_path strictly inside the Vault using POSIX forward slashes, following "
    "<SUBJECT>/<doc_type_plural>/<filename> (or _archive/<filename> for archive). "
    "If the subject or document type cannot be determined with high confidence from the metadata "
    "and preview text, output op_type='needs_manual_review' with target_rel_path equal to src_rel_path."
)

# Fixed, alphabetically sorted schema reference appended in Segment 2 (immutable prefix).
_FIXED_SCHEMA_SEGMENT = json.dumps(
    {
        "additionalProperties": False,
        "properties": {
            "confidence": "number in [0.0, 1.0]",
            "doc_type": ["lecture", "paper", "textbook", "assignment", "notes", "syllabus", "other"],
            "file_sha256": "64-char lowercase hex SHA-256",
            "op_type": ["move", "rename", "archive", "needs_manual_review"],
            "rationale": "string (5..500 chars)",
            "src_rel_path": "non-empty POSIX vault-relative path",
            "subject": "course/subject code (1..64 chars)",
            "target_rel_path": "non-empty POSIX vault-relative path",
        },
        "required": [
            "confidence",
            "doc_type",
            "file_sha256",
            "op_type",
            "rationale",
            "src_rel_path",
            "subject",
            "target_rel_path",
        ],
        "title": "TriageProposal",
    },
    sort_keys=True,
)

# Explicit llama.cpp GBNF grammar matching docs/SCHEMAS.md Section 4.1 (TriageProposal).
# Structurally excludes delete / hard_delete and extra JSON keys.
# Each non-empty line MUST be a complete single-line `name ::= body` rule for llama.cpp GBNF.
TRIAGE_PROPOSAL_GBNF = "\n".join(
    [
        (
            r'root ::= "{" ws "\"confidence\"" ws ":" ws probability "," ws '
            r'"\"doc_type\"" ws ":" ws doc-type "," ws '
            r'"\"file_sha256\"" ws ":" ws sha256-str "," ws '
            r'"\"op_type\"" ws ":" ws op-type "," ws '
            r'"\"rationale\"" ws ":" ws json-string "," ws '
            r'"\"src_rel_path\"" ws ":" ws json-string "," ws '
            r'"\"subject\"" ws ":" ws json-string "," ws '
            r'"\"target_rel_path\"" ws ":" ws json-string ws "}"'
        ),
        (
            r'doc-type ::= "\"lecture\"" | "\"paper\"" | "\"textbook\"" '
            r'| "\"assignment\"" | "\"notes\"" | "\"syllabus\"" | "\"other\""'
        ),
        r'op-type ::= "\"move\"" | "\"rename\"" | "\"archive\"" | "\"needs_manual_review\""',
        r'probability ::= ("0" ("." [0-9] [0-9]? [0-9]? [0-9]?)?) | ("1" (".0" "0"*)?)',
        r'lhex ::= [a-f0-9]',
        r'lhex8 ::= lhex lhex lhex lhex lhex lhex lhex lhex',
        r'sha256-str ::= "\"" lhex8 lhex8 lhex8 lhex8 lhex8 lhex8 lhex8 lhex8 "\""',
        r'hex ::= [0-9a-fA-F]',
        r'json-string ::= "\"" ( [^"\\\x00-\x1f] | "\\" (["\\/bfnrt] | "u" hex hex hex hex) )* "\""',
        r'ws ::= [ \t\n\r]*',
    ]
)


class StageBTriageResult(StrictSchema):
    """Structured outcome from Layer-2b Stage-B bounded LLM triage."""

    cycles_used: int = Field(ge=0, le=MAX_STAGE_B_CYCLES)
    fallback_reason: str | None = None
    proposal: TriageProposal
    used_fallback: bool
    validation_errors: list[str] = Field(default_factory=list)


def _build_fallback_proposal(
    *,
    file_sha256: str,
    src_rel_path: str,
    reason: str,
) -> TriageProposal:
    """Construct a fail-closed needs_manual_review TriageProposal without mutating disk."""
    rationale = f"Stage-B fail-closed fallback: {reason}"
    if len(rationale) > 500:
        rationale = rationale[:497] + "..."
    return TriageProposal(
        confidence=0.0,
        doc_type="other",
        file_sha256=file_sha256,
        op_type="needs_manual_review",
        rationale=rationale,
        src_rel_path=src_rel_path,
        subject="UNCLASSIFIED",
        target_rel_path=src_rel_path,
    )


def _build_stage_b_user_prompt(
    *,
    file_metadata: dict[str, object],
    preview_text: str,
    retry_diagnostics: list[str],
) -> str:
    """Assemble Segments 2-5 in strict KV-cache-safe append-only order."""
    metadata_json = json.dumps(file_metadata, sort_keys=True)
    sections = [
        f"[SCHEMA]\n{_FIXED_SCHEMA_SEGMENT}",
        f"[FILE_METADATA]\n{metadata_json}",
        f"[FILE_PREVIEW]\n{preview_text}",
    ]
    if retry_diagnostics:
        diag_lines = "\n".join(f"- Cycle {idx}: {err}" for idx, err in enumerate(retry_diagnostics, start=1))
        sections.append(f"[VALIDATION_DIAGNOSTICS]\n{diag_lines}")
    sections.append("[GOAL]\nReturn a single valid TriageProposal JSON object.")
    return "\n\n".join(sections)


class StageBTriager:
    """Bounded (max 3 cycles) Stage-B classifier using local llama-server + GBNF + Pydantic."""

    def __init__(
        self,
        vault_root: Path | str,
        client: LlamaServerClient,
        *,
        max_cycles: int = MAX_STAGE_B_CYCLES,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    ) -> None:
        if max_cycles < 1 or max_cycles > MAX_STAGE_B_CYCLES:
            raise ValueError(f"max_cycles must be between 1 and {MAX_STAGE_B_CYCLES}; got {max_cycles}.")
        if not (0.0 <= min_confidence <= 1.0):
            raise ValueError(f"min_confidence must be in [0.0, 1.0]; got {min_confidence}.")
        self.vault = VaultJail(vault_root)
        self.client = client
        self.max_cycles = max_cycles
        self.min_confidence = min_confidence

    def _validate_candidate(
        self,
        raw_output: str,
        *,
        expected_sha256: str,
        expected_src_rel_path: str,
    ) -> tuple[TriageProposal | None, str | None]:
        """Parse and validate LLM output against Pydantic v2 and Vault containment invariants."""
        try:
            parsed = json.loads(raw_output)
        except json.JSONDecodeError as exc:
            return None, f"Invalid JSON output: {exc.msg}"

        try:
            proposal = TriageProposal.model_validate(parsed)
        except ValidationError as exc:
            return None, f"Pydantic validation failed: {exc.error_count()} error(s)"

        if proposal.file_sha256 != expected_sha256:
            return None, "Proposed file_sha256 does not match inspected file."

        if proposal.src_rel_path != expected_src_rel_path:
            return None, "Proposed src_rel_path does not match inspected file."

        if not self.vault.is_inside_vault(proposal.target_rel_path):
            return None, f"Proposed target_rel_path '{proposal.target_rel_path}' escapes Vault jail."

        if proposal.op_type != "needs_manual_review" and proposal.confidence < self.min_confidence:
            return (
                None,
                f"Confidence {proposal.confidence:.2f} below threshold {self.min_confidence:.2f}.",
            )

        return proposal, None

    def triage_file(
        self,
        rel_path: str,
        *,
        max_preview_chars: int = DEFAULT_PREVIEW_CHARS,
    ) -> StageBTriageResult:
        """Run bounded Stage-B classification; fail closed to needs_manual_review on any error."""
        info = self.vault.inspect_file(rel_path, max_preview_chars=max_preview_chars)
        if not info.get("exists"):
            raise FileNotFoundError(f"Vault file not found: {info.get('rel_path', rel_path)}")

        file_sha256 = str(info["file_sha256"])
        norm_src = str(info["rel_path"])
        preview_text = str(info["preview_text"])
        metadata = {
            "file_sha256": file_sha256,
            "file_size_bytes": info["file_size_bytes"],
            "page_count": info["page_count"],
            "src_rel_path": norm_src,
        }

        validation_errors: list[str] = []
        cycles_used = 0

        for cycle in range(1, self.max_cycles + 1):
            cycles_used = cycle
            user_prompt = _build_stage_b_user_prompt(
                file_metadata=metadata,
                preview_text=preview_text,
                retry_diagnostics=validation_errors,
            )
            try:
                raw_output = self.client.complete_json(
                    system_prompt=STAGE_B_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    grammar=TRIAGE_PROPOSAL_GBNF,
                )
            except LlamaRuntimeError as exc:
                reason = str(exc)
                validation_errors.append(reason)
                fallback = _build_fallback_proposal(
                    file_sha256=file_sha256,
                    src_rel_path=norm_src,
                    reason=reason,
                )
                return StageBTriageResult(
                    cycles_used=cycles_used,
                    fallback_reason=reason,
                    proposal=fallback,
                    used_fallback=True,
                    validation_errors=validation_errors,
                )

            proposal, error = self._validate_candidate(
                raw_output,
                expected_sha256=file_sha256,
                expected_src_rel_path=norm_src,
            )
            if proposal is not None:
                return StageBTriageResult(
                    cycles_used=cycles_used,
                    fallback_reason=None,
                    proposal=proposal,
                    used_fallback=False,
                    validation_errors=validation_errors,
                )

            if error is not None:
                validation_errors.append(error)

        reason = validation_errors[-1] if validation_errors else "Exhausted Stage-B retry budget."
        fallback = _build_fallback_proposal(
            file_sha256=file_sha256,
            src_rel_path=norm_src,
            reason=reason,
        )
        return StageBTriageResult(
            cycles_used=cycles_used,
            fallback_reason=reason,
            proposal=fallback,
            used_fallback=True,
            validation_errors=validation_errors,
        )
