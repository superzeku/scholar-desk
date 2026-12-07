"""Layer-2a Deterministic Stage-A Triage Filter (0 LLM calls).

Binding contracts:
- docs/ARCHITECTURE.md Section 5 (Stage A — Deterministic Python Filter FIRST)
- docs/SCHEMAS.md Sections 1 (mode=ro), 2 (documents), and 4.1 (TriageProposal)
- plans/milestone-1-core-organizer.md Slice 6
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Literal, cast

from pydantic import Field

from scholardesk.db import connect_ro
from scholardesk.schemas import SHA256_PATTERN, DocType, StrictSchema, TriageProposal
from scholardesk.vault import VaultJail, compute_sha256

StageADecision = Literal["matched", "duplicate", "already_organized", "needs_stage_b"]

DOC_TYPE_DIRS: dict[DocType, str] = {
    "lecture": "lectures",
    "paper": "papers",
    "textbook": "textbooks",
    "assignment": "assignments",
    "notes": "notes",
    "syllabus": "syllabi",
    "other": "other",
}

_ARCHIVE_PREFIX = "_archive/"
_DUPLICATES_DIR = "_archive/duplicates"

_NON_COURSE_PREFIXES: frozenset[str] = frozenset(
    {
        "AUD",
        "CHAP",
        "COPY",
        "DCIM",
        "DOC",
        "EXAM",
        "FILE",
        "FINAL",
        "IMG",
        "LAB",
        "LEC",
        "LECT",
        "MOD",
        "NOTE",
        "PAGE",
        "PART",
        "PDF",
        "PIC",
        "QUIZ",
        "REV",
        "SCAN",
        "SLIDE",
        "TEMP",
        "TEST",
        "UNIT",
        "VER",
        "VID",
        "WEEK",
    }
)

_COURSE_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z]{2,5})[-_ ]?(\d{3,4}[A-Za-z]?)(?![A-Za-z0-9])"
)

# Ordered from most specific to least specific to avoid false matches (e.g., "Notes_Ch3" -> notes).
_DOC_TYPE_PATTERNS: tuple[tuple[DocType, tuple[re.Pattern[str], ...]], ...] = (
    (
        "syllabus",
        (
            re.compile(r"\bsyllabus\b"),
            re.compile(r"\bcourse\s+outline\b"),
            re.compile(r"\bcurriculum\b"),
            re.compile(r"\bde\s+cuong\b"),
        ),
    ),
    (
        "textbook",
        (
            re.compile(r"\btextbook\b"),
            re.compile(r"\bgiao\s+trinh\b"),
        ),
    ),
    (
        "paper",
        (
            re.compile(r"\bpaper\b"),
            re.compile(r"\bpreprint\b"),
            re.compile(r"\bmanuscript\b"),
            re.compile(r"\bbai\s+bao\b"),
        ),
    ),
    (
        "assignment",
        (
            re.compile(r"\bassignment\d*\b"),
            re.compile(r"\bhomework\d*\b"),
            re.compile(r"\bhw\d+\b"),
            re.compile(r"\blab\d*\b"),
            re.compile(r"\bpset\d*\b"),
            re.compile(r"\bproblem\s+set\b"),
            re.compile(r"\bmidterm\b"),
            re.compile(r"\bexam\d*\b"),
            re.compile(r"\bquiz\d*\b"),
            re.compile(r"\bbai\s+tap\b"),
            re.compile(r"\bthuc\s+hanh\b"),
            re.compile(r"\bde\s+thi\b"),
            re.compile(r"\bkiem\s+tra\b"),
        ),
    ),
    (
        "notes",
        (
            re.compile(r"\bnotes?\b"),
            re.compile(r"\bsummary\b"),
            re.compile(r"\bcheat\s*sheet\b"),
            re.compile(r"\bstudy\s+guide\b"),
            re.compile(r"\bghi\s+chu\b"),
            re.compile(r"\btom\s+tat\b"),
            re.compile(r"\bon\s+tap\b"),
        ),
    ),
    (
        "lecture",
        (
            re.compile(r"\blecture\d*\b"),
            re.compile(r"\blec\d+\b"),
            re.compile(r"\bslides?\d*\b"),
            re.compile(r"\bbai\s+giang\b"),
            re.compile(r"\bchapter\d*\b"),
            re.compile(r"\bch\d+\b"),
        ),
    ),
)


class StageATriageResult(StrictSchema):
    """Structured outcome from Layer-2a Deterministic Stage-A Triage (always 0 LLM calls)."""

    decision: StageADecision
    duplicate_of: str | None = None
    file_sha256: str = Field(pattern=SHA256_PATTERN)
    is_noop: bool
    llm_calls: Literal[0] = 0
    needs_stage_b: bool
    proposal: TriageProposal | None = None
    src_rel_path: str = Field(min_length=1)


def _fold_diacritics(text: str) -> str:
    """Normalize Unicode (NFC/NFD) and fold Vietnamese/Latin diacritics to ASCII lowercase."""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFKD", replaced)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.lower()


def _tokenize_stem(filename: str) -> str:
    """Extract normalized space-separated tokens from a filename stem for regex matching."""
    stem = Path(filename).stem
    folded = _fold_diacritics(stem)
    return re.sub(r"[\s_\-\.]+", " ", folded).strip()


def extract_course_code(text: str) -> str | None:
    """Extract and normalize an academic course code (e.g., 'cs-201' -> 'CS201'), or None."""
    folded = _fold_diacritics(text)
    for match in _COURSE_CODE_RE.finditer(folded):
        prefix = match.group(1).upper()
        number = match.group(2).upper()
        if prefix in _NON_COURSE_PREFIXES:
            continue
        return f"{prefix}{number}"
    return None


def classify_doc_type(filename: str) -> DocType | None:
    """Classify a filename into a binding DocType deterministically, or None if ambiguous."""
    normalized = _tokenize_stem(filename)
    if not normalized:
        return None
    for doc_type, patterns in _DOC_TYPE_PATTERNS:
        if any(pattern.search(normalized) for pattern in patterns):
            return doc_type
    return None


class DeterministicTriageFilter:
    """Layer-2a deterministic file triage filter (SHA-256 dedup via mode=ro + rule routing, 0 LLM calls)."""

    def __init__(self, vault_root: Path | str, db_path: Path | str) -> None:
        self.vault = VaultJail(vault_root)
        self.db_path = Path(db_path).resolve()

    def _lookup_existing_by_sha256(self, file_sha256: str) -> tuple[str, str, DocType] | None:
        """Query SQLite documents strictly via read-only connect_ro()."""
        conn = connect_ro(self.db_path)
        try:
            row = conn.execute(
                """
                SELECT vault_rel_path, subject, doc_type
                FROM documents
                WHERE file_sha256 = ?
                """,
                (file_sha256,),
            ).fetchone()
        finally:
            conn.close()

        if row is None:
            return None
        return (
            str(row["vault_rel_path"]),
            str(row["subject"]),
            cast(DocType, str(row["doc_type"])),
        )

    def _select_duplicate_archive_target(self, filename: str, file_sha256: str) -> str:
        """Pick a non-colliding archive destination under _archive/duplicates/."""
        candidate = f"{_DUPLICATES_DIR}/{filename}"
        if not self.vault.destination_exists(candidate):
            return candidate
        return f"{_DUPLICATES_DIR}/{file_sha256[:12]}_{filename}"

    def _infer_subject_from_path(self, norm_src: str, filename: str) -> str | None:
        """Extract course code from filename first, then top-level Vault folder if applicable."""
        from_name = extract_course_code(filename)
        if from_name is not None:
            return from_name

        parts = norm_src.split("/")
        if len(parts) >= 2 and parts[0] not in ("inbox", "_archive"):
            return extract_course_code(parts[0])
        return None

    def triage_file(self, rel_path: str) -> StageATriageResult:
        """Run deterministic Stage-A triage on a Vault-jailed file with ZERO LLM calls."""
        resolved = self.vault.resolve_path(rel_path)
        norm_src = self.vault.to_rel_path(resolved)

        if not resolved.is_file():
            raise FileNotFoundError(f"Vault file not found: {norm_src}")

        file_sha256 = compute_sha256(resolved)

        # 1. Exact SHA-256 deduplication against SQLite documents (strictly mode=ro)
        existing = self._lookup_existing_by_sha256(file_sha256)
        if existing is not None:
            existing_rel_path, existing_subject, existing_doc_type = existing
            if existing_rel_path != norm_src:
                dup_target = self._select_duplicate_archive_target(resolved.name, file_sha256)
                proposal = TriageProposal(
                    confidence=1.0,
                    doc_type=existing_doc_type,
                    file_sha256=file_sha256,
                    op_type="archive",
                    rationale=f"Exact SHA-256 duplicate of existing document '{existing_rel_path}'.",
                    src_rel_path=norm_src,
                    subject=existing_subject,
                    target_rel_path=dup_target,
                )
                return StageATriageResult(
                    decision="duplicate",
                    duplicate_of=existing_rel_path,
                    file_sha256=file_sha256,
                    is_noop=False,
                    llm_calls=0,
                    needs_stage_b=False,
                    proposal=proposal,
                    src_rel_path=norm_src,
                )

        # 2. Files already under _archive/ are idempotent no-ops (never un-archived)
        if norm_src.startswith(_ARCHIVE_PREFIX):
            return StageATriageResult(
                decision="already_organized",
                duplicate_of=None,
                file_sha256=file_sha256,
                is_noop=True,
                llm_calls=0,
                needs_stage_b=False,
                proposal=None,
                src_rel_path=norm_src,
            )

        # 3. Deterministic course-code & academic doc-type classification
        subject = self._infer_subject_from_path(norm_src, resolved.name)
        doc_type = classify_doc_type(resolved.name)

        if subject is not None and doc_type is not None:
            canonical_target = f"{subject}/{DOC_TYPE_DIRS[doc_type]}/{resolved.name}"
            if norm_src == canonical_target:
                return StageATriageResult(
                    decision="already_organized",
                    duplicate_of=None,
                    file_sha256=file_sha256,
                    is_noop=True,
                    llm_calls=0,
                    needs_stage_b=False,
                    proposal=None,
                    src_rel_path=norm_src,
                )

            proposal = TriageProposal(
                confidence=0.95,
                doc_type=doc_type,
                file_sha256=file_sha256,
                op_type="move",
                rationale=f"Matched course '{subject}' and document type '{doc_type}' deterministically.",
                src_rel_path=norm_src,
                subject=subject,
                target_rel_path=canonical_target,
            )
            return StageATriageResult(
                decision="matched",
                duplicate_of=None,
                file_sha256=file_sha256,
                is_noop=False,
                llm_calls=0,
                needs_stage_b=False,
                proposal=proposal,
                src_rel_path=norm_src,
            )

        # 4. Ambiguous / unclassifiable file -> Stage-B escalation + needs_manual_review fallback
        missing_parts: list[str] = []
        if subject is None:
            missing_parts.append("course code")
        if doc_type is None:
            missing_parts.append("document type")
        missing_summary = " and ".join(missing_parts)

        fallback_proposal = TriageProposal(
            confidence=0.0,
            doc_type=doc_type if doc_type is not None else "other",
            file_sha256=file_sha256,
            op_type="needs_manual_review",
            rationale=f"Ambiguous filename: missing {missing_summary}; escalated to Stage-B / manual review.",
            src_rel_path=norm_src,
            subject=subject if subject is not None else "UNCLASSIFIED",
            target_rel_path=norm_src,
        )
        return StageATriageResult(
            decision="needs_stage_b",
            duplicate_of=None,
            file_sha256=file_sha256,
            is_noop=False,
            llm_calls=0,
            needs_stage_b=True,
            proposal=fallback_proposal,
            src_rel_path=norm_src,
        )
