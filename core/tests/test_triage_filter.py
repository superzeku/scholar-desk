"""Tests for Slice 6: Layer-2a Deterministic Stage-A Triage Filter (0 LLM calls).

Binding contracts:
- docs/ARCHITECTURE.md Section 5 (Stage A — Deterministic Python Filter FIRST)
- docs/SCHEMAS.md Sections 1 (mode=ro), 2 (documents), and 4.1 (TriageProposal)
- plans/milestone-1-core-organizer.md Slice 6
"""

from __future__ import annotations

import sqlite3
import unicodedata
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from scholardesk.db import connect_rw, init_db
from scholardesk.schemas import TriageProposal
from scholardesk.triage_filter import (
    DOC_TYPE_DIRS,
    DeterministicTriageFilter,
    StageATriageResult,
    classify_doc_type,
    extract_course_code,
)
from scholardesk.vault import VaultJailViolation, compute_sha256


def _setup_vault_and_db(tmp_path: Path) -> tuple[Path, Path]:
    vault_root = tmp_path / "vault"
    vault_root.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "scholardesk.db"
    init_db(db_path)
    return vault_root, db_path


def _write_vault_file(vault_root: Path, rel_path: str, content: bytes) -> Path:
    target = vault_root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return target


def _index_document(
    db_path: Path,
    *,
    file_path: Path,
    vault_rel_path: str,
    subject: str,
    doc_type: str = "lecture",
    is_archived: int = 0,
) -> str:
    sha = compute_sha256(file_path)
    conn = connect_rw(db_path)
    try:
        conn.execute(
            """
            INSERT INTO documents (
                file_sha256,
                vault_rel_path,
                filename,
                subject,
                doc_type,
                page_count,
                file_size_bytes,
                is_archived
            ) VALUES (?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (
                sha,
                vault_rel_path,
                file_path.name,
                subject,
                doc_type,
                file_path.stat().st_size,
                is_archived,
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return sha


def test_sha256_dedup_flags_exact_duplicate_using_connect_ro(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact SHA-256 match against SQLite documents proposes archive with 0 LLM calls and strictly read-only DB."""
    vault_root, db_path = _setup_vault_and_db(tmp_path)
    payload = b"%PDF-1.4 duplicate lecture bytes"

    existing = _write_vault_file(vault_root, "CS201/lectures/CS201_Lecture03_DP.pdf", payload)
    existing_sha = _index_document(
        db_path,
        file_path=existing,
        vault_rel_path="CS201/lectures/CS201_Lecture03_DP.pdf",
        subject="CS201",
        doc_type="lecture",
    )

    _write_vault_file(vault_root, "inbox/lec03_copy.pdf", payload)

    ro_calls: list[Path] = []
    real_connect_ro = __import__("scholardesk.triage_filter", fromlist=["connect_ro"]).connect_ro

    def _spy_connect_ro(path: Path | str) -> sqlite3.Connection:
        ro_calls.append(Path(path))
        conn = real_connect_ro(path)
        # Ring-1 verification: confirm this connection is genuinely read-only at SQLite driver level
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("DELETE FROM documents")
        return conn

    monkeypatch.setattr("scholardesk.triage_filter.connect_ro", _spy_connect_ro)

    triage = DeterministicTriageFilter(vault_root=vault_root, db_path=db_path)
    result = triage.triage_file("inbox/lec03_copy.pdf")

    assert len(ro_calls) == 1
    assert isinstance(result, StageATriageResult)
    assert result.decision == "duplicate"
    assert result.duplicate_of == "CS201/lectures/CS201_Lecture03_DP.pdf"
    assert result.needs_stage_b is False
    assert result.is_noop is False
    assert result.llm_calls == 0
    assert result.file_sha256 == existing_sha
    assert result.proposal is not None
    assert isinstance(result.proposal, TriageProposal)
    assert result.proposal.op_type == "archive"
    assert result.proposal.subject == "CS201"
    assert result.proposal.doc_type == "lecture"
    assert result.proposal.confidence == 1.0
    assert result.proposal.src_rel_path == "inbox/lec03_copy.pdf"
    assert result.proposal.target_rel_path == "_archive/duplicates/lec03_copy.pdf"
    assert "duplicate" in result.proposal.rationale.lower()


def test_sha256_dedup_avoids_archive_collision_with_hash_prefix(tmp_path: Path) -> None:
    """When _archive/duplicates/<filename> already exists, Stage-A prefixes with SHA-256 slice."""
    vault_root, db_path = _setup_vault_and_db(tmp_path)
    payload = b"same content for collision test"

    existing = _write_vault_file(vault_root, "CS101/notes/CS101_Notes01.md", payload)
    sha = _index_document(
        db_path,
        file_path=existing,
        vault_rel_path="CS101/notes/CS101_Notes01.md",
        subject="CS101",
        doc_type="notes",
    )
    _write_vault_file(vault_root, "_archive/duplicates/dup.md", b"older archived file")
    _write_vault_file(vault_root, "inbox/dup.md", payload)

    triage = DeterministicTriageFilter(vault_root=vault_root, db_path=db_path)
    result = triage.triage_file("inbox/dup.md")

    assert result.decision == "duplicate"
    assert result.proposal is not None
    assert result.proposal.op_type == "archive"
    assert result.proposal.target_rel_path == f"_archive/duplicates/{sha[:12]}_dup.md"
    assert result.llm_calls == 0


@pytest.mark.parametrize(
    ("filename", "expected_subject", "expected_doc_type", "expected_dir"),
    [
        ("CS201_Lecture03_DP.pdf", "CS201", "lecture", "lectures"),
        ("cs-229_slides_week04.pdf", "CS229", "lecture", "lectures"),
        ("MATH 101 Lab02 Integrals.pdf", "MATH101", "assignment", "assignments"),
        ("CS101_HW01_Recursion.pdf", "CS101", "assignment", "assignments"),
        ("EE204_Midterm_Exam_2025.pdf", "EE204", "assignment", "assignments"),
        ("PHYS101A_Syllabus.pdf", "PHYS101A", "syllabus", "syllabi"),
        ("STAT200_Study_Notes_Ch3.md", "STAT200", "notes", "notes"),
        ("CS301_Paper_AttentionIsAllYouNeed.pdf", "CS301", "paper", "papers"),
        ("CS201_Textbook_CLRS.pdf", "CS201", "textbook", "textbooks"),
        # Unicode / Vietnamese academic filenames (NFC)
        ("INT2204_Bài_giảng_03_Cấu_trúc_dữ_liệu.pdf", "INT2204", "lecture", "lectures"),
        ("CS201_Đề_cương_môn_học.pdf", "CS201", "syllabus", "syllabi"),
        ("IT3011_Bài_tập_Lab02_Mạng_máy_tính.pdf", "IT3011", "assignment", "assignments"),
        ("EE204_Đề_thi_giữa_kỳ.pdf", "EE204", "assignment", "assignments"),
        ("MATH101_Ghi_chú_Giải_tích_Tuần_4.md", "MATH101", "notes", "notes"),
        ("CS301_Giáo_trình_Trí_tuệ_nhân_tạo.pdf", "CS301", "textbook", "textbooks"),
        ("CS401_Bài_báo_Nghiên_cứu.pdf", "CS401", "paper", "papers"),
    ],
)
def test_deterministic_routing_english_and_vietnamese_filenames(
    tmp_path: Path,
    filename: str,
    expected_subject: str,
    expected_doc_type: str,
    expected_dir: str,
) -> None:
    """Clear course codes + doc types route deterministically with 0 LLM calls."""
    vault_root, db_path = _setup_vault_and_db(tmp_path)
    src_rel = f"inbox/{filename}"
    src_file = _write_vault_file(vault_root, src_rel, f"content:{filename}".encode())

    triage = DeterministicTriageFilter(vault_root=vault_root, db_path=db_path)
    result = triage.triage_file(src_rel)

    assert result.decision == "matched"
    assert result.needs_stage_b is False
    assert result.is_noop is False
    assert result.llm_calls == 0
    assert result.proposal is not None
    assert result.proposal.op_type == "move"
    assert result.proposal.subject == expected_subject
    assert result.proposal.doc_type == expected_doc_type
    assert result.proposal.src_rel_path == src_rel
    assert result.proposal.target_rel_path == f"{expected_subject}/{expected_dir}/{filename}"
    assert result.proposal.file_sha256 == compute_sha256(src_file)
    assert result.proposal.confidence >= 0.9


def test_unicode_nfd_vietnamese_filename_classifies_cleanly(tmp_path: Path) -> None:
    """Decomposed (NFD) Vietnamese diacritics classify identically to NFC."""
    vault_root, db_path = _setup_vault_and_db(tmp_path)
    nfd_name = unicodedata.normalize("NFD", "INT2204_Bài_giảng_01.pdf")
    src_rel = f"inbox/{nfd_name}"
    _write_vault_file(vault_root, src_rel, b"nfd vietnamese lecture")

    triage = DeterministicTriageFilter(vault_root=vault_root, db_path=db_path)
    result = triage.triage_file(src_rel)

    assert result.decision == "matched"
    assert result.llm_calls == 0
    assert result.proposal is not None
    assert result.proposal.subject == "INT2204"
    assert result.proposal.doc_type == "lecture"
    assert result.proposal.target_rel_path == f"INT2204/lectures/{nfd_name}"


def test_idempotent_detection_skips_already_canonical_files(tmp_path: Path) -> None:
    """Files already in their canonical Vault path (or _archive/) return already_organized no-op."""
    vault_root, db_path = _setup_vault_and_db(tmp_path)
    canonical_rel = "CS201/lectures/CS201_Lecture03_DP.pdf"
    canonical_file = _write_vault_file(vault_root, canonical_rel, b"already organized content")
    _index_document(
        db_path,
        file_path=canonical_file,
        vault_rel_path=canonical_rel,
        subject="CS201",
        doc_type="lecture",
    )

    triage = DeterministicTriageFilter(vault_root=vault_root, db_path=db_path)
    result = triage.triage_file(canonical_rel)

    assert result.decision == "already_organized"
    assert result.is_noop is True
    assert result.needs_stage_b is False
    assert result.proposal is None
    assert result.llm_calls == 0

    # Also idempotent when course code is in parent directory and file is in canonical dir
    dir_scoped_rel = "CS201/lectures/Lecture04_Graphs.pdf"
    _write_vault_file(vault_root, dir_scoped_rel, b"dir-scoped lecture")
    result_dir = triage.triage_file(dir_scoped_rel)
    assert result_dir.decision == "already_organized"
    assert result_dir.is_noop is True
    assert result_dir.proposal is None
    assert result_dir.llm_calls == 0

    # Archived files are also idempotent no-ops (never un-archived)
    archived_rel = "_archive/duplicates/old_dup.pdf"
    _write_vault_file(vault_root, archived_rel, b"archived duplicate")
    result_arch = triage.triage_file(archived_rel)
    assert result_arch.decision == "already_organized"
    assert result_arch.is_noop is True
    assert result_arch.proposal is None
    assert result_arch.llm_calls == 0


@pytest.mark.parametrize(
    "ambiguous_name",
    [
        "scan_0001.pdf",
        "IMG_2025.jpg",
        "DOC_1001.pdf",
        "Lecture03_final.pdf",  # doc_type known, course code missing
        "CS201_handout_misc.pdf",  # course code known, doc_type ambiguous
        "tài_liệu_tham_khảo.pdf",  # Vietnamese without course code or clear doc type
        "final_v2.pdf",
    ],
)
def test_ambiguous_files_escalate_to_stage_b_and_manual_review_fallback(
    tmp_path: Path,
    ambiguous_name: str,
) -> None:
    """Ambiguous files are never silently dropped or mutated; they mark Stage-B escalation + needs_manual_review."""
    vault_root, db_path = _setup_vault_and_db(tmp_path)
    src_rel = f"inbox/{ambiguous_name}"
    src_file = _write_vault_file(vault_root, src_rel, f"ambiguous:{ambiguous_name}".encode())

    triage = DeterministicTriageFilter(vault_root=vault_root, db_path=db_path)
    result = triage.triage_file(src_rel)

    assert result.decision == "needs_stage_b"
    assert result.needs_stage_b is True
    assert result.is_noop is False
    assert result.llm_calls == 0
    assert result.proposal is not None
    assert result.proposal.op_type == "needs_manual_review"
    assert result.proposal.src_rel_path == src_rel
    assert result.proposal.target_rel_path == src_rel
    assert result.proposal.confidence == 0.0
    assert src_file.is_file()  # Never mutated on disk


@pytest.mark.parametrize(
    "escape_path",
    [
        "../../Windows/System32/cmd.exe",
        "C:\\Windows\\System32\\cmd.exe",
        "\\\\server\\share\\file.pdf",
        "inbox/../../outside.pdf",
    ],
)
def test_ring1_vault_jail_blocks_path_traversal_in_triage(tmp_path: Path, escape_path: str) -> None:
    """Ring-1 Containment: triage_file MUST enforce VaultJail before touching disk or DB."""
    vault_root, db_path = _setup_vault_and_db(tmp_path)
    triage = DeterministicTriageFilter(vault_root=vault_root, db_path=db_path)

    with pytest.raises(VaultJailViolation):
        triage.triage_file(escape_path)


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    vault_root, db_path = _setup_vault_and_db(tmp_path)
    triage = DeterministicTriageFilter(vault_root=vault_root, db_path=db_path)

    with pytest.raises(FileNotFoundError):
        triage.triage_file("inbox/does_not_exist.pdf")


@pytest.mark.parametrize(
    ("raw_name", "expected"),
    [
        ("CS101_Lecture01.pdf", "CS101"),
        ("int-2204_lab1.pdf", "INT2204"),
        ("MATH 1093 notes.pdf", "MATH1093"),
        ("IMG_2025.jpg", None),
        ("SCAN_0001.pdf", None),
        ("WEEK_010.pdf", None),
        ("2025_report.pdf", None),
    ],
)
def test_extract_course_code_guards_against_false_positives(raw_name: str, expected: str | None) -> None:
    assert extract_course_code(raw_name) == expected


@given(
    dept=st.sampled_from(["CS", "MATH", "PHYS", "INT", "EE", "STAT", "BIO"]),
    num=st.integers(min_value=100, max_value=4999),
    sep=st.sampled_from(["", "-", "_", " "]),
    keyword_pair=st.sampled_from(
        [
            ("Lecture", "lecture"),
            ("Slides", "lecture"),
            ("Syllabus", "syllabus"),
            ("Lab01", "assignment"),
            ("HW02", "assignment"),
            ("Midterm_Exam", "assignment"),
            ("Notes", "notes"),
            ("Paper", "paper"),
            ("Textbook", "textbook"),
        ]
    ),
)
@settings(max_examples=40, deadline=None)
def test_property_course_and_doctype_routing_always_valid(
    dept: str,
    num: int,
    sep: str,
    keyword_pair: tuple[str, str],
) -> None:
    keyword, expected_doc_type = keyword_pair
    filename = f"{dept}{sep}{num}_{keyword}.pdf"
    subject = extract_course_code(filename)
    doc_type = classify_doc_type(filename)

    assert subject == f"{dept}{num}"
    assert doc_type == expected_doc_type
    assert DOC_TYPE_DIRS[doc_type] in {
        "lectures",
        "papers",
        "textbooks",
        "assignments",
        "notes",
        "syllabi",
        "other",
    }


@given(payload=st.binary(min_size=1, max_size=512))
@settings(max_examples=20, deadline=None)
def test_property_sha256_dedup_always_detects_identical_bytes(
    tmp_path_factory: pytest.TempPathFactory,
    payload: bytes,
) -> None:
    tmp_dir = tmp_path_factory.mktemp("dedup_prop")
    vault_root, db_path = _setup_vault_and_db(tmp_dir)

    orig = _write_vault_file(vault_root, "CS201/lectures/CS201_Lecture01.pdf", payload)
    sha = _index_document(
        db_path,
        file_path=orig,
        vault_rel_path="CS201/lectures/CS201_Lecture01.pdf",
        subject="CS201",
        doc_type="lecture",
    )
    _write_vault_file(vault_root, "inbox/incoming_copy.pdf", payload)

    triage = DeterministicTriageFilter(vault_root=vault_root, db_path=db_path)
    result = triage.triage_file("inbox/incoming_copy.pdf")

    assert result.decision == "duplicate"
    assert result.file_sha256 == sha
    assert result.llm_calls == 0
    assert result.proposal is not None
    assert result.proposal.op_type == "archive"
    assert result.proposal.target_rel_path.startswith("_archive/duplicates/")
