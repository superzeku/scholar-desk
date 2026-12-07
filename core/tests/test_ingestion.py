"""TDD test suite for Milestone 2 Slice 10: Page-Aware Document Ingestion & Chunking.

Covers:
- Multi-page PDF extraction via PyMuPDF (fitz) with accurate page_start / page_end
- Markdown (.md) and plain text (.txt) extraction
- Deterministic chunking (chunk_index, char_offset, chunk_id) + Hypothesis property tests
- Subject inference: top-level Vault folder (e.g. CS101/...) vs. "general" fallback for inbox/ and root
- Incremental indexing: skips unchanged file_sha256, re-indexes modified files cleanly
- Ring-1 negative containment: VaultJail path traversal rejection and zero Vault file mutations
- Strict Pydantic v2 validation on Milestone 2 RAG schemas
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from scholardesk.db import connect_ro, init_db
from scholardesk.ingestion import (
    VaultIngestor,
    chunk_pages,
    infer_subject_from_rel_path,
)
from scholardesk.rag_schemas import Citation, DocumentChunk, GroundedAnswer
from scholardesk.vault import VaultJailViolation, compute_sha256


def _create_multipage_pdf(path: Path, page_texts: list[str]) -> None:
    """Create a real multi-page PDF on disk using PyMuPDF for offline testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    try:
        for text in page_texts:
            page = doc.new_page()
            page.insert_textbox(pymupdf.Rect(50, 50, 540, 750), text)
        doc.save(str(path))
    finally:
        doc.close()


def _init_workspace(tmp_path: Path) -> tuple[Path, Path]:
    vault_root = tmp_path / "vault"
    vault_root.mkdir(parents=True, exist_ok=True)
    (vault_root / "inbox").mkdir(exist_ok=True)
    db_path = tmp_path / ".scholardesk" / "scholardesk.db"
    init_db(db_path)
    return vault_root, db_path


class TestSubjectInference:
    """Verify deterministic subject derivation rules."""

    def test_top_level_course_folder_becomes_subject(self) -> None:
        assert infer_subject_from_rel_path("CS101/lectures/lec01.pdf") == "CS101"
        assert infer_subject_from_rel_path("MATH202/notes.md") == "MATH202"

    def test_inbox_and_vault_root_default_to_general(self) -> None:
        assert infer_subject_from_rel_path("inbox/algorithms_book.pdf") == "general"
        assert infer_subject_from_rel_path("inbox/nested/notes.md") == "general"
        assert infer_subject_from_rel_path("standalone_notes.txt") == "general"

    def test_explicit_subject_overrides_path(self) -> None:
        assert infer_subject_from_rel_path("inbox/lec01.pdf", explicit_subject="CS201") == "CS201"


class TestRagSchemas:
    """Verify strict Pydantic v2 contracts (extra='forbid' and invariants)."""

    def test_document_chunk_forbids_extra_and_validates_pages(self) -> None:
        valid_sha = "a" * 64
        chunk = DocumentChunk(
            chunk_id=f"{valid_sha[:16]}_p1_c0",
            file_sha256=valid_sha,
            rel_path="CS101/lec01.pdf",
            filename="lec01.pdf",
            subject="CS101",
            doc_type="lecture",
            page_number=1,
            page_start=1,
            page_end=2,
            chunk_index=0,
            char_offset=0,
            text="Dynamic programming memoizes overlapping subproblems.",
        )
        assert chunk.doc_sha256 == valid_sha
        assert chunk.course_code == "CS101"

        with pytest.raises(ValidationError):
            DocumentChunk(
                chunk_id=f"{valid_sha[:16]}_p2_c0",
                file_sha256=valid_sha,
                rel_path="CS101/lec01.pdf",
                filename="lec01.pdf",
                subject="CS101",
                doc_type="lecture",
                page_number=2,
                page_start=2,
                page_end=1,  # invalid: page_end < page_start
                chunk_index=0,
                char_offset=0,
                text="Invalid page range.",
            )

        with pytest.raises(ValidationError):
            DocumentChunk.model_validate(
                {
                    **chunk.model_dump(),
                    "unexpected_field": "forbidden",
                }
            )

    def test_grounded_answer_refusal_and_citation_invariants(self) -> None:
        # REFUSED requires non-empty refusal_reason
        with pytest.raises(ValidationError):
            GroundedAnswer(
                answer_markdown="Cannot answer.",
                citations=[],
                confidence=0.0,
                refusal_reason=None,
                status="REFUSED",
                subject="CS101",
            )

        # GROUNDED requires non-empty citations and null refusal_reason
        with pytest.raises(ValidationError):
            GroundedAnswer(
                answer_markdown="Claim without citations.",
                citations=[],
                confidence=0.9,
                refusal_reason=None,
                status="GROUNDED",
                subject="CS101",
            )

        cit = Citation(
            chunk_id="a" * 16 + "_p1_c0",
            filename="lec01.pdf",
            rel_path="CS101/lec01.pdf",
            page_number=1,
            page_start=1,
            page_end=1,
            quote_span="Bellman-Ford runs in O(VE).",
        )
        ans = GroundedAnswer(
            answer_markdown="Bellman-Ford runs in O(VE) [lec01.pdf - Page 1].",
            citations=[cit],
            confidence=0.92,
            refusal_reason=None,
            status="GROUNDED",
            subject="CS101",
        )
        assert ans.status == "GROUNDED"


class TestVaultIngestion:
    """Verify page-aware PDF/Markdown/text extraction, chunking, and incremental indexing."""

    def test_multipage_pdf_extraction_tracks_page_boundaries(self, tmp_path: Path) -> None:
        vault_root, db_path = _init_workspace(tmp_path)
        pdf_path = vault_root / "CS201" / "lectures" / "CS201_Lecture05.pdf"
        page1 = "Page One Intro: " + ("Alpha graph theory concepts. " * 12)
        page2 = "Page Two Proof: " + ("Bellman-Ford relaxes edges repeatedly. " * 12)
        page3 = "Page Three Summary: " + ("Negative weight cycles are detected. " * 12)
        _create_multipage_pdf(pdf_path, [page1, page2, page3])

        original_sha = compute_sha256(pdf_path)
        ingestor = VaultIngestor(vault_root=vault_root, db_path=db_path, chunk_size=260, chunk_overlap=40)
        result = ingestor.ingest_file("CS201/lectures/CS201_Lecture05.pdf")

        assert result.status == "indexed"
        assert result.file_sha256 == original_sha
        assert result.subject == "CS201"
        assert result.doc_type == "lecture"
        assert result.page_count == 3
        assert len(result.chunks) >= 3

        # Page boundaries must span 1 through 3 and be monotonic
        assert result.chunks[0].page_start == 1
        assert result.chunks[-1].page_end == 3
        assert all(c.page_number == c.page_start for c in result.chunks)
        assert all(c.page_end >= c.page_start for c in result.chunks)
        assert [c.chunk_index for c in result.chunks] == list(range(len(result.chunks)))
        offsets = [c.char_offset for c in result.chunks]
        assert offsets == sorted(offsets)

        # At least one chunk spans across a page boundary when chunk_size crosses pages
        assert any(c.page_end > c.page_start for c in result.chunks)

        # Verify SQLite documents metadata recorded accurately (and Vault file untouched)
        assert compute_sha256(pdf_path) == original_sha
        conn = connect_ro(db_path)
        try:
            row = conn.execute(
                """
                SELECT file_sha256, vault_rel_path, subject, doc_type, page_count
                FROM documents
                WHERE file_sha256 = ?
                """,
                (original_sha,),
            ).fetchone()
        finally:
            conn.close()
        assert row is not None
        assert row["vault_rel_path"] == "CS201/lectures/CS201_Lecture05.pdf"
        assert row["subject"] == "CS201"
        assert row["page_count"] == 3

    def test_markdown_and_text_extraction_with_general_fallback(self, tmp_path: Path) -> None:
        vault_root, db_path = _init_workspace(tmp_path)
        md_file = vault_root / "inbox" / "study_notes.md"
        txt_file = vault_root / "readme_notes.txt"
        md_file.write_text("# Bellman-Ford\n\nRelaxes all edges V-1 times.\n" * 10, encoding="utf-8")
        txt_file.write_text("Dijkstra requires non-negative edge weights.\n" * 10, encoding="utf-8")

        ingestor = VaultIngestor(vault_root=vault_root, db_path=db_path, chunk_size=180, chunk_overlap=30)
        summary = ingestor.ingest_vault()

        assert summary.indexed_count == 2
        assert summary.skipped_count == 0
        assert summary.total_chunks > 0

        by_path = {item.rel_path: item for item in summary.files}
        assert by_path["inbox/study_notes.md"].subject == "general"
        assert by_path["readme_notes.txt"].subject == "general"
        assert all(c.page_start == 1 and c.page_end == 1 for c in by_path["inbox/study_notes.md"].chunks)

    def test_incremental_indexing_skips_unchanged_and_reindexes_modified(self, tmp_path: Path) -> None:
        vault_root, db_path = _init_workspace(tmp_path)
        note_path = vault_root / "CS101" / "notes" / "lecture1.md"
        note_path.parent.mkdir(parents=True, exist_ok=True)
        note_path.write_text("Initial version of lecture 1 notes on recursion.", encoding="utf-8")
        sha_v1 = compute_sha256(note_path)

        ingestor = VaultIngestor(vault_root=vault_root, db_path=db_path, chunk_size=200, chunk_overlap=20)
        first = ingestor.ingest_file("CS101/notes/lecture1.md")
        assert first.status == "indexed"
        assert first.file_sha256 == sha_v1
        assert len(first.chunks) == 1

        # Second run on unchanged file must skip with 0 chunks re-emitted
        second = ingestor.ingest_file("CS101/notes/lecture1.md")
        assert second.status == "skipped_unchanged"
        assert second.file_sha256 == sha_v1
        assert second.chunks == []

        # Modify file content -> new SHA-256 -> must reindex and report previous_sha256
        note_path.write_text("Updated version of lecture 1 notes covering tail recursion and stacks.", encoding="utf-8")
        sha_v2 = compute_sha256(note_path)
        assert sha_v2 != sha_v1

        third = ingestor.ingest_file("CS101/notes/lecture1.md")
        assert third.status == "reindexed"
        assert third.file_sha256 == sha_v2
        assert third.previous_sha256 == sha_v1
        assert len(third.chunks) == 1
        assert "tail recursion" in third.chunks[0].text

    def test_empty_file_produces_empty_status_without_crash(self, tmp_path: Path) -> None:
        vault_root, db_path = _init_workspace(tmp_path)
        empty_md = vault_root / "inbox" / "blank.md"
        empty_md.write_text("   \n\n\t  ", encoding="utf-8")

        ingestor = VaultIngestor(vault_root=vault_root, db_path=db_path)
        result = ingestor.ingest_file("inbox/blank.md")
        assert result.status == "empty"
        assert result.chunks == []

    def test_ring1_vault_jail_blocks_path_traversal(self, tmp_path: Path) -> None:
        vault_root, db_path = _init_workspace(tmp_path)
        outside = tmp_path / "secret.txt"
        outside.write_text("Top secret outside vault.", encoding="utf-8")

        ingestor = VaultIngestor(vault_root=vault_root, db_path=db_path)
        for bad_path in (
            "../secret.txt",
            "../../Windows/System32/cmd.exe",
            "C:/Windows/win.ini",
            "//server/share/doc.pdf",
        ):
            with pytest.raises(VaultJailViolation):
                ingestor.ingest_file(bad_path)


class TestChunkingProperties:
    """Hypothesis property-based tests for deterministic chunker invariants."""

    @settings(max_examples=40, deadline=None)
    @given(
        page_texts=st.lists(
            st.text(
                alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"),
                min_size=1,
                max_size=120,
            ),
            min_size=1,
            max_size=5,
        ),
        chunk_size=st.integers(min_value=20, max_value=150),
        overlap_ratio=st.floats(min_value=0.0, max_value=0.5),
    )
    def test_chunk_pages_invariants(
        self,
        page_texts: list[str],
        chunk_size: int,
        overlap_ratio: float,
    ) -> None:
        chunk_overlap = min(chunk_size - 1, int(chunk_size * overlap_ratio))
        pages = [(idx, text) for idx, text in enumerate(page_texts, start=1)]
        sha = "b" * 64

        chunks_a = chunk_pages(
            pages,
            file_sha256=sha,
            rel_path="CS101/prop.pdf",
            subject="CS101",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        chunks_b = chunk_pages(
            pages,
            file_sha256=sha,
            rel_path="CS101/prop.pdf",
            subject="CS101",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        # Determinism
        assert chunks_a == chunks_b

        # Structural invariants
        assert [c.chunk_index for c in chunks_a] == list(range(len(chunks_a)))
        assert len({c.chunk_id for c in chunks_a}) == len(chunks_a)
        offsets = [c.char_offset for c in chunks_a]
        assert offsets == sorted(offsets)
        for chunk in chunks_a:
            assert 1 <= chunk.page_start <= chunk.page_end <= len(pages)
            assert chunk.page_number == chunk.page_start
            assert chunk.text.strip() != ""
