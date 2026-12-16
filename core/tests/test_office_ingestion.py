"""TDD test suite for Slice 20: Multi-Format Office Document Ingestion (.docx, .pptx, .doc).

Covers:
- Slide-aware .pptx extraction (shapes, tables, speaker notes, Vietnamese UTF-8, numeric slide sorting)
- Paragraph & table .docx extraction with explicit Word page breaks (w:br[@w:type="page"], w:lastRenderedPageBreak)
- Incremental SHA-256 skip on unchanged Office documents and re-index on modification
- Legacy .doc handling: mocked local soffice conversion into isolated temp dir strictly outside Vault,
  pure-Python fallback when soffice is absent, fail-closed skip on undecodable binary, zero Vault mutations
- Ring-1 negative containment: corrupted ZIP/Office files, oversized zip-bomb entries rejected cleanly
  without crashing batch Vault ingestion
- End-to-end VaultIngestor -> HybridRetriever search returning .pptx / .docx hits with accurate slide/page spans
"""

from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import pytest

from scholardesk.db import connect_ro, init_db
from scholardesk.ingestion import (
    MAX_ARCHIVE_ENTRIES,
    MAX_ARCHIVE_ENTRY_BYTES,
    SUPPORTED_EXTENSIONS,
    OfficeExtractionError,
    VaultIngestor,
    extract_pages,
)
from scholardesk.retrieval import DeterministicHashEmbedder, HybridRetriever
from scholardesk.vault import compute_sha256


def _init_workspace(tmp_path: Path) -> tuple[Path, Path]:
    vault_root = tmp_path / "vault"
    vault_root.mkdir(parents=True, exist_ok=True)
    (vault_root / "inbox").mkdir(exist_ok=True)
    db_path = tmp_path / ".scholardesk" / "scholardesk.db"
    init_db(db_path)
    return vault_root, db_path


def _create_minimal_pptx(
    path: Path,
    slides: list[dict[str, Any]],
) -> None:
    """Create a valid minimal OOXML .pptx archive using Python stdlib only.

    Each slide dict supports:
      - number: int (1-based slide index)
      - paragraphs: list[str]
      - table: list[list[str]] (optional)
      - notes: str (optional speaker notes)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            "</Types>",
        )
        for slide in slides:
            slide_num = int(slide["number"])
            paragraphs: list[str] = list(slide.get("paragraphs", []))
            table: list[list[str]] = list(slide.get("table", []))
            notes: str | None = slide.get("notes")

            p_xml = "".join(
                f"<a:p><a:r><a:t>{escape(text)}</a:t></a:r></a:p>"
                for text in paragraphs
            )
            tbl_xml = ""
            if table:
                rows_xml = []
                for row in table:
                    cells_xml = "".join(
                        f"<a:tc><a:txBody><a:bodyPr/><a:lstStyle/>"
                        f"<a:p><a:r><a:t>{escape(cell)}</a:t></a:r></a:p>"
                        f"</a:txBody></a:tc>"
                        for cell in row
                    )
                    rows_xml.append(f"<a:tr>{cells_xml}</a:tr>")
                tbl_xml = (
                    "<p:graphicFrame>"
                    "<a:graphic><a:graphicData>"
                    f"<a:tbl>{''.join(rows_xml)}</a:tbl>"
                    "</a:graphicData></a:graphic>"
                    "</p:graphicFrame>"
                )

            slide_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
                "<p:cSld><p:spTree>"
                f"<p:sp><p:txBody><a:bodyPr/><a:lstStyle/>{p_xml}</p:txBody></p:sp>"
                f"{tbl_xml}"
                "</p:spTree></p:cSld>"
                "</p:sld>"
            )
            zf.writestr(f"ppt/slides/slide{slide_num}.xml", slide_xml.encode("utf-8"))

            if notes:
                notes_xml = (
                    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                    '<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                    'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
                    "<p:cSld><p:spTree>"
                    f"<p:sp><p:txBody><a:bodyPr/><a:lstStyle/>"
                    f"<a:p><a:r><a:t>{escape(notes)}</a:t></a:r></a:p>"
                    "</p:txBody></p:sp>"
                    "</p:spTree></p:cSld>"
                    "</p:notes>"
                )
                zf.writestr(f"ppt/notesSlides/notesSlide{slide_num}.xml", notes_xml.encode("utf-8"))
                rels_xml = (
                    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    f'<Relationship Id="rId1" '
                    f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" '
                    f'Target="../notesSlides/notesSlide{slide_num}.xml"/>'
                    "</Relationships>"
                )
                zf.writestr(f"ppt/slides/_rels/slide{slide_num}.xml.rels", rels_xml.encode("utf-8"))


def _create_minimal_docx(
    path: Path,
    body_xml: str,
) -> None:
    """Create a valid minimal OOXML .docx archive with custom <w:body> XML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body_xml}</w:body>"
        "</w:document>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="xml" ContentType="application/xml"/>'
            "</Types>",
        )
        zf.writestr("word/document.xml", doc_xml.encode("utf-8"))


class TestOfficeExtensionSupport:
    """Verify .docx, .pptx, and .doc are registered alongside existing formats."""

    def test_supported_extensions_include_office_and_existing_formats(self) -> None:
        assert {".pdf", ".md", ".txt", ".docx", ".pptx", ".doc"}.issubset(SUPPORTED_EXTENSIONS)


class TestPptxSlideAwareIngestion:
    """Verify slide-aware .pptx extraction (numeric ordering, tables, notes, Vietnamese UTF-8)."""

    def test_pptx_multislide_vietnamese_table_and_notes_map_to_exact_slide_pages(self, tmp_path: Path) -> None:
        vault_root, db_path = _init_workspace(tmp_path)
        pptx_path = vault_root / "CS301" / "lectures" / "CS301_Lecture02_Slides.pptx"

        # Write slides out of lexical order (1, 2, 10) to verify numeric sorting (1 < 2 < 10)
        _create_minimal_pptx(
            pptx_path,
            slides=[
                {
                    "number": 10,
                    "paragraphs": ["Kết luận chương: Cây cân bằng AVL đảm bảo O(log n)."],
                    "notes": "Ghi chú giảng viên: Nhấn mạnh phép xoay trái và xoay phải.",
                },
                {
                    "number": 1,
                    "paragraphs": ["Bài giảng 2: Cấu trúc dữ liệu và Giải thuật", "Tổng quan độ phức tạp thời gian."],
                },
                {
                    "number": 2,
                    "paragraphs": ["Bảng so sánh thuật toán tìm đường ngắn nhất:"],
                    "table": [
                        ["Thuật toán", "Độ phức tạp"],
                        ["Dijkstra", "O((V + E) log V)"],
                        ["Bellman-Ford", "O(VE)"],
                    ],
                },
            ],
        )

        pages = extract_pages(pptx_path)
        assert [p[0] for p in pages] == [1, 2, 10]
        assert "Cấu trúc dữ liệu và Giải thuật" in pages[0][1]
        assert "Dijkstra" in pages[1][1]
        assert "Bellman-Ford" in pages[1][1]
        assert "O(VE)" in pages[1][1]
        assert "Cây cân bằng AVL" in pages[2][1]
        assert "Nhấn mạnh phép xoay trái" in pages[2][1]

        original_sha = compute_sha256(pptx_path)
        ingestor = VaultIngestor(vault_root=vault_root, db_path=db_path, chunk_size=140, chunk_overlap=20)
        result = ingestor.ingest_file("CS301/lectures/CS301_Lecture02_Slides.pptx")

        assert result.status == "indexed"
        assert result.subject == "CS301"
        assert result.doc_type == "lecture"
        assert result.file_sha256 == original_sha
        assert len(result.chunks) >= 3
        assert result.chunks[0].page_start == 1
        assert result.chunks[-1].page_end == 10
        assert all(1 <= c.page_start <= c.page_end for c in result.chunks)
        assert all(c.page_number == c.page_start for c in result.chunks)

        # Incremental re-index must skip unchanged SHA-256
        second = ingestor.ingest_file("CS301/lectures/CS301_Lecture02_Slides.pptx")
        assert second.status == "skipped_unchanged"
        assert second.file_sha256 == original_sha
        assert second.chunks == []

        # Vault file untouched
        assert compute_sha256(pptx_path) == original_sha


class TestDocxParagraphTableAndPageBreaks:
    """Verify .docx paragraph/table order, explicit Word page breaks, and Vietnamese UTF-8."""

    def test_docx_preserves_order_tables_vietnamese_and_explicit_page_breaks(self, tmp_path: Path) -> None:
        vault_root, db_path = _init_workspace(tmp_path)
        docx_path = vault_root / "MATH201" / "notes" / "DaiSoTuyenTinh_Notes.docx"

        body_xml = (
            "<w:p><w:r><w:t>Trang 1: Không gian véctơ và cơ sở trực chuẩn.</w:t></w:r></w:p>"
            "<w:tbl>"
            "  <w:tr>"
            "    <w:tc><w:p><w:r><w:t>Khái niệm</w:t></w:r></w:p></w:tc>"
            "    <w:tc><w:p><w:r><w:t>Định nghĩa</w:t></w:r></w:p></w:tc>"
            "  </w:tr>"
            "  <w:tr>"
            "    <w:tc><w:p><w:r><w:t>Hạng ma trận</w:t></w:r></w:p></w:tc>"
            "    <w:tc><w:p><w:r><w:t>Số chiều không gian cột</w:t></w:r></w:p></w:tc>"
            "  </w:tr>"
            "</w:tbl>"
            '<w:p><w:r><w:br w:type="page"/></w:r>'
            "<w:r><w:t>Trang 2: Trị riêng và véctơ riêng của ma trận vuông.</w:t></w:r></w:p>"
            "<w:p><w:r><w:lastRenderedPageBreak/><w:t>Trang 3: Phân rã giá trị kỳ dị SVD.</w:t></w:r></w:p>"
        )
        _create_minimal_docx(docx_path, body_xml)

        pages = extract_pages(docx_path)
        assert [p[0] for p in pages] == [1, 2, 3]
        assert "Không gian véctơ" in pages[0][1]
        assert "Hạng ma trận" in pages[0][1]
        assert "Số chiều không gian cột" in pages[0][1]
        # Paragraph comes before table in page 1
        assert pages[0][1].index("Không gian véctơ") < pages[0][1].index("Hạng ma trận")
        assert "Trị riêng và véctơ riêng" in pages[1][1]
        assert "Phân rã giá trị kỳ dị SVD" in pages[2][1]

        ingestor = VaultIngestor(vault_root=vault_root, db_path=db_path, chunk_size=120, chunk_overlap=15)
        result = ingestor.ingest_file("MATH201/notes/DaiSoTuyenTinh_Notes.docx")

        assert result.status == "indexed"
        assert result.page_count == 3
        assert result.chunks[0].page_start == 1
        assert result.chunks[-1].page_end == 3
        assert all(1 <= c.page_start <= c.page_end <= 3 for c in result.chunks)

        # Verify SQLite metadata row
        conn = connect_ro(db_path)
        try:
            row = conn.execute(
                "SELECT page_count, subject, doc_type FROM documents WHERE file_sha256 = ?",
                (result.file_sha256,),
            ).fetchone()
        finally:
            conn.close()
        assert row is not None
        assert row["page_count"] == 3
        assert row["subject"] == "MATH201"
        assert row["doc_type"] == "notes"

    def test_docx_without_page_breaks_defaults_to_page_one(self, tmp_path: Path) -> None:
        docx_path = tmp_path / "simple.docx"
        _create_minimal_docx(
            docx_path,
            "<w:p><w:r><w:t>Single page Word document content.</w:t></w:r></w:p>",
        )
        pages = extract_pages(docx_path)
        assert len(pages) == 1
        assert pages[0][0] == 1
        assert "Single page Word document content." in pages[0][1]


class TestLegacyDocHandling:
    """Verify .doc conversion via mocked soffice (outside Vault) and pure-Python fallback."""

    def test_doc_uses_mocked_soffice_strictly_outside_vault_with_zero_vault_mutations(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        vault_root, db_path = _init_workspace(tmp_path)
        doc_path = vault_root / "CS101" / "assignments" / "hw1_legacy.doc"
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        doc_path.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64)
        original_sha = compute_sha256(doc_path)
        vault_files_before = sorted(p.relative_to(vault_root).as_posix() for p in vault_root.rglob("*"))

        recorded_calls: list[dict[str, Any]] = []

        def fake_which(cmd: str) -> str | None:
            if cmd == "soffice":
                return "C:/Program Files/LibreOffice/program/soffice.exe"
            return None

        def fake_subprocess_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            recorded_calls.append({"cmd": cmd, "kwargs": kwargs})
            assert kwargs.get("shell") is False
            assert kwargs.get("timeout") == 30
            outdir_idx = cmd.index("--outdir") + 1
            outdir = Path(cmd[outdir_idx]).resolve()
            # Conversion directory MUST be strictly outside Vault
            assert not outdir.is_relative_to(vault_root.resolve())

            converted = outdir / f"{doc_path.stem}.docx"
            _create_minimal_docx(
                converted,
                "<w:p><w:r><w:t>Bài tập 1: Phân tích độ phức tạp đệ quy.</w:t></w:r></w:p>"
                '<w:p><w:r><w:br w:type="page"/></w:r><w:r><w:t>Câu 2: Chứng minh định lý Master.</w:t></w:r></w:p>',
            )
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

        monkeypatch.setattr("scholardesk.ingestion.shutil.which", fake_which)
        monkeypatch.setattr("scholardesk.ingestion.subprocess.run", fake_subprocess_run)

        ingestor = VaultIngestor(vault_root=vault_root, db_path=db_path, chunk_size=120, chunk_overlap=10)
        result = ingestor.ingest_file("CS101/assignments/hw1_legacy.doc")

        assert len(recorded_calls) == 1
        assert result.status == "indexed"
        assert result.page_count == 2
        assert any("đệ quy" in c.text for c in result.chunks)
        assert any("định lý Master" in c.text for c in result.chunks)
        assert all(1 <= c.page_start <= c.page_end <= 2 for c in result.chunks)

        # Zero mutations inside Vault
        assert compute_sha256(doc_path) == original_sha
        vault_files_after = sorted(p.relative_to(vault_root).as_posix() for p in vault_root.rglob("*"))
        assert vault_files_after == vault_files_before

    def test_doc_fallback_without_soffice_extracts_utf16le_runs_and_never_mutates_vault(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        vault_root, db_path = _init_workspace(tmp_path)
        doc_path = vault_root / "CS101" / "notes" / "legacy_notes.doc"
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        # Simulate OLE2 header + UTF-16LE Word 97-2003 text payload + binary padding
        payload = (
            b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
            + b"\x00" * 32
            + "Dynamic programming solves overlapping subproblems efficiently.".encode("utf-16le")
            + b"\x00\x00\xff\xfe\x00\x00"
            + "Root Entry".encode("utf-16le")
            + b"\x00" * 16
        )
        doc_path.write_bytes(payload)
        original_sha = compute_sha256(doc_path)

        monkeypatch.setattr("scholardesk.ingestion.shutil.which", lambda _cmd: None)

        ingestor = VaultIngestor(vault_root=vault_root, db_path=db_path)
        result = ingestor.ingest_file("CS101/notes/legacy_notes.doc")

        assert result.status == "indexed"
        assert result.page_count == 1
        assert len(result.chunks) >= 1
        assert "Dynamic programming solves overlapping subproblems" in result.chunks[0].text
        assert all(1 <= c.page_start <= c.page_end for c in result.chunks)
        assert compute_sha256(doc_path) == original_sha

    def test_doc_undecodable_binary_fails_closed_without_crashing_batch(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        vault_root, db_path = _init_workspace(tmp_path)
        bad_doc = vault_root / "CS101" / "broken.doc"
        bad_doc.parent.mkdir(parents=True, exist_ok=True)
        bad_doc.write_bytes(bytes([0x00, 0xFF, 0x01, 0xFE]) * 64)

        good_md = vault_root / "CS101" / "good.md"
        good_md.write_text("Valid markdown document inside the same batch.", encoding="utf-8")

        monkeypatch.setattr("scholardesk.ingestion.shutil.which", lambda _cmd: None)

        ingestor = VaultIngestor(vault_root=vault_root, db_path=db_path)
        summary = ingestor.ingest_vault()

        assert summary.indexed_count == 1
        assert summary.empty_count == 1
        by_path = {f.rel_path: f for f in summary.files}
        assert by_path["CS101/broken.doc"].status == "empty"
        assert by_path["CS101/good.md"].status == "indexed"


class TestRing1OfficeHardening:
    """Ring-1 negative containment tests for corrupted files and zip-bomb payloads."""

    def test_corrupted_office_zip_rejected_and_does_not_crash_vault_batch(self, tmp_path: Path) -> None:
        vault_root, db_path = _init_workspace(tmp_path)
        corrupt_docx = vault_root / "CS101" / "corrupt.docx"
        corrupt_docx.parent.mkdir(parents=True, exist_ok=True)
        corrupt_docx.write_bytes(b"NOT_A_VALID_ZIP_FILE_CONTENT")

        corrupt_pptx = vault_root / "CS101" / "corrupt.pptx"
        with zipfile.ZipFile(corrupt_pptx, "w") as zf:
            zf.writestr("ppt/slides/slide1.xml", b"<p:sld><broken_unclosed_xml")

        valid_txt = vault_root / "CS101" / "healthy.txt"
        valid_txt.write_text("Healthy text file must still be indexed.", encoding="utf-8")

        # Direct extraction raises OfficeExtractionError (fail-closed)
        with pytest.raises(OfficeExtractionError):
            extract_pages(corrupt_docx)
        with pytest.raises(OfficeExtractionError):
            extract_pages(corrupt_pptx)

        # Batch ingestion handles malformed files cleanly without crashing
        ingestor = VaultIngestor(vault_root=vault_root, db_path=db_path)
        summary = ingestor.ingest_vault()
        assert summary.indexed_count == 1
        assert summary.empty_count == 2
        by_path = {f.rel_path: f for f in summary.files}
        assert by_path["CS101/healthy.txt"].status == "indexed"
        assert by_path["CS101/corrupt.docx"].status == "empty"
        assert by_path["CS101/corrupt.pptx"].status == "empty"

    def test_zip_bomb_oversized_entry_rejected_cleanly(self, tmp_path: Path) -> None:
        vault_root, db_path = _init_workspace(tmp_path)
        bomb_docx = vault_root / "CS101" / "zipbomb.docx"
        bomb_docx.parent.mkdir(parents=True, exist_ok=True)

        # Highly compressible payload exceeding MAX_ARCHIVE_ENTRY_BYTES uncompressed
        oversized_payload = b"A" * (MAX_ARCHIVE_ENTRY_BYTES + 1024)
        with zipfile.ZipFile(bomb_docx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("word/document.xml", oversized_payload)

        with pytest.raises(OfficeExtractionError, match="cap|limit|size|exceed"):
            extract_pages(bomb_docx)

        ingestor = VaultIngestor(vault_root=vault_root, db_path=db_path)
        res = ingestor.ingest_file("CS101/zipbomb.docx")
        assert res.status == "empty"
        assert res.chunks == []

    def test_zip_bomb_excessive_entry_count_rejected_cleanly(self, tmp_path: Path) -> None:
        bomb_pptx = tmp_path / "many_entries.pptx"
        with zipfile.ZipFile(bomb_pptx, "w", compression=zipfile.ZIP_STORED) as zf:
            for idx in range(MAX_ARCHIVE_ENTRIES + 5):
                zf.writestr(f"junk/entry_{idx}.txt", b"x")

        with pytest.raises(OfficeExtractionError, match="entries|limit|exceed"):
            extract_pages(bomb_pptx)


class TestEndToEndOfficeRetrieval:
    """End-to-end VaultIngestor -> HybridRetriever search for .pptx and .docx hits."""

    def test_ingestor_to_hybrid_retriever_returns_accurate_slide_and_page_hits(self, tmp_path: Path) -> None:
        vault_root, db_path = _init_workspace(tmp_path)

        pptx_path = vault_root / "CS401" / "lectures" / "CS401_Distributed.pptx"
        _create_minimal_pptx(
            pptx_path,
            slides=[
                {"number": 1, "paragraphs": ["Introduction to Distributed Systems."]},
                {"number": 2, "paragraphs": ["Logical clocks and Lamport timestamps."]},
                {
                    "number": 3,
                    "paragraphs": ["Raft consensus elects a leader using randomized election timeouts."],
                },
            ],
        )

        docx_path = vault_root / "CS401" / "notes" / "CS401_Consistency.docx"
        _create_minimal_docx(
            docx_path,
            "<w:p><w:r><w:t>Page 1 overview of eventual consistency models.</w:t></w:r></w:p>"
            '<w:p><w:r><w:br w:type="page"/></w:r>'
            "<w:r><w:t>Linearizability guarantees a total order "
            "consistent with real-time invocation.</w:t></w:r></w:p>",
        )

        ingestor = VaultIngestor(vault_root=vault_root, db_path=db_path, chunk_size=120, chunk_overlap=10)
        summary = ingestor.ingest_vault()
        assert summary.indexed_count == 2

        all_chunks = [chunk for file_res in summary.files for chunk in file_res.chunks]
        retriever = HybridRetriever(
            db_path=db_path,
            vault_root=vault_root,
            embedder=DeterministicHashEmbedder(),
        )
        indexed_chunks = retriever.index_chunks(all_chunks)
        assert indexed_chunks == len(all_chunks)

        # Search for Raft consensus -> must hit slide 3 of the .pptx
        pptx_hits = retriever.search("Raft consensus leader election timeouts", subject="CS401", top_k=3)
        assert len(pptx_hits) >= 1
        top_pptx = next((h for h in pptx_hits if h.filename == "CS401_Distributed.pptx"), None)
        assert top_pptx is not None
        assert top_pptx.page_start == 3
        assert top_pptx.page_end == 3

        # Search for Linearizability -> must hit page 2 of the .docx
        docx_hits = retriever.search("Linearizability real-time invocation", subject="CS401", top_k=3)
        assert len(docx_hits) >= 1
        top_docx = next((h for h in docx_hits if h.filename == "CS401_Consistency.docx"), None)
        assert top_docx is not None
        assert top_docx.page_start == 2
        assert top_docx.page_end == 2
