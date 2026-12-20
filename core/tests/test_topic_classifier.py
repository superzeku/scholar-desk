"""Tests for Slice 21: Content-Aware Topic Classifier & Smart Filename Normalizer.

100% offline test suite covering:
- Content-driven classification across PDF, PPTX, DOCX, legacy DOC, MD, TXT
- Bounded read-only snippet extraction (first 3 pages/slides, capped at 2,500 chars)
- Smart filename normalization (noisy suffixes, diacritics, max length, traversal/Windows reserved rejection)
- Custom non-student domain taxonomy extensibility (finance, legal, design)
- Optional loopback-only local LLM refinement with ephemeral 127.0.0.1:0 mock server & fail-closed fallback
- Ring-1 containment (non-loopback rejection, VaultJail enforcement, zero Vault mutations, immutable TopicProposal)
"""

from __future__ import annotations

import json
import socket
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import pymupdf
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from scholardesk.llm_runtime import LoopbackOnlyError
from scholardesk.schemas import TopicProposal
from scholardesk.topic_classifier import (
    DEFAULT_MAX_SNIPPET_CHARS,
    DEFAULT_MAX_SNIPPET_PAGES,
    classify_file_topic,
    extract_content_snippet,
    propose_clean_filename,
    refine_with_local_llm,
)
from scholardesk.vault import VaultJail, VaultJailViolation, compute_sha256

# ---------------------------------------------------------------------------
# Offline document fixture builders (0 external dependencies / 0 network)
# ---------------------------------------------------------------------------


def _create_pdf(path: Path, pages: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


def _create_docx(path: Path, paragraphs: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    p_xml = "".join(
        f"<w:p><w:r><w:t>{xml_escape(text)}</w:t></w:r></w:p>"
        for text in paragraphs
    )
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{p_xml}</w:body>"
        "</w:document>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", doc_xml.encode("utf-8"))


def _create_pptx(path: Path, slides: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, text in enumerate(slides, start=1):
            slide_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                "<p:cSld><p:spTree><p:sp><p:txBody>"
                f"<a:p><a:r><a:t>{xml_escape(text)}</a:t></a:r></a:p>"
                "</p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
            )
            zf.writestr(f"ppt/slides/slide{idx}.xml", slide_xml.encode("utf-8"))


def _create_legacy_doc(path: Path, text: str) -> None:
    """Create a synthetic binary .doc payload with UTF-16LE text readable by ingestion fallback."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 32
    payload = header + text.encode("utf-16-le") + b"\x00" * 16
    path.write_bytes(payload)


def _snapshot_vault(vault_root: Path) -> dict[str, str]:
    """Capture exact relative path -> sha256 mapping of every file in vault_root."""
    snap: dict[str, str] = {}
    for item in sorted(vault_root.rglob("*")):
        if item.is_file():
            rel = item.relative_to(vault_root).as_posix()
            snap[rel] = compute_sha256(item)
    return snap


# ---------------------------------------------------------------------------
# Ephemeral loopback mock llama-server
# ---------------------------------------------------------------------------


class _MockLlamaServer:
    def __init__(self, response_content: str, *, status_code: int = 200) -> None:
        self.response_content = response_content
        self.status_code = status_code
        self.received_payloads: list[dict[str, Any]] = []
        self._server: HTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> _MockLlamaServer:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                parent.received_payloads.append(json.loads(raw.decode("utf-8")))

                body = json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": parent.response_content,
                                    "role": "assistant",
                                }
                            }
                        ]
                    }
                ).encode("utf-8")
                self.send_response(parent.status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._server = HTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}"


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# ---------------------------------------------------------------------------
# 1. Content-Driven Classification Tests
# ---------------------------------------------------------------------------


class TestContentDrivenClassification:
    def test_generically_named_files_classified_from_actual_content(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()

        _create_pdf(
            vault / "doc1.pdf",
            [
                "Introduction to Python programming using numpy arrays and pandas DataFrame.",
                "def compute_mean(values): import numpy as np; return np.mean(values)",
            ],
        )
        _create_pptx(
            vault / "slide_week2.pptx",
            [
                "C++ Memory Management and Pointers",
                "#include <iostream>\nstd::vector<int> items; int* ptr = nullptr;",
            ],
        )
        _create_docx(
            vault / "bai_tap.docx",
            [
                "Machine Learning Homework: Supervised Learning and Random Forest.",
                "Compare logistic regression, gradient boosting, and cross-validation against overfitting.",
            ],
        )
        _create_legacy_doc(
            vault / "quy hoạch dong.doc",
            "Bài giảng Quy hoạch động và thuật toán chia để trị, độ phức tạp thời gian Big-O.",
        )
        (vault / "notes_final.md").write_text(
            "Relational database query optimization.\n"
            "SELECT user_id, COUNT(*) FROM orders INNER JOIN users WHERE active = 1 GROUP BY user_id;\n"
            "PostgreSQL primary key and foreign key indexes.",
            encoding="utf-8",
        )

        p_py = classify_file_topic(vault, "doc1.pdf")
        assert p_py.topic_slug == "python"
        assert p_py.proposed_filename == "doc1.pdf"
        assert p_py.target_rel_path == "organized/python/doc1.pdf"
        assert p_py.source_stage == "deterministic"
        assert p_py.confidence >= 0.65

        p_cpp = classify_file_topic(vault, "slide_week2.pptx")
        assert p_cpp.topic_slug == "cpp"
        assert p_cpp.target_rel_path == "organized/cpp/slide-week2.pptx"
        assert p_cpp.source_stage == "deterministic"

        p_ml = classify_file_topic(vault, "bai_tap.docx")
        assert p_ml.topic_slug == "machine-learning"
        assert p_ml.target_rel_path == "organized/machine-learning/bai-tap.docx"
        assert p_ml.source_stage == "deterministic"

        p_algo = classify_file_topic(vault, "quy hoạch dong.doc")
        assert p_algo.topic_slug == "algorithms"
        assert p_algo.proposed_filename == "quy-hoach-dong.doc"
        assert p_algo.target_rel_path == "organized/algorithms/quy-hoach-dong.doc"
        assert p_algo.source_stage == "deterministic"

        p_sql = classify_file_topic(vault, "notes_final.md")
        assert p_sql.topic_slug == "sql"
        assert p_sql.target_rel_path == "organized/sql/notes-final.md"
        assert p_sql.source_stage == "deterministic"

    def test_snippet_extraction_is_bounded_to_first_3_pages_and_2500_chars(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()

        long_page = "Python numpy pandas dataframe tutorial. " * 40
        pages = [
            f"PAGE_ONE {long_page}",
            f"PAGE_TWO {long_page}",
            f"PAGE_THREE {long_page}",
            "PAGE_FOUR_SHOULD_NOT_APPEAR SELECT * FROM secret_table WHERE id = 1",
            "PAGE_FIVE_SHOULD_NOT_APPEAR PostgreSQL SQL",
        ]
        _create_pdf(vault / "big_notes.pdf", pages)

        snippet = extract_content_snippet(
            vault,
            "big_notes.pdf",
            max_pages=DEFAULT_MAX_SNIPPET_PAGES,
            max_chars=DEFAULT_MAX_SNIPPET_CHARS,
        )
        assert len(snippet) <= 2500
        assert "PAGE_ONE" in snippet
        assert "PAGE_FOUR_SHOULD_NOT_APPEAR" not in snippet
        assert "PAGE_FIVE_SHOULD_NOT_APPEAR" not in snippet

    def test_filename_title_outweighs_incidental_copyright_page_keywords(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()

        stewart_name = "Stewart J., Clegg D., Watson S. Calculus. Early Transcendentals 9ed 2020.pdf"
        _create_pdf(
            vault / stewart_name,
            [
                "Cengage Learning. All rights reserved. Printed in the United States of America.",
                (
                    "Library of Congress Control Number: 2019940201. "
                    "Publisher catalog: Mathematics and Statistics Division. "
                    "Statistics and reference catalog information."
                ),
            ],
        )
        p_calc = classify_file_topic(vault, stewart_name)
        assert p_calc.topic_slug == "calculus"
        assert p_calc.source_stage == "deterministic"
        assert p_calc.confidence >= 0.65

        llm_book_name = "Hands-On_Large_Language_Models_-_Jay_Alammar.pdf"
        _create_pdf(
            vault / llm_book_name,
            [
                "O'Reilly Media, Inc. Copyright 2024. Printed in the United States of America.",
                "Covers Python tooling and practical workflows for modern AI practitioners.",
            ],
        )
        p_dl = classify_file_topic(vault, llm_book_name)
        assert p_dl.topic_slug == "deep-learning"
        assert p_dl.source_stage == "deterministic"
        assert p_dl.confidence >= 0.65


# ---------------------------------------------------------------------------
# 2. Smart Filename Normalization Tests
# ---------------------------------------------------------------------------


class TestSmartFilenameNormalizer:
    @pytest.mark.parametrize(
        ("raw_name", "expected"),
        [
            ("Python_Datascience (1).pdf", "python-datascience.pdf"),
            (
                "sql-for-data-scientists-1119669367_compress-Copy.pdf",
                "sql-for-data-scientists.pdf",
            ),
            (
                "sql-for-data-scientists-guide-9781119669367_compress-Copy (2).PDF",
                "sql-for-data-scientists-guide.pdf",
            ),
            ("quy hoạch dong.doc", "quy-hoach-dong.doc"),
            ("  Deep__Learning   Notes___copy  .MD ", "deep-learning-notes.md"),
            ("Lecture_04_a1b2c3d4e5f67890.pptx", "lecture-04.pptx"),
            ("C++.pdf", "cpp.pdf"),
            ("c++ (1).pdf", "cpp.pdf"),
            ("Intro_to_C++_Pointers.pdf", "intro-to-cpp-pointers.pdf"),
            ("C#.pdf", "csharp.pdf"),
            ("Effective C# (2).pdf", "effective-csharp.pdf"),
            ("Learn_C++_and_C#.pdf", "learn-cpp-and-csharp.pdf"),
            ("basic++notes.pdf", "basic-notes.pdf"),
        ],
    )
    def test_cleans_noisy_names_and_preserves_extension(self, raw_name: str, expected: str) -> None:
        assert propose_clean_filename(raw_name) == expected

    def test_enforces_max_filename_length_preserving_extension(self) -> None:
        raw = "very-long-academic-document-title-" + ("chapter-" * 20) + "notes.docx"
        cleaned = propose_clean_filename(raw, max_length=48)
        assert len(cleaned) <= 48
        assert cleaned.endswith(".docx")
        assert not cleaned.removesuffix(".docx").endswith("-")

    @pytest.mark.parametrize(
        "bad_name",
        [
            "../secret.pdf",
            "..\\secret.pdf",
            "sub/file.pdf",
            "sub\\file.pdf",
            "C:\\Windows\\notes.txt",
            "file\x00name.pdf",
            "",
            "   ",
            ".",
            "..",
            "CON.pdf",
            "con (1).pdf",
            "PRN.txt",
            "AUX.docx",
            "NUL.md",
            "COM1.pdf",
            "LPT9.doc",
        ],
    )
    def test_rejects_traversal_and_windows_reserved_names(self, bad_name: str) -> None:
        with pytest.raises(ValueError):
            propose_clean_filename(bad_name)

    @settings(max_examples=40)
    @given(
        stem=st.text(
            alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters=" _-()"),
            min_size=1,
            max_size=60,
        ),
        ext=st.sampled_from([".pdf", ".docx", ".pptx", ".doc", ".md", ".txt"]),
    )
    def test_property_normalized_filename_is_safe_and_preserves_ext(self, stem: str, ext: str) -> None:
        candidate = f"{stem}{ext}"
        try:
            cleaned = propose_clean_filename(candidate, max_length=64)
        except ValueError:
            # Reserved names or empty/dot stems are legitimately rejected.
            return
        assert cleaned.endswith(ext)
        assert len(cleaned) <= 64
        assert "/" not in cleaned
        assert "\\" not in cleaned
        assert ".." not in cleaned


# ---------------------------------------------------------------------------
# 3. Custom Non-Student Domain Taxonomy Test
# ---------------------------------------------------------------------------


class TestCustomDomainTaxonomy:
    def test_supports_non_student_domain_taxonomies(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()

        custom_taxonomy = {
            "finance": {"balance sheet": 3.0, "ebitda": 4.0, "cash flow": 3.0, "quarterly earnings": 3.0},
            "legal": {"indemnification": 4.0, "governing law": 3.0, "non-disclosure": 3.5, "arbitration": 3.0},
            "design": {"wireframe": 3.5, "typography": 3.0, "design system": 4.0, "figma": 3.5},
        }

        (vault / "doc_a.txt").write_text(
            "Q4 quarterly earnings review: EBITDA grew 14% with strong operating cash flow and balance sheet.",
            encoding="utf-8",
        )
        (vault / "doc_b.md").write_text(
            "Mutual Non-Disclosure Agreement: indemnification obligations, arbitration clause, and governing law.",
            encoding="utf-8",
        )
        (vault / "doc_c.md").write_text(
            "Product Design System guidelines covering Figma components, typography scale, and wireframe specs.",
            encoding="utf-8",
        )

        p_fin = classify_file_topic(vault, "doc_a.txt", taxonomy=custom_taxonomy)
        p_leg = classify_file_topic(vault, "doc_b.md", taxonomy=custom_taxonomy)
        p_des = classify_file_topic(vault, "doc_c.md", taxonomy=custom_taxonomy)

        assert p_fin.topic_slug == "finance"
        assert p_leg.topic_slug == "legal"
        assert p_des.topic_slug == "design"


# ---------------------------------------------------------------------------
# 4. Optional Local LLM Refinement & Fail-Closed Fallback
# ---------------------------------------------------------------------------


class TestLocalLLMRefinement:
    def test_refines_ambiguous_file_via_loopback_mock_server(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()
        (vault / "Scan_0042 (1).txt").write_text(
            "Meeting notes about room bookings, cafeteria lunch preferences, and weekend club schedule reminders.",
            encoding="utf-8",
        )

        det_proposal = classify_file_topic(vault, "Scan_0042 (1).txt")
        assert det_proposal.topic_slug == "general"
        assert det_proposal.confidence < 0.65

        llm_json = json.dumps(
            {
                "confidence": 0.91,
                "proposed_filename": "quantum-entanglement-notes.txt",
                "reason": "Mock local LLM refined topic slug and filename.",
                "topic_slug": "quantum-computing",
            }
        )

        with _MockLlamaServer(llm_json) as server:
            refined = classify_file_topic(
                vault,
                "Scan_0042 (1).txt",
                llm_url=server.base_url,
            )
            assert len(server.received_payloads) == 1
            payload = server.received_payloads[0]
            assert payload["cache_prompt"] is True
            assert "grammar" in payload and payload["grammar"]

        assert refined.topic_slug == "quantum-computing"
        assert refined.proposed_filename == "quantum-entanglement-notes.txt"
        assert refined.target_rel_path == "organized/quantum-computing/quantum-entanglement-notes.txt"
        assert refined.source_stage == "local_llm"
        assert refined.confidence == pytest.approx(0.91)

    def test_fails_closed_to_deterministic_proposal_when_llm_offline(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()
        (vault / "misc_note.txt").write_text("Unstructured personal memo with few topic clues.", encoding="utf-8")

        det = classify_file_topic(vault, "misc_note.txt")
        offline_url = f"http://127.0.0.1:{_unused_loopback_port()}"

        fallback = refine_with_local_llm(
            det,
            content_snippet="Unstructured personal memo.",
            llm_url=offline_url,
            timeout_seconds=1.0,
            force=True,
        )
        assert fallback.topic_slug == det.topic_slug
        assert fallback.proposed_filename == det.proposed_filename
        assert fallback.target_rel_path == det.target_rel_path
        assert fallback.source_stage == "fallback"

    @pytest.mark.parametrize(
        "bad_llm_output",
        [
            "not valid json at all {{{",
            json.dumps({"topic_slug": "physics"}),  # missing required fields
            json.dumps(
                {
                    "confidence": 0.95,
                    "proposed_filename": "../../escape.txt",
                    "reason": "Malicious traversal attempt.",
                    "topic_slug": "physics",
                }
            ),
            json.dumps(
                {
                    "confidence": 0.95,
                    "proposed_filename": "CON.txt",
                    "reason": "Reserved Windows device name.",
                    "topic_slug": "physics",
                }
            ),
        ],
    )
    def test_fails_closed_when_llm_returns_malformed_or_unsafe_json(
        self,
        tmp_path: Path,
        bad_llm_output: str,
    ) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()
        (vault / "draft.txt").write_text("General draft text without strong signals.", encoding="utf-8")
        det = classify_file_topic(vault, "draft.txt")

        with _MockLlamaServer(bad_llm_output) as server:
            fallback = refine_with_local_llm(
                det,
                content_snippet="General draft text.",
                llm_url=server.base_url,
                force=True,
            )

        assert fallback.topic_slug == det.topic_slug
        assert fallback.proposed_filename == det.proposed_filename
        assert fallback.target_rel_path == det.target_rel_path
        assert fallback.source_stage == "fallback"


# ---------------------------------------------------------------------------
# 5. Ring-1 Containment & Immutability Tests
# ---------------------------------------------------------------------------


class TestRing1ContainmentAndImmutability:
    @pytest.mark.parametrize(
        "remote_url",
        [
            "https://api.openai.com/v1",
            "http://192.168.1.50:8080",
            "http://example.com:8080",
            "ftp://127.0.0.1:8080",
        ],
    )
    def test_rejects_non_loopback_llm_url(self, tmp_path: Path, remote_url: str) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()
        (vault / "note.txt").write_text("Python numpy pandas script.", encoding="utf-8")
        det = classify_file_topic(vault, "note.txt")

        with pytest.raises(LoopbackOnlyError):
            refine_with_local_llm(det, content_snippet="Python", llm_url=remote_url, force=True)

        with pytest.raises(LoopbackOnlyError):
            classify_file_topic(vault, "note.txt", llm_url=remote_url)

    @pytest.mark.parametrize(
        "escape_path",
        [
            "../outside.txt",
            "..\\outside.txt",
            "C:\\Windows\\win.ini",
            "\\\\server\\share\\file.pdf",
        ],
    )
    def test_rejects_paths_outside_vault_jail(self, tmp_path: Path, escape_path: str) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()
        (tmp_path / "outside.txt").write_text("secret outside vault", encoding="utf-8")

        with pytest.raises(VaultJailViolation):
            extract_content_snippet(vault, escape_path)

        with pytest.raises(VaultJailViolation):
            classify_file_topic(vault, escape_path)

    def test_zero_vault_mutations_and_immutable_topic_proposal(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        vault.mkdir()
        _create_pdf(vault / "raw_notes (1).pdf", ["Python pandas numpy scikit-learn"])
        before = _snapshot_vault(vault)

        proposal = classify_file_topic(VaultJail(vault), "raw_notes (1).pdf")
        after = _snapshot_vault(vault)

        assert before == after
        assert isinstance(proposal, TopicProposal)

        # Immutable (frozen=True)
        with pytest.raises(ValidationError):
            proposal.topic_slug = "mutated"  # type: ignore[misc]

        # Extra fields forbidden (extra="forbid")
        with pytest.raises(ValidationError):
            TopicProposal.model_validate(
                {
                    **proposal.model_dump(),
                    "unexpected_field": "boom",
                }
            )


# ---------------------------------------------------------------------------
# 6. Fast-Path Zero-Open Classification & 5-Layer Batched LLM Refinement + Cache
# ---------------------------------------------------------------------------


class TestFastPathAndBatchedLLMRefinement:
    @pytest.mark.parametrize(
        ("rel_path", "expected_topic"),
        [
            ("inbox/DeepLearning_Goodfellow.pdf", "deep-learning"),
            ("inbox/computer vision fundamentals.pdf", "computer-vision"),
            ("inbox/Statistics_Workbook.pdf", "statistics"),
            ("inbox/Python_Cookbook.pdf", "python"),
            ("inbox/reinforcement_learning_sutton.pdf", "reinforcement-learning"),
            ("inbox/quy hoach dong nang cao.doc", "algorithms"),
            ("inbox/C++_Primer.pdf", "cpp"),
            ("inbox/SQL_Mastery.pdf", "sql"),
            ("inbox/MathML_Book.pdf", "machine-learning"),
            ("inbox/Algorithms_CLRS.pdf", "algorithms"),
            ("inbox/DeepLearning/chapter_01.pdf", "deep-learning"),
        ],
    )
    def test_fast_path_classifies_obvious_filenames_without_opening_content(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        rel_path: str,
        expected_topic: str,
    ) -> None:
        """Filename/folder fast-path MUST classify obvious study files without calling extract_content_snippet."""
        import scholardesk.topic_classifier as tc_mod

        vault = tmp_path / "vault"
        target = vault / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        # Intentionally invalid binary bytes to prove the file handle is NEVER opened or parsed!
        target.write_bytes(b"INVALID_CORRUPTED_BINARY_MUST_NOT_BE_OPENED")

        extract_calls = 0

        def _forbid_extract(*args: Any, **kwargs: Any) -> str:
            nonlocal extract_calls
            extract_calls += 1
            raise AssertionError("extract_content_snippet must not be called for fast-path filenames")

        monkeypatch.setattr(tc_mod, "extract_content_snippet", _forbid_extract)

        proposal = classify_file_topic(vault, rel_path)
        assert proposal.topic_slug == expected_topic
        assert proposal.confidence >= 0.75
        assert proposal.source_stage == "deterministic"
        assert extract_calls == 0

    def test_batched_llm_escalates_only_ambiguous_packs_batches_caches_and_falls_back(
        self,
        tmp_path: Path,
    ) -> None:
        """Escalation-only + <=15-file JSON batches + SQLite (rel_path, mtime_ns, size) cache + offline fallback."""
        import os

        from scholardesk.db import init_db
        from scholardesk.topic_classifier import MAX_LLM_BATCH_SIZE, classify_files_batch
        from scholardesk.vault import scan_directory_fast

        vault = tmp_path / "vault"
        inbox = vault / "inbox"
        inbox.mkdir(parents=True)
        db_path = init_db(tmp_path / "state" / "scholardesk.db")

        # 5 high-confidence fast-path files (MUST NOT be escalated to LLM)
        fast_files = [
            "DeepLearning_Notes.pdf",
            "Python_Handbook.pdf",
            "Statistics_Exam.pdf",
            "SQL_Queries.pdf",
            "Algorithms_Review.pdf",
        ]
        for fname in fast_files:
            (inbox / fname).write_bytes(b"FAST_PATH_NO_OPEN_NEEDED")

        # 18 genuinely ambiguous files (MUST be escalated and packed into 2 batches <= 15 files each)
        for i in range(18):
            (inbox / f"scan_doc_{i:02d}.txt").write_text(
                f"Untitled study note #{i} covering general review concepts and diagrams.",
                encoding="utf-8",
            )

        jail = VaultJail(vault)
        scan = scan_directory_fast(inbox, rel_prefix="inbox")
        assert len(scan.files) == 23

        # Dynamic mock llama-server returning compact {"0": "algorithms", ...} JSON map for each batch
        received_requests: list[dict[str, Any]] = []

        class _BatchMockHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req_json = json.loads(self.rfile.read(length).decode("utf-8"))
                received_requests.append(req_json)

                user_content = str(req_json["messages"][1]["content"])
                input_block = user_content.split("[INPUT]\n", 1)[1].split("\n\n[GOAL]", 1)[0]
                input_payload = json.loads(input_block)
                batch_files = input_payload["files"]
                assert 1 <= len(batch_files) <= MAX_LLM_BATCH_SIZE
                # Confirm snippet cap <= 150 chars
                for f_item in batch_files:
                    assert len(f_item["snippet"]) <= 150

                response_map = {str(f_item["id"]): "algorithms" for f_item in batch_files}
                body = json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(response_map, sort_keys=True),
                                    "role": "assistant",
                                }
                            }
                        ]
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        mock_srv = HTTPServer(("127.0.0.1", 0), _BatchMockHandler)
        mock_thread = threading.Thread(target=mock_srv.serve_forever, daemon=True)
        mock_thread.start()
        mock_url = f"http://{mock_srv.server_address[0]}:{mock_srv.server_address[1]}"
        try:
            # First run: escalates ONLY the 18 ambiguous files in 2 batches (12 + 6), 0 cache hits
            res1 = classify_files_batch(
                jail,
                scan.files,
                use_llm=True,
                llm_url=mock_url,
                db_path=db_path,
                llm_batch_size=12,
            )
            assert res1.llm_escalated_count == 18
            assert res1.llm_cached_hits == 0
            assert res1.llm_batches_total == 2
            assert res1.llm_batches_done == 2
            assert len(received_requests) == 2

            # Verify strict per-batch guardrails: temperature=0.0, max_tokens <= 256, GBNF grammar present
            for req_payload in received_requests:
                assert req_payload["temperature"] == 0.0
                assert req_payload["max_tokens"] <= 256
                assert req_payload["cache_prompt"] is True
                assert req_payload.get("grammar")

            # Fast-path files stayed deterministic and were NEVER sent to LLM
            by_rel = {item.entry.rel_path: item.proposal for item in res1.items}
            assert by_rel["inbox/DeepLearning_Notes.pdf"].source_stage == "deterministic"
            assert by_rel["inbox/DeepLearning_Notes.pdf"].topic_slug == "deep-learning"
            assert by_rel["inbox/scan_doc_00.txt"].source_stage == "local_llm"
            assert by_rel["inbox/scan_doc_00.txt"].topic_slug == "algorithms"

            # Second run with identical (rel_path, mtime_ns, size): 18/18 cache hits, ZERO LLM HTTP calls!
            res2 = classify_files_batch(
                jail,
                scan.files,
                use_llm=True,
                llm_url=mock_url,
                db_path=db_path,
                llm_batch_size=12,
            )
            assert res2.llm_escalated_count == 18
            assert res2.llm_cached_hits == 18
            assert res2.llm_batches_total == 0
            assert len(received_requests) == 2  # No additional LLM calls!

            # Modify 1 ambiguous file's mtime -> cache miss for ONLY that 1 file!
            touched = inbox / "scan_doc_00.txt"
            st = touched.stat()
            os.utime(touched, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
            scan_after_touch = scan_directory_fast(inbox, rel_prefix="inbox")
            res3 = classify_files_batch(
                jail,
                scan_after_touch.files,
                use_llm=True,
                llm_url=mock_url,
                db_path=db_path,
                llm_batch_size=12,
            )
            assert res3.llm_escalated_count == 18
            assert res3.llm_cached_hits == 17
            assert res3.llm_batches_total == 1
            assert len(received_requests) == 3
        finally:
            mock_srv.shutdown()
            mock_srv.server_close()
            mock_thread.join(timeout=2.0)

        # Offline llama-server -> graceful non-fatal heuristic fallback (never raises!)
        offline_url = f"http://127.0.0.1:{_unused_loopback_port()}"
        res_offline = classify_files_batch(
            jail,
            scan.files,
            use_llm=True,
            llm_url=offline_url,
            db_path=None,  # bypass cache to force live LLM call attempt
            llm_timeout_seconds=1.5,
        )
        assert res_offline.llm_escalated_count == 18
        assert len(res_offline.items) == 23
        assert len(res_offline.warnings) >= 1
        by_rel_off = {item.entry.rel_path: item.proposal for item in res_offline.items}
        assert by_rel_off["inbox/scan_doc_00.txt"].source_stage == "fallback"
        assert by_rel_off["inbox/scan_doc_00.txt"].topic_slug == "general"


# ---------------------------------------------------------------------------
# 7. Universal ~200-Topic Global University Taxonomy, Benchmark, Top-K GBNF & Cache Versioning
# ---------------------------------------------------------------------------


class TestUniversalUniversityTaxonomy:
    def test_taxonomy_integrity_domain_coverage_and_no_course_code_regexes(self) -> None:
        import re

        import scholardesk.topic_classifier as tc_mod
        import scholardesk.topic_taxonomy as tax_mod
        from scholardesk.topic_taxonomy import (
            ACADEMIC_DOMAINS,
            CORE_ORIGINAL_SLUGS,
            TAXONOMY_VERSION,
            UNIVERSAL_TOPIC_DEFINITIONS,
            UNIVERSAL_TOPIC_TAXONOMY,
        )

        slug_re = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
        slugs = [d.slug for d in UNIVERSAL_TOPIC_DEFINITIONS]
        assert 195 <= len(slugs) <= 210, f"Expected 195-210 topics, got {len(slugs)}"
        assert len(slugs) == len(set(slugs)), "Duplicate topic slugs detected!"
        assert "general" not in set(slugs)
        assert CORE_ORIGINAL_SLUGS.issubset(set(slugs))
        assert set(UNIVERSAL_TOPIC_TAXONOMY.keys()) == set(slugs) | {"general"}
        assert TAXONOMY_VERSION == "v3-200-smart"

        domain_ids = {d[0] for d in ACADEMIC_DOMAINS}
        assert len(domain_ids) == 13
        covered_domains = {d.domain for d in UNIVERSAL_TOPIC_DEFINITIONS}
        assert covered_domains == domain_ids

        for entry in UNIVERSAL_TOPIC_DEFINITIONS:
            assert slug_re.fullmatch(entry.slug), f"Invalid slug format: {entry.slug}"
            assert entry.label_en.strip()
            assert entry.label_vi.strip()
            assert len(entry.keywords) >= 5, f"Too few keywords for {entry.slug}"

        # Verify ZERO university-specific course-code regexes or hardcoded school codes
        tax_src = Path(tax_mod.__file__).read_text(encoding="utf-8")
        cls_src = Path(tc_mod.__file__).read_text(encoding="utf-8")
        for forbidden in ("CEA201", "JPD113", "MAI391", "CSI104", "PRF192", "CSD201"):
            assert forbidden not in tax_src
            assert forbidden not in cls_src

    @pytest.mark.parametrize(
        ("rel_path", "expected_slugs"),
        [
            ("inbox/ch01-coa11e.pptx", {"computer-architecture"}),
            ("inbox/kanji1.pdf", {"japanese"}),
            ("inbox/123Kanji.pdf", {"japanese"}),
            ("inbox/genai-with-langchain.pdf", {"generative-ai"}),
            ("inbox/assignment2-maxheap.docx", {"data-structures", "algorithms"}),
            (
                "inbox/bo-tai-lieu-qua-tang-da-de-dashboard.pdf",
                {"business-intelligence", "data-analytics"},
            ),
            ("inbox/organic_chemistry_notes.pdf", {"organic-chemistry"}),
            ("inbox/macroeconomics_ch3.pptx", {"macroeconomics"}),
            ("inbox/constitutional_law_cases.docx", {"constitutional-law"}),
        ],
    )
    def test_cross_discipline_real_world_filenames_fast_path(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        rel_path: str,
        expected_slugs: set[str],
    ) -> None:
        import scholardesk.topic_classifier as tc_mod

        vault = tmp_path / "vault"
        target = vault / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"FAST_PATH_ZERO_OPEN_SENTINEL")

        def _forbid_extract(*args: Any, **kwargs: Any) -> str:
            raise AssertionError(f"Fast-path should not open file content for {rel_path}")

        monkeypatch.setattr(tc_mod, "extract_content_snippet", _forbid_extract)

        proposal = classify_file_topic(vault, rel_path)
        assert proposal.topic_slug in expected_slugs, (
            f"For {rel_path}: got '{proposal.topic_slug}' (conf={proposal.confidence}, "
            f"reason={proposal.reason}), expected one of {expected_slugs}"
        )
        assert proposal.confidence >= 0.75
        assert proposal.source_stage == "deterministic"

    def test_fast_path_1000_filenames_benchmark_under_100ms(self) -> None:
        import time

        from scholardesk.topic_classifier import (
            _score_taxonomy,
            get_default_taxonomy_index,
        )

        compiled = get_default_taxonomy_index()
        sample_names = [
            "ch01-coa11e",
            "kanji1",
            "genai-with-langchain",
            "assignment2-maxheap",
            "bo-tai-lieu-qua-tang-da-de-dashboard",
            "organic_chemistry_notes",
            "macroeconomics_ch3",
            "constitutional_law_cases",
            "DeepLearning_Goodfellow",
            "Statistics_Workbook",
            "Python_Cookbook",
            "reinforcement_learning_sutton",
            "quy_hoach_dong_nang_cao",
            "thermodynamics_heat_transfer",
            "cardiology_ecg_review",
            "corporate_finance_valuation",
            "cognitive_psychology_memory",
            "world_history_modern_era",
            "architecture_urban_planning",
            "scan_0099_untitled",
        ]
        filenames_1000 = [f"{sample_names[i % len(sample_names)]}_{i}" for i in range(1000)]

        # Warm-up 1 call so caches/JIT/page faults don't skew timing
        _score_taxonomy(content_snippet="", filename_stem=filenames_1000[0], taxonomy=compiled)

        t0 = time.perf_counter()
        matched_non_general = 0
        for stem in filenames_1000:
            slug, _conf, _terms = _score_taxonomy(
                content_snippet="",
                filename_stem=stem,
                taxonomy=compiled,
                parent_folders=("inbox",),
            )
            if slug != "general":
                matched_non_general += 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert matched_non_general >= 900
        assert elapsed_ms < 100.0, f"1,000-file Fast-Path benchmark took {elapsed_ms:.2f}ms (budget < 100ms)"

    def test_top_k_shortlisted_dynamic_gbnf_and_cache_version_invalidation(self, tmp_path: Path) -> None:
        from scholardesk.db import (
            connect_rw,
            ensure_llm_topic_cache_table,
            get_llm_topic_cache_entries,
            init_db,
        )
        from scholardesk.topic_classifier import (
            DEFAULT_LLM_SHORTLIST_MAX,
            DEFAULT_LLM_SHORTLIST_MIN,
            BatchClassifiedItem,
            build_batch_candidate_shortlist,
            build_dynamic_batch_gbnf,
            classify_files_batch,
            get_default_taxonomy_index,
        )
        from scholardesk.vault import ScannedFileEntry, scan_directory_fast

        compiled = get_default_taxonomy_index()
        sample_items = [
            BatchClassifiedItem(
                entry=ScannedFileEntry(
                    rel_path="inbox/lecture_01.pdf",
                    abs_path=tmp_path / "lecture_01.pdf",
                    size_bytes=120,
                    mtime_ns=1,
                ),
                proposal=TopicProposal(
                    source_rel_path="inbox/lecture_01.pdf",
                    topic_slug="general",
                    proposed_filename="lecture-01.pdf",
                    target_rel_path="general/lecture-01.pdf",
                    confidence=0.4,
                    reason="weak match",
                    source_stage="deterministic",
                ),
                snippet="Notes on neural network optimization and gradient descent.",
            ),
            BatchClassifiedItem(
                entry=ScannedFileEntry(
                    rel_path="inbox/case_02.docx",
                    abs_path=tmp_path / "case_02.docx",
                    size_bytes=120,
                    mtime_ns=2,
                ),
                proposal=TopicProposal(
                    source_rel_path="inbox/case_02.docx",
                    topic_slug="general",
                    proposed_filename="case-02.docx",
                    target_rel_path="general/case-02.docx",
                    confidence=0.4,
                    reason="weak match",
                    source_stage="deterministic",
                ),
                snippet="Constitutional court ruling on separation of powers.",
            ),
        ]
        shortlist = build_batch_candidate_shortlist(
            sample_items,
            compiled_index=compiled,
        )
        assert "general" in shortlist
        non_general = [s for s in shortlist if s != "general"]
        assert DEFAULT_LLM_SHORTLIST_MIN <= len(non_general) <= DEFAULT_LLM_SHORTLIST_MAX
        assert len(shortlist) < 30  # Never dumps all 206 topics!

        gbnf = build_dynamic_batch_gbnf(shortlist)
        assert "root ::=" in gbnf
        assert 'topic ::= ' in gbnf
        assert r'"\"general\""' in gbnf
        # Verify single-line rule format compatible with llama.cpp GBNF parser
        for line in gbnf.strip().splitlines():
            assert "::=" in line

        # Verify cache version invalidation: stale v1 (unversioned) 'general' row MUST NOT shadow v2-200!
        vault = tmp_path / "vault"
        inbox = vault / "inbox"
        inbox.mkdir(parents=True)
        ambiguous_file = inbox / "mystery_scan_99.txt"
        ambiguous_file.write_text("Miscellaneous untitled class notes without clear keywords.", encoding="utf-8")
        st = ambiguous_file.stat()

        db_path = init_db(tmp_path / "state" / "scholardesk.db")
        conn = connect_rw(db_path)
        try:
            ensure_llm_topic_cache_table(conn)
            # Insert legacy v1 unversioned rel_path row ('inbox/mystery_scan_99.txt') -> 'general'
            conn.execute(
                """
                INSERT INTO llm_topic_cache (rel_path, mtime_ns, file_size_bytes, topic_slug, confidence, reason)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                ("inbox/mystery_scan_99.txt", int(st.st_mtime_ns), int(st.st_size), "general", 0.5, "stale v1"),
            )
            conn.commit()
        finally:
            conn.close()

        # Under v2-200 namespace, the stale v1 entry MUST be a cache miss!
        hits_v2 = get_llm_topic_cache_entries(
            db_path,
            [("inbox/mystery_scan_99.txt", int(st.st_mtime_ns), int(st.st_size))],
        )
        assert hits_v2 == {}

        # And a live batched LLM run with mock server populates v2-200 cache and sends ONLY shortlisted topics
        received_allowed_counts: list[int] = []

        class _ShortlistMockHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req_json = json.loads(self.rfile.read(length).decode("utf-8"))
                user_content = str(req_json["messages"][1]["content"])
                input_block = user_content.split("[INPUT]\n", 1)[1].split("\n\n[GOAL]", 1)[0]
                input_payload = json.loads(input_block)
                allowed_topics = input_payload["allowed_topics"]
                received_allowed_counts.append(len(allowed_topics))
                assert len(allowed_topics) <= DEFAULT_LLM_SHORTLIST_MAX + 1
                assert "general" in allowed_topics
                assert req_json.get("grammar")

                chosen = next((t for t in allowed_topics if t != "general"), "general")
                response_map = {str(f_item["id"]): chosen for f_item in input_payload["files"]}
                body = json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(response_map, sort_keys=True),
                                    "role": "assistant",
                                }
                            }
                        ]
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        mock_srv = HTTPServer(("127.0.0.1", 0), _ShortlistMockHandler)
        mock_thread = threading.Thread(target=mock_srv.serve_forever, daemon=True)
        mock_thread.start()
        mock_url = f"http://{mock_srv.server_address[0]}:{mock_srv.server_address[1]}"
        try:
            scan = scan_directory_fast(inbox, rel_prefix="inbox")
            res1 = classify_files_batch(
                VaultJail(vault),
                scan.files,
                use_llm=True,
                llm_url=mock_url,
                db_path=db_path,
            )
            assert res1.llm_escalated_count == 1
            assert res1.llm_cached_hits == 0
            assert len(received_allowed_counts) == 1
            assert received_allowed_counts[0] <= 26

            # Repeat run hits v2-200 cache immediately with 0 LLM calls
            res2 = classify_files_batch(
                VaultJail(vault),
                scan.files,
                use_llm=True,
                llm_url=mock_url,
                db_path=db_path,
            )
            assert res2.llm_cached_hits == 1
            assert len(received_allowed_counts) == 1
        finally:
            mock_srv.shutdown()
            mock_srv.server_close()
            mock_thread.join(timeout=2.0)

    def test_get_taxonomy_endpoint_and_lazy_folder_creation_on_dry_run(self, tmp_path: Path) -> None:
        import urllib.request

        from scholardesk.local_api import create_local_api_server

        vault = tmp_path / "vault"
        inbox = vault / "inbox"
        inbox.mkdir(parents=True)
        (inbox / "organic_chemistry_notes.pdf").write_bytes(b"FAST_PATH_NO_OPEN")
        (inbox / "macroeconomics_ch3.pptx").write_bytes(b"FAST_PATH_NO_OPEN")
        (inbox / "kanji1.pdf").write_bytes(b"FAST_PATH_NO_OPEN")

        pre_dirs = sorted(p.name for p in vault.iterdir() if p.is_dir())
        assert pre_dirs == ["inbox"]

        server = create_local_api_server(
            vault_root=vault,
            db_path=tmp_path / "state" / "scholardesk.db",
            lancedb_dir=tmp_path / "state" / "lancedb",
            host="127.0.0.1",
            port=0,
            inbox_dir=inbox,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"{server.base_url}/taxonomy", timeout=5.0) as resp:
                assert resp.status == 200
                tax_data = json.loads(resp.read().decode("utf-8"))
            assert tax_data["ok"] is True
            assert tax_data["version"] == "v3-200-smart"
            assert 195 <= tax_data["total_topics"] <= 210
            assert len(tax_data["domains"]) == 13

            req_body = json.dumps(
                {"mode": "topic", "scope": "inbox", "use_llm": False, "async_mode": False}
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{server.base_url}/triage/preview",
                data=req_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req, timeout=10.0) as resp:
                assert resp.status == 200
                preview_data = json.loads(resp.read().decode("utf-8"))

            proposals = preview_data["proposals"]
            assert len(proposals) == 3
            slug_map = {Path(p["src_rel_path"]).name: p for p in proposals}
            assert slug_map["organic_chemistry_notes.pdf"]["topic_slug"] == "organic-chemistry"
            assert slug_map["organic_chemistry_notes.pdf"]["topic_label_vi"] == "Hóa học hữu cơ"
            assert slug_map["macroeconomics_ch3.pptx"]["topic_slug"] == "macroeconomics"
            assert slug_map["kanji1.pdf"]["topic_slug"] == "japanese"

            # Lazy folder creation invariant: ZERO topic directories created during Dry-Run!
            post_dirs = sorted(p.name for p in vault.iterdir() if p.is_dir())
            assert post_dirs == ["inbox"]
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
