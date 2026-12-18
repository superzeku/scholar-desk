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
        assert p_py.target_rel_path == "python/doc1.pdf"
        assert p_py.source_stage == "deterministic"
        assert p_py.confidence >= 0.65

        p_cpp = classify_file_topic(vault, "slide_week2.pptx")
        assert p_cpp.topic_slug == "cpp"
        assert p_cpp.target_rel_path == "cpp/slide-week2.pptx"
        assert p_cpp.source_stage == "deterministic"

        p_ml = classify_file_topic(vault, "bai_tap.docx")
        assert p_ml.topic_slug == "machine-learning"
        assert p_ml.target_rel_path == "machine-learning/bai-tap.docx"
        assert p_ml.source_stage == "deterministic"

        p_algo = classify_file_topic(vault, "quy hoạch dong.doc")
        assert p_algo.topic_slug == "algorithms"
        assert p_algo.proposed_filename == "quy-hoach-dong.doc"
        assert p_algo.target_rel_path == "algorithms/quy-hoach-dong.doc"
        assert p_algo.source_stage == "deterministic"

        p_sql = classify_file_topic(vault, "notes_final.md")
        assert p_sql.topic_slug == "sql"
        assert p_sql.target_rel_path == "sql/notes-final.md"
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
            "Notes on superconducting qubits, quantum entanglement gates, and Bloch sphere rotations.",
            encoding="utf-8",
        )

        det_proposal = classify_file_topic(vault, "Scan_0042 (1).txt")
        assert det_proposal.topic_slug == "general"
        assert det_proposal.confidence < 0.65

        llm_json = json.dumps(
            {
                "confidence": 0.91,
                "proposed_filename": "quantum-entanglement-notes.txt",
                "reason": "Content discusses superconducting qubits and Bloch sphere gates.",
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
        assert refined.target_rel_path == "quantum-computing/quantum-entanglement-notes.txt"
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
