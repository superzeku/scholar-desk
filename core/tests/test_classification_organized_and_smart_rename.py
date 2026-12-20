"""Phase 0 TDD Red->Green regression tests for:
1. Topic classification accuracy & polysemous disambiguation (calculus vs finance, COA vs CV, Python vs Java, ML/DL/CV)
2. Clean nested Vault layout under `organized/<topic-slug>/<filename>` passing Lean 4 FileSafetyKernel
3. Content/title-aware smart file renaming (heuristic title extraction + unified batched LLM topic+title refinement)
4. `tax:v3-200-smart::` SQLite cache namespace storing both topic and suggested title + offline fallback
"""

from __future__ import annotations

import json
import socket
import threading
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import pymupdf

from scholardesk.db import (
    connect_ro,
    get_llm_topic_cache_entries,
    init_db,
)
from scholardesk.file_ops import FileOpsEngine
from scholardesk.ingestion import infer_subject_from_rel_path
from scholardesk.local_api import create_local_api_server
from scholardesk.topic_classifier import (
    classify_file_topic,
    classify_files_batch,
)
from scholardesk.topic_taxonomy import TAXONOMY_VERSION
from scholardesk.vault import VaultJail, compute_sha256, scan_directory_fast


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _create_pdf(path: Path, pages: list[str], *, title_meta: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    try:
        if title_meta:
            doc.set_metadata({"title": title_meta})
        for text in pages:
            page = doc.new_page()
            page.insert_textbox(pymupdf.Rect(50, 50, 540, 760), text)
        doc.save(str(path))
    finally:
        doc.close()


def _create_pptx(path: Path, slides: list[list[str]]) -> None:
    """Create a minimal valid OOXML .pptx archive with Slide 1..N text paragraphs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="xml" ContentType="application/xml"/>'
            "</Types>",
        )
        for idx, paragraphs in enumerate(slides, start=1):
            p_xml = "".join(
                f'<a:p><a:r><a:t>{xml_escape(line)}</a:t></a:r></a:p>'
                for line in paragraphs
            )
            slide_xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                f"<p:cSld><p:spTree><p:sp><p:txBody>{p_xml}</p:txBody></p:sp></p:spTree></p:cSld>"
                "</p:sld>"
            )
            zf.writestr(f"ppt/slides/slide{idx}.xml", slide_xml)


def _http_json(url: str, *, method: str = "GET", payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=15.0) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


class TestDisambiguationAndAccuracyRegressions:
    def test_derivatives_disambiguates_calculus_vs_finance(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        _create_pdf(
            vault / "inbox" / "chap-2-derivatives.pdf",
            [
                "Chapter 2: Derivatives\n"
                "The derivative of a function f(x) is defined as the limit of the difference quotient.\n"
                "Chain rule, product rule, differentiation, tangent lines, and implicit differentiation."
            ],
        )
        _create_pdf(
            vault / "inbox" / "chap-2-derivatives-finance.pdf",
            [
                "Chapter 2: Financial Derivatives\n"
                "Call options, put options, futures contracts, interest rate swaps, and Black-Scholes pricing "
                "for portfolio hedging and arbitrage."
            ],
        )
        # Also verify legacy misclassified path does not trap calculus in investments-portfolio!
        _create_pdf(
            vault / "investments-portfolio" / "chap-2-derivatives.pdf",
            [
                "Chapter 2: Derivatives\n"
                "Computing limits, differentiation rules, chain rule, and rates of change for f'(x)."
            ],
        )

        p_calc = classify_file_topic(vault, "inbox/chap-2-derivatives.pdf")
        assert p_calc.topic_slug == "calculus"
        assert p_calc.target_rel_path.startswith("organized/calculus/")

        p_fin = classify_file_topic(vault, "inbox/chap-2-derivatives-finance.pdf")
        assert p_fin.topic_slug == "investments-portfolio"
        assert p_fin.target_rel_path.startswith("organized/investments-portfolio/")

        p_legacy = classify_file_topic(vault, "investments-portfolio/chap-2-derivatives.pdf")
        assert p_legacy.topic_slug == "calculus"
        assert p_legacy.target_rel_path.startswith("organized/calculus/")

    def test_coa_pptx_classifies_as_computer_architecture_and_smart_renames(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        _create_pptx(
            vault / "inbox" / "ch15-coa11e.pptx",
            [
                [
                    "Computer Organization and Architecture",
                    "Chapter 15: Assembly Language and Related Topics",
                    "William Stallings 11th Edition",
                ],
                [
                    "Assembly language mnemonics, registers, opcodes, addressing modes, "
                    "and instruction set architecture."
                ],
            ],
        )
        # Legacy folder inside computer-vision must NOT trap it in computer-vision!
        _create_pptx(
            vault / "computer-vision" / "ch15-coa11e.pptx",
            [
                [
                    "Computer Organization and Architecture",
                    "Chapter 15: Assembly Language and Related Topics",
                ],
                [
                    "Instruction set, registers, CPU pipeline, and assembly language directives."
                ],
            ],
        )

        p_inbox = classify_file_topic(vault, "inbox/ch15-coa11e.pptx", rename=True)
        assert p_inbox.topic_slug == "computer-architecture"
        assert "assembly-language" in p_inbox.proposed_filename
        assert p_inbox.proposed_filename.endswith(".pptx")
        assert p_inbox.target_rel_path == f"organized/computer-architecture/{p_inbox.proposed_filename}"

        p_legacy = classify_file_topic(vault, "computer-vision/ch15-coa11e.pptx", rename=True)
        assert p_legacy.topic_slug == "computer-architecture"
        assert "assembly-language" in p_legacy.proposed_filename
        assert p_legacy.target_rel_path.startswith("organized/computer-architecture/")

    def test_python_oop_files_classify_as_python_never_java(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        (vault / "inbox").mkdir(parents=True, exist_ok=True)
        (vault / "inbox" / "oop.py").write_text(
            "class Animal:\n"
            "    def __init__(self, name):\n"
            "        self.name = name\n"
            "    def speak(self):\n"
            "        return self.name\n",
            encoding="utf-8",
        )
        (vault / "java").mkdir(parents=True, exist_ok=True)
        (vault / "java" / "oop.py").write_text(
            "class Shape:\n"
            "    def area(self):\n"
            "        raise NotImplementedError\n",
            encoding="utf-8",
        )
        _create_pptx(
            vault / "java" / "pythonlearn-11-object-oriented-programming.pptx",
            [
                [
                    "Python for Everybody",
                    "Chapter 11: Object-Oriented Programming in Python",
                ],
                ["Classes, objects, __init__ constructor, inheritance, and polymorphism in Python 3."],
            ],
        )

        p_oop = classify_file_topic(vault, "inbox/oop.py")
        assert p_oop.topic_slug == "python"
        assert p_oop.target_rel_path.startswith("organized/python/")

        p_oop_legacy = classify_file_topic(vault, "java/oop.py")
        assert p_oop_legacy.topic_slug == "python"
        assert p_oop_legacy.target_rel_path.startswith("organized/python/")

        p_py_pptx = classify_file_topic(vault, "java/pythonlearn-11-object-oriented-programming.pptx")
        assert p_py_pptx.topic_slug == "python"
        assert p_py_pptx.target_rel_path.startswith("organized/python/")

    def test_ml_dl_and_cv_disambiguation(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        _create_pptx(
            vault / "computer-vision" / "3-1-introduction-to-ml-strategy.pptx",
            [
                ["Introduction to ML Strategy", "Orthogonalization, Train/Dev/Test Sets, Bias and Variance"],
                ["Error analysis and machine learning strategy for improving supervised models."],
            ],
        )
        _create_pdf(
            vault / "computer-vision" / "2-ann-chapter3-4.pdf",
            [
                "Artificial Neural Networks (ANN) - Chapters 3 & 4\n"
                "Multilayer perceptron, activation functions, backpropagation, and gradient descent."
            ],
        )
        _create_pdf(
            vault / "computer-vision" / "4-optimizers-ai-vn.pdf",
            [
                "Deep Learning Optimizers\n"
                "SGD with Momentum, RMSProp, Adam optimizer, learning rate decay for training deep neural networks."
            ],
        )
        _create_pptx(
            vault / "inbox" / "4-3-object-detection.pptx",
            [
                ["Object Detection", "YOLO, Bounding Boxes, Non-Max Suppression, Anchor Boxes"],
                ["Computer vision object detection pipelines and IoU evaluation."],
            ],
        )

        p_ml = classify_file_topic(vault, "computer-vision/3-1-introduction-to-ml-strategy.pptx")
        assert p_ml.topic_slug == "machine-learning"
        assert p_ml.target_rel_path.startswith("organized/machine-learning/")

        p_ann = classify_file_topic(vault, "computer-vision/2-ann-chapter3-4.pdf")
        assert p_ann.topic_slug == "deep-learning"
        assert p_ann.target_rel_path.startswith("organized/deep-learning/")

        p_opt = classify_file_topic(vault, "computer-vision/4-optimizers-ai-vn.pdf")
        assert p_opt.topic_slug == "deep-learning"
        assert p_opt.target_rel_path.startswith("organized/deep-learning/")

        p_cv = classify_file_topic(vault, "inbox/4-3-object-detection.pptx")
        assert p_cv.topic_slug == "computer-vision"
        assert p_cv.target_rel_path.startswith("organized/computer-vision/")


class TestOrganizedNestedVaultLayoutAndLean4:
    def test_infer_subject_handles_organized_nested_and_legacy_folders(self) -> None:
        assert infer_subject_from_rel_path("organized/computer-architecture/ch15.pptx") == "computer-architecture"
        assert infer_subject_from_rel_path("organized/calculus/chap-2-derivatives.pdf") == "calculus"
        assert infer_subject_from_rel_path("organized/standalone.pdf") == "general"
        # Backward compatibility with legacy top-level topic/course folders
        assert infer_subject_from_rel_path("CS101/lectures/lec01.pdf") == "CS101"
        assert infer_subject_from_rel_path("python/notes.md") == "python"
        assert infer_subject_from_rel_path("inbox/doc.pdf") == "general"

    def test_dry_run_and_commit_target_organized_dir_and_pass_lean4(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        inbox = vault / "inbox"
        inbox.mkdir(parents=True)
        db_path = init_db(tmp_path / "state" / "scholardesk.db")

        sample = inbox / "ch15-coa11e.pptx"
        _create_pptx(
            sample,
            [
                [
                    "Computer Organization and Architecture",
                    "Chapter 15: Assembly Language and Related Topics",
                ]
            ],
        )

        # Dry-run API must propose `organized/computer-architecture/...`, pass Lean 4 ALLOW,
        # and create ZERO folders on disk.
        server = create_local_api_server(
            vault_root=vault,
            db_path=db_path,
            lancedb_dir=tmp_path / "state" / "lancedb",
            host="127.0.0.1",
            port=0,
            inbox_dir=inbox,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            status, data = _http_json(
                f"{server.base_url}/triage/preview",
                method="POST",
                payload={
                    "mode": "topic",
                    "scope": "inbox",
                    "rename": True,
                    "use_llm": False,
                    "async_mode": False,
                },
            )
            assert status == 200
            assert len(data["proposals"]) == 1
            prop = data["proposals"][0]
            assert prop["topic_slug"] == "computer-architecture"
            assert prop["dst_rel_path"].startswith("organized/computer-architecture/")
            assert "assembly-language" in prop["proposed_filename"]
            assert prop["preview"]["lean_verdict"] == "ALLOW"
            assert sorted(p.name for p in vault.iterdir() if p.is_dir()) == ["inbox"]

            # Commit through FileOpsEngine (Ring-4 + Lean 4 FileSafetyKernel)
            engine = FileOpsEngine(vault_root=vault, db_path=db_path)
            sha = compute_sha256(sample)
            token = engine.approval_store.issue(
                file_sha256=sha,
                src_rel_path=prop["src_rel_path"],
                dst_rel_path=prop["dst_rel_path"],
                op_type="move",
            )
            res = engine.execute_verified_move(
                {
                    "approval_token": token,
                    "dst_rel_path": prop["dst_rel_path"],
                    "file_sha256": sha,
                    "human_approved": True,
                    "op_type": "move",
                    "src_rel_path": prop["src_rel_path"],
                }
            )
            assert res.status == "COMMITTED"
            assert (vault / prop["dst_rel_path"]).is_file()
            assert sorted(p.name for p in vault.iterdir() if p.is_dir()) == ["inbox", "organized"]
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)


class TestUnifiedBatchedLLMTopicAndTitleRefinement:
    def test_batched_llm_returns_topic_and_title_caches_v3_and_falls_back_offline(
        self,
        tmp_path: Path,
    ) -> None:
        assert TAXONOMY_VERSION == "v3-200-smart"

        vault = tmp_path / "vault"
        inbox = vault / "inbox"
        inbox.mkdir(parents=True)
        db_path = init_db(tmp_path / "state" / "scholardesk.db")

        ambig = inbox / "lecture_08_scan.pdf"
        _create_pdf(
            ambig,
            ["Lecture 8\nOverview of register transfer timing and control unit micro-operations."],
        )
        jail = VaultJail(vault)
        scan = scan_directory_fast(inbox, rel_prefix="inbox")

        received_payloads: list[dict[str, Any]] = []

        class _SmartBatchHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req_json = json.loads(self.rfile.read(length).decode("utf-8"))
                received_payloads.append(req_json)
                user_content = str(req_json["messages"][1]["content"])
                input_block = user_content.split("[INPUT]\n", 1)[1].split("\n\n[GOAL]", 1)[0]
                input_payload = json.loads(input_block)
                allowed = input_payload["allowed_topics"]
                chosen_topic = (
                    "computer-architecture"
                    if "computer-architecture" in allowed
                    else next((t for t in allowed if t != "general"), "general")
                )
                response_obj = {
                    str(f_item["id"]): {
                        "topic": chosen_topic,
                        "title": "lecture-08-control-unit-micro-operations",
                    }
                    for f_item in input_payload["files"]
                }
                body = json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(response_obj, sort_keys=True),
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

        mock_srv = HTTPServer(("127.0.0.1", 0), _SmartBatchHandler)
        mock_thread = threading.Thread(target=mock_srv.serve_forever, daemon=True)
        mock_thread.start()
        mock_url = f"http://{mock_srv.server_address[0]}:{mock_srv.server_address[1]}"
        try:
            res1 = classify_files_batch(
                jail,
                scan.files,
                use_llm=True,
                rename=True,
                llm_url=mock_url,
                db_path=db_path,
            )
            assert len(received_payloads) == 1
            assert received_payloads[0]["temperature"] == 0.0
            assert received_payloads[0]["max_tokens"] <= 512
            assert received_payloads[0].get("grammar")

            prop1 = res1.items[0].proposal
            assert prop1.source_stage == "local_llm"
            assert prop1.proposed_filename == "lecture-08-control-unit-micro-operations.pdf"
            assert prop1.target_rel_path == f"organized/{prop1.topic_slug}/lecture-08-control-unit-micro-operations.pdf"

            # Verify SQLite cache stored under tax:v3-200-smart:: with suggested title
            conn = connect_ro(db_path)
            try:
                rows = conn.execute("SELECT rel_path, topic_slug FROM llm_topic_cache").fetchall()
            finally:
                conn.close()
            assert any(str(r["rel_path"]).startswith("tax:v3-200-smart::") for r in rows)

            st = ambig.stat()
            cached = get_llm_topic_cache_entries(
                db_path,
                [("inbox/lecture_08_scan.pdf", int(st.st_mtime_ns), int(st.st_size))],
            )
            assert len(cached) == 1

            # Second run must hit cache with 0 LLM calls and preserve smart title!
            res2 = classify_files_batch(
                jail,
                scan.files,
                use_llm=True,
                rename=True,
                llm_url=mock_url,
                db_path=db_path,
            )
            assert res2.llm_cached_hits == 1
            assert len(received_payloads) == 1
            assert res2.items[0].proposal.proposed_filename == "lecture-08-control-unit-micro-operations.pdf"
        finally:
            mock_srv.shutdown()
            mock_srv.server_close()
            mock_thread.join(timeout=2.0)

        # Offline fallback must not raise
        offline_url = f"http://127.0.0.1:{_unused_loopback_port()}"
        res_off = classify_files_batch(
            jail,
            scan.files,
            use_llm=True,
            rename=True,
            llm_url=offline_url,
            db_path=None,
            llm_timeout_seconds=1.5,
        )
        assert len(res_off.items) == 1
        assert res_off.items[0].proposal.source_stage == "fallback"
        assert res_off.items[0].proposal.target_rel_path.startswith("organized/")


class TestRealDataSmartTitleRegressions:
    """RED->GREEN regression tests for real StudyVault PPTX/PDF/Python/DOCX title extraction quirks."""

    def test_pptx_two_shape_chapter_subtitle_beats_book_title(self, tmp_path: Path) -> None:
        """Stallings/textbook Slide 1: separate 'Chapter N' + chapter subtitle beats repeating book title."""
        vault = tmp_path / "vault"
        inbox = vault / "inbox"
        inbox.mkdir(parents=True)

        # Build Slide 1 matching real Stallings COA 11e structure (title placeholder = book title,
        # body placeholders = 'Chapter 15', 'Assembly Language and Related Topics', '11th Edition, Global Edition')
        def _write_ph_pptx(path: Path, shapes: list[tuple[str, str]]) -> None:
            sp_xml: list[str] = []
            for idx, (ph_type, text) in enumerate(shapes, start=2):
                escaped = (
                    text.replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                )
                ph_attr = f' type="{ph_type}"' if ph_type else ""
                sp_xml.append(
                    f"<p:sp><p:nvSpPr><p:cNvPr id=\"{idx}\" name=\"S{idx}\"/>"
                    f"<p:cNvSpPr/><p:nvPr><p:ph{ph_attr}/></p:nvPr></p:nvSpPr>"
                    f"<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>{escaped}</a:t></a:r></a:p></p:txBody></p:sp>"
                )
            slide_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
                f"<p:cSld><p:spTree>{''.join(sp_xml)}</p:spTree></p:cSld></p:sld>"
            )
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("ppt/slides/slide1.xml", slide_xml.encode("utf-8"))

        _write_ph_pptx(
            inbox / "ch15-coa11e.pptx",
            [
                ("title", "Computer Organization and ArchitectureDesigning for Performance"),
                ("body", "Chapter 15"),
                ("body", "Assembly Language and Related Topics"),
                ("body", "11th Edition, Global Edition"),
            ],
        )
        _write_ph_pptx(
            inbox / "ch01-coa11e.pptx",
            [
                ("title", "Computer Organization and ArchitectureDesigning for Performance"),
                ("body", "11th Edition, Global Edition"),
                ("body", "Chapter 1"),
                ("body", "Basic Concepts and Computer Evolution"),
            ],
        )

        p15 = classify_file_topic(vault, "inbox/ch15-coa11e.pptx", rename=True)
        assert p15.topic_slug == "computer-architecture"
        assert "assembly-language" in p15.proposed_filename, f"Got: {p15.proposed_filename}"

        p01 = classify_file_topic(vault, "inbox/ch01-coa11e.pptx", rename=True)
        assert p01.topic_slug == "computer-architecture"
        assert "basic-concepts" in p01.proposed_filename, f"Got: {p01.proposed_filename}"

    def test_pdf_spaced_chapter_header_and_bare_chapter_not_appended(self, tmp_path: Path) -> None:
        """Spaced 'C H A P T E R 2' or bare 'Chapter 4' must never become filename noise."""
        vault = tmp_path / "vault"
        inbox = vault / "inbox"
        inbox.mkdir(parents=True)

        _create_pdf(
            inbox / "chap-2-derivatives.pdf",
            [
                "C H A P T E R 2\nDERIVATIVES\n"
                "Calculus differentiation rules: chain rule, product rule, quotient rule, limits."
            ],
        )
        _create_pdf(
            inbox / "chap-4-integrals.pdf",
            [
                "Chapter 4\n"
                "Definite integrals, antiderivatives, Fundamental Theorem of Calculus, Riemann sums."
            ],
        )

        p2 = classify_file_topic(vault, "inbox/chap-2-derivatives.pdf", rename=True)
        assert p2.topic_slug == "calculus"
        assert "c-h-a-p-t-e-r" not in p2.proposed_filename, f"Got: {p2.proposed_filename}"
        assert p2.proposed_filename == "chap-2-derivatives.pdf"

        p4 = classify_file_topic(vault, "inbox/chap-4-integrals.pdf", rename=True)
        assert p4.topic_slug == "calculus"
        assert not p4.proposed_filename.endswith("-chapter-4.pdf"), f"Got: {p4.proposed_filename}"

    def test_code_files_never_use_raw_import_or_class_syntax_as_title(self, tmp_path: Path) -> None:
        """Python files without docstring/comment must not append 'class-student' or 'from-arraystack-import'."""
        vault = tmp_path / "vault"
        inbox = vault / "inbox"
        inbox.mkdir(parents=True)

        (inbox / "oop.py").write_text(
            "class Student:\n    def __init__(self, name):\n        self.name = name\n",
            encoding="utf-8",
        )
        (inbox / "graph.py").write_text(
            "from ArrayStack import ArrayStack\n\ndef bfs(graph, start):\n    pass\n",
            encoding="utf-8",
        )

        p_oop = classify_file_topic(vault, "inbox/oop.py", rename=True)
        assert p_oop.topic_slug == "python"
        assert p_oop.proposed_filename == "oop.py", f"Got: {p_oop.proposed_filename}"

        p_graph = classify_file_topic(vault, "inbox/graph.py", rename=True)
        assert "from-arraystack" not in p_graph.proposed_filename, f"Got: {p_graph.proposed_filename}"

    def test_numbered_exam_question_sentence_rejected_as_title(self, tmp_path: Path) -> None:
        """Numbered exam prose sentences must not be used as smart filenames."""
        vault = tmp_path / "vault"
        inbox = vault / "inbox"
        inbox.mkdir(parents=True)

        # Minimal DOCX with numbered exam sentence (no space after '1.') + MCQ options ('A True', 'B. False')
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body>"
            "<w:p><w:r><w:t>"
            "1.The predict-never-taken approach is the most popular of all the branch prediction methods."
            "</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>A True</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>B. False</w:t></w:r></w:p>"
            "</w:body></w:document>"
        )
        with zipfile.ZipFile(inbox / "final-spring-2022-1.docx", "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("word/document.xml", doc_xml.encode("utf-8"))

        p_exam = classify_file_topic(vault, "inbox/final-spring-2022-1.docx", rename=True)
        assert "predict-never-taken" not in p_exam.proposed_filename, f"Got: {p_exam.proposed_filename}"
        assert p_exam.proposed_filename == "final-spring-2022-1.docx", f"Got: {p_exam.proposed_filename}"

    def test_large_media_pptx_still_extracts_slide1_title_in_fast_batch_mode(self, tmp_path: Path) -> None:
        """Media-heavy PPTX (>20 MiB fast cap) still extracts tiny Slide 1 XML in O(1) via ZIP central dir."""
        vault = tmp_path / "vault"
        inbox = vault / "inbox"
        inbox.mkdir(parents=True)

        pptx_path = inbox / "ch01-coa11e.pptx"
        slide_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            "<p:cSld><p:spTree>"
            '<p:sp><p:nvSpPr><p:cNvPr id="2" name="T"/><p:cNvSpPr/><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>'
            "<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>"
            "Computer Organization and Architecture"
            "</a:t></a:r></a:p></p:txBody></p:sp>"
            '<p:sp><p:nvSpPr><p:cNvPr id="3" name="B"/><p:cNvSpPr/><p:nvPr><p:ph type="body"/></p:nvPr></p:nvSpPr>'
            "<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>Chapter 1</a:t></a:r></a:p></p:txBody></p:sp>"
            '<p:sp><p:nvSpPr><p:cNvPr id="4" name="B2"/><p:cNvSpPr/><p:nvPr><p:ph type="body"/></p:nvPr></p:nvSpPr>'
            "<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>"
            "Basic Concepts and Computer Evolution"
            "</a:t></a:r></a:p></p:txBody></p:sp>"
            "</p:spTree></p:cSld></p:sld>"
        )
        # Write uncompressed dummy media blob (~64 KiB) so PPTX exceeds a small max_file_bytes=4096 test cap
        with zipfile.ZipFile(pptx_path, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("ppt/slides/slide1.xml", slide_xml.encode("utf-8"))
            zf.writestr("ppt/media/image1.bin", b"\x00" * 65536)

        jail = VaultJail(vault)
        scan = scan_directory_fast(inbox, rel_prefix="inbox")
        res = classify_files_batch(
            jail,
            scan.files,
            rename=True,
            use_llm=False,
            max_file_bytes=4096,
        )
        assert len(res.items) == 1
        prop = res.items[0].proposal
        assert prop.topic_slug == "computer-architecture"
        assert "basic-concepts" in prop.proposed_filename, f"Got: {prop.proposed_filename}"
