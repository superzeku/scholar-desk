"""Page-aware document ingestion and deterministic chunking inside the Vault.

Binding contracts:
- docs/ARCHITECTURE.md Sections 1.2, 3, 6 (100% offline, CPU-only, Vault-jail read-only)
- docs/SCHEMAS.md Sections 1-3 (SQLite WAL documents table, LanceDB document_chunks metadata)
- plans/milestone-2-local-rag.md Slice 10
"""

from __future__ import annotations

import bisect
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import pymupdf

from scholardesk.db import connect_ro, connect_rw, ensure_documents_stat_columns
from scholardesk.rag_schemas import (
    DocumentChunk,
    IngestionFileResult,
    IngestionSummary,
    SkippedFileError,
)
from scholardesk.schemas import DocType
from scholardesk.vault import (
    ScannedFileEntry,
    VaultJail,
    compute_sha256,
    scan_directory_fast,
)

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".md", ".txt", ".docx", ".pptx", ".doc"})
# Tier 2 target: ~400-600 tokens (~1600-2400 chars) with ~12% overlap only on oversized section splits.
DEFAULT_CHUNK_SIZE = 2000
DEFAULT_CHUNK_OVERLAP = 240
DEFAULT_FALLBACK_SUBJECT = "general"
DEFAULT_FILE_BATCH_SIZE = 64
DEFAULT_PARSE_WORKERS: int = min(8, max(2, os.cpu_count() or 2))

# Ring-1 archive & legacy binary hardening caps
MAX_ARCHIVE_ENTRIES: int = 2048
MAX_ARCHIVE_ENTRY_BYTES: int = 16 * 1024 * 1024  # 16 MiB per uncompressed XML entry
MAX_ARCHIVE_TOTAL_BYTES: int = 64 * 1024 * 1024  # 64 MiB total uncompressed XML/text bytes read
SOFFICE_TIMEOUT_SECONDS: int = 30
MAX_LEGACY_DOC_BYTES: int = 32 * 1024 * 1024  # 32 MiB cap for legacy binary .doc fallback

_OFFICE_MEDIA_PREFIXES: tuple[str, ...] = (
    "ppt/media/",
    "word/media/",
    "xl/media/",
    "ppt/embeddings/",
    "word/embeddings/",
    "xl/embeddings/",
    "embeddings/",
)
_OFFICE_XML_TEXT_EXTENSIONS: tuple[str, ...] = (".xml", ".rels", ".txt")

_PPTX_SLIDE_RE = re.compile(r"^ppt/slides/slide(\d+)\.xml$", re.IGNORECASE)
_DRAWINGML_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_RELS_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

_OLE2_NOISE_STRINGS: frozenset[str] = frozenset(
    {
        "Root Entry",
        "WordDocument",
        "1Table",
        "0Table",
        "Data",
        "ObjectPool",
        "CompObj",
        "SummaryInformation",
        "DocumentSummaryInformation",
        "MsoDataStore",
        "Microsoft Word",
        "Microsoft Office Word",
        "MSWordDoc",
        "Word.Document.8",
    }
)


class OfficeExtractionError(ValueError):
    """Raised when an Office document is malformed, encrypted, or violates archive safety caps."""


UNREADABLE_DOCUMENT_ERRORS: tuple[type[BaseException], ...] = (
    OfficeExtractionError,
    pymupdf.FileDataError,
    RuntimeError,
    ValueError,
    OSError,
    UnicodeDecodeError,
)


def format_unreadable_file_reason(exc: BaseException) -> str:
    """Format a concise, non-empty human-readable reason for a skipped unreadable file."""
    detail = str(exc).strip()
    exc_name = type(exc).__name__
    if detail:
        return f"{exc_name}: {detail}"[:300]
    return exc_name

_DOC_TYPE_PATTERNS: tuple[tuple[DocType, re.Pattern[str]], ...] = (
    ("syllabus", re.compile(r"(?:^|[/_.\-\s])syllabus(?:$|[/_.\-\s])", re.IGNORECASE)),
    ("lecture", re.compile(r"(?:^|[/_.\-\s])(?:lectures?|lec\d*)(?:$|[/_.\-\s])", re.IGNORECASE)),
    ("assignment", re.compile(r"(?:^|[/_.\-\s])(?:assignments?|homework|hw\d*|lab\d*)(?:$|[/_.\-\s])", re.IGNORECASE)),
    ("textbook", re.compile(r"(?:^|[/_.\-\s])(?:textbooks?|books?)(?:$|[/_.\-\s])", re.IGNORECASE)),
    ("paper", re.compile(r"(?:^|[/_.\-\s])papers?(?:$|[/_.\-\s])", re.IGNORECASE)),
    ("notes", re.compile(r"(?:^|[/_.\-\s])notes?(?:$|[/_.\-\s])", re.IGNORECASE)),
)


def infer_subject_from_rel_path(rel_path: str, *, explicit_subject: str | None = None) -> str:
    """Derive subject from explicit override, `organized/<topic>/...`, legacy top-level folder, or 'general'."""
    if explicit_subject is not None and explicit_subject.strip():
        return explicit_subject.strip()[:64]

    normalized = rel_path.replace("\\", "/").strip("/")
    parts = [part for part in normalized.split("/") if part and part != "."]
    if len(parts) <= 1:
        return DEFAULT_FALLBACK_SUBJECT

    top_folder = parts[0].strip()
    if not top_folder or top_folder.startswith(".") or top_folder.lower() in ("inbox", "_archive"):
        return DEFAULT_FALLBACK_SUBJECT
    if top_folder.lower() == "organized":
        if len(parts) <= 2:
            return DEFAULT_FALLBACK_SUBJECT
        nested_topic = parts[1].strip()
        if not nested_topic or nested_topic.startswith("."):
            return DEFAULT_FALLBACK_SUBJECT
        return nested_topic[:64]
    return top_folder[:64]


def infer_doc_type_from_rel_path(rel_path: str) -> DocType:
    """Deterministically infer a valid DocType from a normalized Vault-relative path."""
    normalized = rel_path.replace("\\", "/")
    for doc_type, pattern in _DOC_TYPE_PATTERNS:
        if pattern.search(normalized):
            return doc_type
    return "other"


def _suppress_mupdf_diagnostics() -> None:
    """Suppress noisy C-level MuPDF stderr warnings/errors without swallowing Python exceptions."""
    tools = getattr(pymupdf, "TOOLS", None)
    if tools is None:
        return
    display_errors = getattr(tools, "mupdf_display_errors", None)
    if callable(display_errors):
        display_errors(False)
    display_warnings = getattr(tools, "mupdf_display_warnings", None)
    if callable(display_warnings):
        display_warnings(False)


_suppress_mupdf_diagnostics()


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _is_office_xml_text_member(filename: str) -> bool:
    """Return True only for XML/text OOXML members actually decompressed; skip binary media/embeddings."""
    norm = filename.replace("\\", "/").lstrip("/").lower()
    if not norm or norm.endswith("/"):
        return False
    if any(norm.startswith(prefix) for prefix in _OFFICE_MEDIA_PREFIXES):
        return False
    return norm.endswith(_OFFICE_XML_TEXT_EXTENSIONS)


def _open_safe_zip(
    path: Path,
    *,
    max_entries: int = MAX_ARCHIVE_ENTRIES,
    max_total_bytes: int = MAX_ARCHIVE_TOTAL_BYTES,
) -> zipfile.ZipFile:
    """Open an OOXML ZIP archive read-only enforcing entry-count and XML/text uncompressed byte caps."""
    try:
        zf = zipfile.ZipFile(path, "r")
    except (zipfile.BadZipFile, OSError) as exc:
        raise OfficeExtractionError(f"Invalid or corrupted Office ZIP archive '{path.name}': {exc}") from exc

    infos = zf.infolist()
    if len(infos) > max_entries:
        zf.close()
        raise OfficeExtractionError(
            f"Office archive '{path.name}' exceeds max entry count limit ({len(infos)} > {max_entries})."
        )

    total_xml_uncompressed = sum(
        info.file_size for info in infos if _is_office_xml_text_member(info.filename)
    )
    if total_xml_uncompressed > max_total_bytes:
        zf.close()
        raise OfficeExtractionError(
            f"Office archive '{path.name}' exceeds total uncompressed XML byte cap "
            f"({total_xml_uncompressed} > {max_total_bytes})."
        )
    return zf


def _read_zip_member_bounded(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    max_entry_bytes: int = MAX_ARCHIVE_ENTRY_BYTES,
    remaining_total_bytes: int = MAX_ARCHIVE_TOTAL_BYTES,
) -> bytes:
    """Read a ZIP member with strict per-entry and cumulative uncompressed byte caps."""
    if info.flag_bits & 0x1:
        raise OfficeExtractionError(f"Encrypted Office archive entry '{info.filename}' is not supported.")

    effective_cap = min(max_entry_bytes, remaining_total_bytes)
    if info.file_size > effective_cap:
        raise OfficeExtractionError(
            f"Archive entry '{info.filename}' exceeds uncompressed size cap ({info.file_size} > {effective_cap})."
        )

    chunks: list[bytes] = []
    bytes_read = 0
    try:
        with zf.open(info, "r") as stream:
            while True:
                buf = stream.read(65536)
                if not buf:
                    break
                bytes_read += len(buf)
                if bytes_read > effective_cap:
                    raise OfficeExtractionError(
                        f"Archive entry '{info.filename}' exceeded uncompressed byte cap during streaming "
                        f"(> {effective_cap} bytes)."
                    )
                chunks.append(buf)
    except OfficeExtractionError:
        raise
    except (zipfile.BadZipFile, RuntimeError, zlib.error, OSError) as exc:
        raise OfficeExtractionError(f"Failed to read archive entry '{info.filename}': {exc}") from exc

    return b"".join(chunks)


def _extract_drawingml_paragraph(p_elem: ET.Element) -> str:
    """Extract text from a DrawingML <a:p> element preserving tabs and line breaks."""
    parts: list[str] = []
    t_tag = f"{{{_DRAWINGML_NS}}}t"
    br_tag = f"{{{_DRAWINGML_NS}}}br"
    tab_tag = f"{{{_DRAWINGML_NS}}}tab"

    for elem in p_elem.iter():
        if elem.tag == t_tag and elem.text:
            parts.append(elem.text)
        elif elem.tag == br_tag:
            parts.append("\n")
        elif elem.tag == tab_tag:
            parts.append("\t")
    return "".join(parts).strip()


def _extract_drawingml_table(tbl_elem: ET.Element) -> str:
    """Extract a DrawingML <a:tbl> into pipe-delimited rows."""
    tr_tag = f"{{{_DRAWINGML_NS}}}tr"
    tc_tag = f"{{{_DRAWINGML_NS}}}tc"
    p_tag = f"{{{_DRAWINGML_NS}}}p"

    rows: list[str] = []
    for tr in tbl_elem.findall(f".//{tr_tag}"):
        cells: list[str] = []
        for tc in tr.findall(tc_tag):
            cell_paras = [
                text for p in tc.findall(f".//{p_tag}") if (text := _extract_drawingml_paragraph(p))
            ]
            cell_text = " ".join(cell_paras).strip()
            if cell_text:
                cells.append(cell_text)
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def _extract_drawingml_blocks(root: ET.Element) -> list[str]:
    """Walk DrawingML XML in document order extracting shapes and tables without duplication."""
    tbl_tag = f"{{{_DRAWINGML_NS}}}tbl"
    p_tag = f"{{{_DRAWINGML_NS}}}p"
    blocks: list[str] = []

    def _walk(node: ET.Element) -> None:
        if node.tag == tbl_tag:
            table_text = _extract_drawingml_table(node)
            if table_text:
                blocks.append(table_text)
            return
        if node.tag == p_tag:
            para_text = _extract_drawingml_paragraph(node)
            if para_text:
                blocks.append(para_text)
            return
        for child in node:
            _walk(child)

    _walk(root)
    return blocks


def _resolve_notes_entry_for_slide(
    zf: zipfile.ZipFile,
    slide_num: int,
    name_map: dict[str, zipfile.ZipInfo],
    remaining_bytes: int,
) -> tuple[zipfile.ZipInfo | None, int]:
    """Locate the notesSlide XML entry linked to slideN via .rels or conventional fallback."""
    rels_key = f"ppt/slides/_rels/slide{slide_num}.xml.rels"
    rels_info = name_map.get(rels_key.lower())
    if rels_info is not None:
        rels_bytes = _read_zip_member_bounded(zf, rels_info, remaining_total_bytes=remaining_bytes)
        remaining_bytes -= len(rels_bytes)
        try:
            rels_root = ET.fromstring(rels_bytes)
        except ET.ParseError as exc:
            raise OfficeExtractionError(f"Malformed relationships XML '{rels_info.filename}': {exc}") from exc

        rel_tag = f"{{{_RELS_NS}}}Relationship"
        for rel in rels_root.iter(rel_tag):
            rel_type = rel.attrib.get("Type", "")
            target = rel.attrib.get("Target", "")
            if rel_type.endswith("/notesSlide") and target:
                # Resolve relative target like ../notesSlides/notesSlide1.xml against ppt/slides/
                joined = PurePosixPath("ppt/slides") / target
                parts: list[str] = []
                for part in joined.parts:
                    if part == "..":
                        if parts:
                            parts.pop()
                    elif part not in (".", "/"):
                        parts.append(part)
                resolved_name = "/".join(parts).lower()
                if resolved_name in name_map:
                    return name_map[resolved_name], remaining_bytes

    fallback_info = name_map.get(f"ppt/notesslides/notesslide{slide_num}.xml")
    return fallback_info, remaining_bytes


def _extract_pptx_pages(path: Path) -> list[tuple[int, str]]:
    """Extract 1-based (slide_number, normalized_text) tuples from an OOXML .pptx archive."""
    pages: list[tuple[int, str]] = []
    remaining_bytes = MAX_ARCHIVE_TOTAL_BYTES

    with _open_safe_zip(path) as zf:
        infos = zf.infolist()
        name_map = {info.filename.lower(): info for info in infos}

        slides: list[tuple[int, zipfile.ZipInfo]] = []
        for info in infos:
            match = _PPTX_SLIDE_RE.match(info.filename)
            if match:
                slide_num = int(match.group(1))
                if slide_num >= 1:
                    slides.append((slide_num, info))

        slides.sort(key=lambda item: item[0])

        for slide_num, slide_info in slides:
            xml_bytes = _read_zip_member_bounded(zf, slide_info, remaining_total_bytes=remaining_bytes)
            remaining_bytes -= len(xml_bytes)
            try:
                root = ET.fromstring(xml_bytes)
            except ET.ParseError as exc:
                raise OfficeExtractionError(
                    f"Malformed slide XML '{slide_info.filename}' in '{path.name}': {exc}"
                ) from exc

            blocks = _extract_drawingml_blocks(root)

            notes_info, remaining_bytes = _resolve_notes_entry_for_slide(
                zf,
                slide_num,
                name_map,
                remaining_bytes,
            )
            if notes_info is not None:
                notes_bytes = _read_zip_member_bounded(zf, notes_info, remaining_total_bytes=remaining_bytes)
                remaining_bytes -= len(notes_bytes)
                try:
                    notes_root = ET.fromstring(notes_bytes)
                except ET.ParseError as exc:
                    raise OfficeExtractionError(
                        f"Malformed notes XML '{notes_info.filename}' in '{path.name}': {exc}"
                    ) from exc
                notes_blocks = _extract_drawingml_blocks(notes_root)
                if notes_blocks:
                    blocks.extend(notes_blocks)

            slide_text = _normalize_newlines("\n".join(blocks))
            pages.append((slide_num, slide_text))

    return pages


def _extract_docx_table_rows(tbl_elem: ET.Element) -> list[str]:
    """Extract rows from a WordprocessingML <w:tbl> preserving cell order."""
    tr_tag = f"{{{_WORD_NS}}}tr"
    tc_tag = f"{{{_WORD_NS}}}tc"
    p_tag = f"{{{_WORD_NS}}}p"
    t_tag = f"{{{_WORD_NS}}}t"
    tab_tag = f"{{{_WORD_NS}}}tab"
    br_tag = f"{{{_WORD_NS}}}br"

    rows: list[str] = []
    for tr in tbl_elem.findall(tr_tag):
        cells: list[str] = []
        for tc in tr.findall(tc_tag):
            cell_paras: list[str] = []
            for p in tc.findall(p_tag):
                parts: list[str] = []
                for elem in p.iter():
                    if elem.tag == t_tag and elem.text:
                        parts.append(elem.text)
                    elif elem.tag == tab_tag:
                        parts.append("\t")
                    elif elem.tag == br_tag:
                        parts.append("\n")
                para_text = "".join(parts).strip()
                if para_text:
                    cell_paras.append(para_text)
            cell_text = " ".join(cell_paras).strip()
            if cell_text:
                cells.append(cell_text)
        if cells:
            rows.append(" | ".join(cells))
    return rows


def _extract_docx_pages(path: Path) -> list[tuple[int, str]]:
    """Extract 1-based (page_number, normalized_text) tuples from an OOXML .docx archive."""
    remaining_bytes = MAX_ARCHIVE_TOTAL_BYTES

    with _open_safe_zip(path) as zf:
        name_map = {info.filename.lower(): info for info in zf.infolist()}
        doc_info = name_map.get("word/document.xml")
        if doc_info is None:
            raise OfficeExtractionError(f"Missing word/document.xml in .docx archive '{path.name}'.")

        xml_bytes = _read_zip_member_bounded(zf, doc_info, remaining_total_bytes=remaining_bytes)

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise OfficeExtractionError(f"Malformed word/document.xml in '{path.name}': {exc}") from exc

    body_tag = f"{{{_WORD_NS}}}body"
    p_tag = f"{{{_WORD_NS}}}p"
    ppr_tag = f"{{{_WORD_NS}}}pPr"
    page_break_before_tag = f"{{{_WORD_NS}}}pageBreakBefore"
    tbl_tag = f"{{{_WORD_NS}}}tbl"
    sdt_tag = f"{{{_WORD_NS}}}sdt"
    sdt_content_tag = f"{{{_WORD_NS}}}sdtContent"
    t_tag = f"{{{_WORD_NS}}}t"
    tab_tag = f"{{{_WORD_NS}}}tab"
    br_tag = f"{{{_WORD_NS}}}br"
    last_rendered_pb_tag = f"{{{_WORD_NS}}}lastRenderedPageBreak"
    type_attr = f"{{{_WORD_NS}}}type"

    body = root.find(body_tag)
    container = body if body is not None else root

    pages_blocks: list[list[str]] = [[]]

    def _process_paragraph(p_elem: ET.Element) -> None:
        ppr = p_elem.find(ppr_tag)
        if ppr is not None and ppr.find(page_break_before_tag) is not None and pages_blocks[-1]:
            pages_blocks.append([])

        current_parts: list[str] = []
        for elem in p_elem.iter():
            if elem.tag == t_tag and elem.text:
                current_parts.append(elem.text)
            elif elem.tag == tab_tag:
                current_parts.append("\t")
            elif elem.tag == br_tag:
                if elem.attrib.get(type_attr) == "page":
                    flushed = "".join(current_parts).strip()
                    if flushed:
                        pages_blocks[-1].append(flushed)
                    current_parts = []
                    pages_blocks.append([])
                else:
                    current_parts.append("\n")
            elif elem.tag == last_rendered_pb_tag:
                flushed = "".join(current_parts).strip()
                if flushed:
                    pages_blocks[-1].append(flushed)
                current_parts = []
                pages_blocks.append([])

        tail = "".join(current_parts).strip()
        if tail:
            pages_blocks[-1].append(tail)

    def _walk_body(node: ET.Element) -> None:
        for child in node:
            if child.tag == p_tag:
                _process_paragraph(child)
            elif child.tag == tbl_tag:
                rows = _extract_docx_table_rows(child)
                if rows:
                    pages_blocks[-1].append("\n".join(rows))
            elif child.tag == sdt_tag:
                sdt_content = child.find(sdt_content_tag)
                if sdt_content is not None:
                    _walk_body(sdt_content)

    _walk_body(container)

    return [
        (page_idx, _normalize_newlines("\n".join(blocks)))
        for page_idx, blocks in enumerate(pages_blocks, start=1)
    ]


def _is_valid_legacy_doc_char(code_unit: int) -> bool:
    """Return True for printable ASCII, Vietnamese Latin letters, and standard whitespace."""
    if 0x20 <= code_unit <= 0x7E or code_unit in (0x09, 0x0A, 0x0D):
        return True
    # Latin-1 Supplement accented letters (À-ö, ø-ÿ), Latin Extended-A/B Vietnamese (Ă/ă, Đ/đ, Ơ/ơ, Ư/ư),
    # and Latin Extended Additional Vietnamese tones (U+1EA0-U+1EF9).
    if 0x00C0 <= code_unit <= 0x00F6 or 0x00F8 <= code_unit <= 0x01B0 or 0x1EA0 <= code_unit <= 0x1EF9:
        return True
    return False


def _is_meaningful_legacy_run(candidate: str) -> bool:
    """Reject binary noise while accepting genuine English/Vietnamese text runs."""
    if not candidate or candidate in _OLE2_NOISE_STRINGS:
        return False
    words = [w for w in re.split(r"\s+", candidate) if sum(1 for c in w if c.isalpha()) >= 2]
    if len(words) < 2:
        return False
    # Reject degenerate repeating patterns (e.g. "aaaa bbbb" from binary padding)
    if len(set(candidate.lower())) < 5:
        return False
    return True


def _extract_utf16le_runs(raw_bytes: bytes, *, min_chars: int = 8) -> list[str]:
    """Deterministically extract readable UTF-16LE text runs from a legacy binary .doc payload."""
    runs: list[str] = []
    # Scan both even and odd alignments so embedded WordDocument UTF-16LE text is recovered cleanly.
    for offset in (0, 1):
        usable = len(raw_bytes) - ((len(raw_bytes) - offset) % 2)
        current: list[str] = []
        for pos in range(offset, usable, 2):
            code_unit = raw_bytes[pos] | (raw_bytes[pos + 1] << 8)
            if _is_valid_legacy_doc_char(code_unit):
                current.append(chr(code_unit))
            else:
                if len(current) >= min_chars:
                    candidate = "".join(current).strip()
                    if _is_meaningful_legacy_run(candidate):
                        runs.append(candidate)
                current = []
        if len(current) >= min_chars:
            candidate = "".join(current).strip()
            if _is_meaningful_legacy_run(candidate):
                runs.append(candidate)
        if runs:
            break
    return runs


def _extract_utf8_printable_runs(raw_bytes: bytes, *, min_chars: int = 12) -> list[str]:
    """Fallback deterministic extractor for ASCII/UTF-8 printable runs in legacy .doc files."""
    decoded = raw_bytes.decode("latin-1", errors="ignore")
    matches = re.findall(r"[A-Za-z0-9][A-Za-z0-9 ,.;:!?()\[\]/'\"\-_\t\r\n]{11,}", decoded)
    runs: list[str] = []
    for match in matches:
        cleaned = match.strip()
        if (
            len(cleaned) >= min_chars
            and cleaned not in _OLE2_NOISE_STRINGS
            and sum(1 for c in cleaned if c.isalpha()) >= 4
        ):
            runs.append(cleaned)
    return runs


def _extract_legacy_doc_fallback(path: Path) -> list[tuple[int, str]]:
    """Pure-Python read-only fallback extractor for legacy binary .doc files (fail-closed on garbage)."""
    try:
        with path.open("rb") as handle:
            raw_bytes = handle.read(MAX_LEGACY_DOC_BYTES + 1)
    except OSError as exc:
        logger.warning("Unable to read legacy .doc file '%s': %s", path.name, exc)
        return []

    if not raw_bytes:
        return []

    if len(raw_bytes) > MAX_LEGACY_DOC_BYTES:
        logger.warning(
            "Skipping legacy .doc file '%s': exceeds %d byte safety cap.",
            path.name,
            MAX_LEGACY_DOC_BYTES,
        )
        return []

    # Handle .docx files that were saved with a .doc extension.
    if raw_bytes.startswith(b"PK\x03\x04"):
        return _extract_docx_pages(path)

    runs = _extract_utf16le_runs(raw_bytes)
    if not runs:
        runs = _extract_utf8_printable_runs(raw_bytes)

    if not runs:
        logger.warning(
            "Skipping legacy .doc file '%s': no safely decodable text found "
            "(install LibreOffice/soffice for full .doc support).",
            path.name,
        )
        return []

    # Deduplicate consecutive identical fragments while preserving order.
    deduped: list[str] = []
    for run in runs:
        if not deduped or deduped[-1] != run:
            deduped.append(run)

    normalized = _normalize_newlines("\n".join(deduped)).strip()
    if not normalized:
        return []
    return [(1, normalized)]


def _extract_doc_pages(path: Path) -> list[tuple[int, str]]:
    """Extract pages from a legacy .doc file strictly read-only via local soffice or pure-Python fallback."""
    soffice_bin = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice_bin:
        with tempfile.TemporaryDirectory(prefix="scholardesk_doc_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str).resolve()
            cmd = [
                soffice_bin,
                "--headless",
                "--norestore",
                "--nolockcheck",
                "--convert-to",
                "docx",
                "--outdir",
                str(tmp_dir),
                str(path),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    shell=False,
                    capture_output=True,
                    text=True,
                    timeout=SOFFICE_TIMEOUT_SECONDS,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                logger.warning(
                    "Local soffice conversion failed for '%s' (%s); falling back to pure-Python extractor.",
                    path.name,
                    exc,
                )
            else:
                if proc.returncode == 0:
                    candidate = tmp_dir / f"{path.stem}.docx"
                    if not candidate.is_file():
                        docx_matches = sorted(tmp_dir.glob("*.docx"))
                        candidate = docx_matches[0] if docx_matches else candidate
                    if candidate.is_file():
                        return _extract_docx_pages(candidate)
                logger.warning(
                    "Local soffice exited with code %d for '%s'; falling back to pure-Python extractor.",
                    proc.returncode,
                    path.name,
                )

    return _extract_legacy_doc_fallback(path)


def extract_pages(path: Path) -> list[tuple[int, str]]:
    """Extract 1-based (page_number, normalized_text) tuples strictly read-only."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension '{suffix}' for ingestion: {path.name}")

    if suffix == ".pdf":
        _suppress_mupdf_diagnostics()
        pages: list[tuple[int, str]] = []
        with pymupdf.open(str(path)) as doc:
            for page_idx, page in enumerate(doc, start=1):
                raw_text = str(page.get_text("text"))
                normalized = _normalize_newlines(raw_text)
                pages.append((page_idx, normalized))
        return pages

    if suffix == ".docx":
        return _extract_docx_pages(path)

    if suffix == ".pptx":
        return _extract_pptx_pages(path)

    if suffix == ".doc":
        return _extract_doc_pages(path)

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        raw_text = handle.read()
    normalized = _normalize_newlines(raw_text)
    return [(1, normalized)]


def extract_single_page(path: Path, page_number: int) -> tuple[str, int, str]:
    """Read-only extraction of a single 1-based page/slide returning `(text, total_pages, title)`."""
    if page_number < 1:
        raise ValueError(f"page_number must be >= 1; got {page_number}.")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        _suppress_mupdf_diagnostics()
        with pymupdf.open(str(path)) as doc:
            total_pages = len(doc)
            meta_title = str((doc.metadata or {}).get("title") or "").strip()
            title = meta_title if meta_title else path.name
            if total_pages == 0 or page_number > total_pages:
                raise IndexError(f"Requested page {page_number} is out of range (1..{total_pages}).")
            raw_text = str(doc[page_number - 1].get_text("text"))
            return _normalize_newlines(raw_text).strip(), total_pages, title

    if suffix in SUPPORTED_EXTENSIONS:
        pages = extract_pages(path)
        total_pages = max((p_num for p_num, _ in pages), default=len(pages))
        if not pages:
            raise IndexError("Document contains no extractable pages.")
        by_num = {p_num: text for p_num, text in pages}
        if page_number in by_num:
            return by_num[page_number].strip(), total_pages, path.name
        if 1 <= page_number <= len(pages):
            return pages[page_number - 1][1].strip(), total_pages, path.name
        raise IndexError(f"Requested page {page_number} is out of range (1..{total_pages}).")

    # Plain UTF-8 text/code fallback (1 page)
    if page_number != 1:
        raise IndexError(f"Requested page {page_number} is out of range (1..1).")
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        raw_text = handle.read(128 * 1024)
    return _normalize_newlines(raw_text).strip(), 1, path.name


_MD_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")
_FENCE_START_RE = re.compile(r"^\s*(```|~~~)")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")


@dataclass(frozen=True)
class _StructuralBlock:
    """Atomic unit extracted from a page/slide (paragraph, table, fenced code block, or heading)."""

    kind: str  # "heading" | "table" | "code" | "paragraph"
    text: str
    section: str
    page_number: int
    char_offset: int


def _format_breadcrumb(
    *,
    filename: str,
    page_start: int,
    page_end: int,
    section: str,
    is_slide: bool,
) -> str:
    """Build Tier-2 compact contextual breadcrumb header prepended to every chunk."""
    unit = "Slide" if is_slide else "Page"
    loc = f"{unit} {page_start}" if page_start == page_end else f"{unit} {page_start}-{page_end}"
    clean_section = " ".join(section.replace("|", "/").replace("]", "").strip().split())[:80] or "General"
    return f"[File: {filename} | Page/Slide: {loc} | Section: {clean_section}]"


def _infer_slide_or_page_heading(page_text: str, *, fallback: str = "General") -> str:
    """Extract a concise heading from the first short non-empty line of a slide or page."""
    for raw_line in page_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        m = _MD_HEADING_RE.match(stripped)
        if m:
            return m.group(2).strip()[:80] or fallback
        if len(stripped) <= 80 and not stripped.startswith("|") and not stripped.startswith("```"):
            return stripped
        break
    return fallback


def _parse_page_structural_blocks(
    page_text: str,
    *,
    page_number: int,
    base_offset: int,
    initial_section: str,
) -> tuple[list[_StructuralBlock], str, bool]:
    """Parse a page/slide into structural blocks without ever splitting Markdown tables or fenced code."""
    lines = page_text.splitlines(keepends=True)
    blocks: list[_StructuralBlock] = []
    current_section = initial_section
    has_structured_syntax = False
    line_offsets: list[int] = []
    pos = base_offset
    for ln in lines:
        line_offsets.append(pos)
        pos += len(ln)

    idx = 0
    total = len(lines)
    while idx < total:
        raw_line = lines[idx]
        stripped = raw_line.strip()
        if not stripped:
            idx += 1
            continue

        # 1. Markdown heading (#, ##, ###) starts a new section boundary
        heading_match = _MD_HEADING_RE.match(stripped)
        if heading_match:
            has_structured_syntax = True
            current_section = heading_match.group(2).strip()[:80] or current_section
            blocks.append(
                _StructuralBlock(
                    kind="heading",
                    text=stripped,
                    section=current_section,
                    page_number=page_number,
                    char_offset=line_offsets[idx],
                )
            )
            idx += 1
            continue

        # 2. Fenced code block (``` ... ``` or ~~~ ... ~~~) — strictly atomic, NEVER split mid-block
        fence_match = _FENCE_START_RE.match(raw_line)
        if fence_match:
            has_structured_syntax = True
            fence_token = fence_match.group(1)
            start_off = line_offsets[idx]
            code_lines = [raw_line.rstrip("\r\n")]
            idx += 1
            while idx < total:
                cur_line = lines[idx]
                code_lines.append(cur_line.rstrip("\r\n"))
                if cur_line.strip().startswith(fence_token):
                    idx += 1
                    break
                idx += 1
            blocks.append(
                _StructuralBlock(
                    kind="code",
                    text="\n".join(code_lines).strip(),
                    section=current_section,
                    page_number=page_number,
                    char_offset=start_off,
                )
            )
            continue

        # 3. Markdown pipe table (header + separator + rows) — strictly atomic, NEVER split mid-table
        if (
            "|" in stripped
            and idx + 1 < total
            and _TABLE_SEP_RE.match(lines[idx + 1].strip())
        ):
            has_structured_syntax = True
            start_off = line_offsets[idx]
            table_lines = [raw_line.rstrip("\r\n"), lines[idx + 1].rstrip("\r\n")]
            idx += 2
            while idx < total:
                row_stripped = lines[idx].strip()
                if not row_stripped or "|" not in row_stripped:
                    break
                table_lines.append(lines[idx].rstrip("\r\n"))
                idx += 1
            blocks.append(
                _StructuralBlock(
                    kind="table",
                    text="\n".join(table_lines).strip(),
                    section=current_section,
                    page_number=page_number,
                    char_offset=start_off,
                )
            )
            continue

        # 4. Regular paragraph (collect consecutive plain lines up to blank line or next structural block)
        start_off = line_offsets[idx]
        para_lines = [raw_line.rstrip("\r\n")]
        idx += 1
        while idx < total:
            nxt = lines[idx]
            nxt_stripped = nxt.strip()
            if not nxt_stripped:
                break
            if _MD_HEADING_RE.match(nxt_stripped) or _FENCE_START_RE.match(nxt):
                break
            if "|" in nxt_stripped and idx + 1 < total and _TABLE_SEP_RE.match(lines[idx + 1].strip()):
                break
            para_lines.append(nxt.rstrip("\r\n"))
            idx += 1
        para_text = "\n".join(para_lines).strip()
        if para_text:
            blocks.append(
                _StructuralBlock(
                    kind="paragraph",
                    text=para_text,
                    section=current_section,
                    page_number=page_number,
                    char_offset=start_off,
                )
            )

    return blocks, current_section, has_structured_syntax


def _split_oversized_text_with_overlap(
    text: str,
    *,
    base_offset: int,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[str, int]]:
    """Split an oversized plain-text block into overlapping slices (10-15% overlap by default)."""
    if len(text) <= chunk_size:
        return [(text, base_offset)]
    step = max(1, chunk_size - chunk_overlap)
    pieces: list[tuple[str, int]] = []
    start = 0
    total_len = len(text)
    while start < total_len:
        end = min(start + chunk_size, total_len)
        window = text[start:end]
        stripped = window.strip()
        if stripped:
            leading_ws = len(window) - len(window.lstrip())
            pieces.append((stripped, base_offset + start + leading_ws))
        if end >= total_len:
            break
        start += step
    return pieces


def chunk_pages(
    pages: Sequence[tuple[int, str]],
    *,
    file_sha256: str,
    rel_path: str,
    subject: str,
    doc_type: DocType = "other",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    include_breadcrumbs: bool = True,
) -> list[DocumentChunk]:
    """Structure-aware chunker preserving tables/code blocks, section/slide boundaries, and breadcrumbs."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1; got {chunk_size}.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(f"chunk_overlap must satisfy 0 <= overlap < chunk_size; got {chunk_overlap}.")

    norm_rel = rel_path.replace("\\", "/")
    path_obj = PurePosixPath(norm_rel)
    filename = path_obj.name
    suffix = path_obj.suffix.lower()
    is_slide_doc = suffix == ".pptx"

    non_empty_pages: list[tuple[int, str, int]] = []
    cursor = 0
    for page_num, page_text in pages:
        if page_num < 1:
            raise ValueError(f"Page numbers must be >= 1; got {page_num}.")
        if not page_text or not page_text.strip():
            continue
        if non_empty_pages:
            cursor += 2
        non_empty_pages.append((page_num, page_text, cursor))
        cursor += len(page_text)

    if not non_empty_pages:
        return []

    # Parse every page/slide to detect Markdown headings, pipe tables, and fenced code blocks.
    all_blocks: list[_StructuralBlock] = []
    any_structured = False
    running_section = "General"
    for page_num, page_text, page_offset in non_empty_pages:
        page_initial_section = (
            _infer_slide_or_page_heading(page_text, fallback=f"Slide {page_num}")
            if is_slide_doc
            else running_section
        )
        blocks, running_section, has_struct = _parse_page_structural_blocks(
            page_text,
            page_number=page_num,
            base_offset=page_offset,
            initial_section=page_initial_section,
        )
        any_structured = any_structured or has_struct
        all_blocks.extend(blocks)

    chunks: list[DocumentChunk] = []

    def _emit_chunk(
        *,
        body: str,
        page_start: int,
        page_end: int,
        char_offset: int,
        section: str,
    ) -> None:
        clean_body = body.strip()
        if not clean_body:
            return
        if include_breadcrumbs:
            header = _format_breadcrumb(
                filename=filename,
                page_start=page_start,
                page_end=page_end,
                section=section,
                is_slide=is_slide_doc,
            )
            final_text = f"{header}\n{clean_body}"
        else:
            final_text = clean_body
        chunk_index = len(chunks)
        chunk_id = f"{file_sha256[:16]}_p{page_start}_c{chunk_index}"
        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                file_sha256=file_sha256,
                rel_path=rel_path,
                filename=filename,
                subject=subject,
                doc_type=doc_type,
                page_number=page_start,
                page_start=page_start,
                page_end=max(page_start, page_end),
                chunk_index=chunk_index,
                char_offset=max(0, char_offset),
                text=final_text,
            )
        )

    # Path A: Structured Markdown (headings / tables / fenced code) or PPTX Slide deck
    if is_slide_doc or any_structured:
        # Group blocks into sections (for PPTX: per slide; for Markdown: per heading section).
        section_groups: list[list[_StructuralBlock]] = []
        for blk in all_blocks:
            starts_new = (
                not section_groups
                or blk.kind == "heading"
                or (is_slide_doc and blk.page_number != section_groups[-1][0].page_number)
            )
            if starts_new:
                section_groups.append([blk])
            else:
                section_groups[-1].append(blk)

        for group in section_groups:
            sec_name = group[0].section
            cur_texts: list[str] = []
            cur_len = 0
            cur_page_start = group[0].page_number
            cur_page_end = group[0].page_number
            cur_offset = group[0].char_offset

            def _flush_current(
                *,
                _p_start: int = 0,
                _p_end: int = 0,
                _offset: int = 0,
                _section: str = "",
            ) -> None:
                nonlocal cur_texts, cur_len
                if not cur_texts:
                    return
                _emit_chunk(
                    body="\n\n".join(cur_texts),
                    page_start=_p_start,
                    page_end=_p_end,
                    char_offset=_offset,
                    section=_section,
                )
                cur_texts = []
                cur_len = 0

            for blk in group:
                blk_len = len(blk.text)

                # Atomic Markdown tables and fenced code blocks MUST NEVER be split mid-block.
                if blk.kind in ("table", "code"):
                    if cur_texts and cur_len + 2 + blk_len <= chunk_size:
                        cur_texts.append(blk.text)
                        cur_len += 2 + blk_len
                        cur_page_end = max(cur_page_end, blk.page_number)
                    elif cur_texts and len(cur_texts) == 1 and cur_texts[0].startswith("#"):
                        # Keep heading attached to its immediately following table/code block
                        cur_texts.append(blk.text)
                        cur_len += 2 + blk_len
                        cur_page_end = max(cur_page_end, blk.page_number)
                        _flush_current(
                            _p_start=cur_page_start,
                            _p_end=cur_page_end,
                            _offset=cur_offset,
                            _section=sec_name,
                        )
                    else:
                        _flush_current(
                            _p_start=cur_page_start,
                            _p_end=cur_page_end,
                            _offset=cur_offset,
                            _section=sec_name,
                        )
                        _emit_chunk(
                            body=blk.text,
                            page_start=blk.page_number,
                            page_end=blk.page_number,
                            char_offset=blk.char_offset,
                            section=sec_name,
                        )
                    continue

                # Oversized paragraph exceeding chunk_size -> split with overlap ONLY within this section
                if blk_len > chunk_size:
                    _flush_current(
                        _p_start=cur_page_start,
                        _p_end=cur_page_end,
                        _offset=cur_offset,
                        _section=sec_name,
                    )
                    for piece_text, piece_offset in _split_oversized_text_with_overlap(
                        blk.text,
                        base_offset=blk.char_offset,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    ):
                        _emit_chunk(
                            body=piece_text,
                            page_start=blk.page_number,
                            page_end=blk.page_number,
                            char_offset=piece_offset,
                            section=sec_name,
                        )
                    continue

                if not cur_texts:
                    cur_texts = [blk.text]
                    cur_len = blk_len
                    cur_page_start = blk.page_number
                    cur_page_end = blk.page_number
                    cur_offset = blk.char_offset
                elif cur_len + 2 + blk_len <= chunk_size:
                    cur_texts.append(blk.text)
                    cur_len += 2 + blk_len
                    cur_page_end = max(cur_page_end, blk.page_number)
                else:
                    # Section exceeded chunk_size: flush and carry ~10-15% overlap tail into next chunk
                    prev_joined = "\n\n".join(cur_texts)
                    _flush_current(
                        _p_start=cur_page_start,
                        _p_end=cur_page_end,
                        _offset=cur_offset,
                        _section=sec_name,
                    )
                    overlap_prefix = (
                        prev_joined[-chunk_overlap:].lstrip()
                        if chunk_overlap > 0 and len(prev_joined) > chunk_overlap
                        else ""
                    )
                    if overlap_prefix and len(overlap_prefix) + 2 + blk_len <= chunk_size:
                        cur_texts = [overlap_prefix, blk.text]
                        cur_len = len(overlap_prefix) + 2 + blk_len
                    else:
                        cur_texts = [blk.text]
                        cur_len = blk_len
                    cur_page_start = blk.page_number
                    cur_page_end = blk.page_number
                    cur_offset = blk.char_offset

            _flush_current(
                _p_start=cur_page_start,
                _p_end=cur_page_end,
                _offset=cur_offset,
                _section=sec_name,
            )

        return chunks

    # Path B: Plain-text multi-page PDF / DOCX / TXT without explicit Markdown structures.
    # Preserves accurate page_start..page_end tracking and prepends contextual breadcrumb headers.
    buffer_parts: list[str] = []
    span_starts: list[int] = []
    span_pages: list[int] = []
    span_sections: list[str] = []
    for idx_p, (page_num, page_text, page_off) in enumerate(non_empty_pages):
        if idx_p > 0:
            buffer_parts.append("\n\n")
        span_starts.append(page_off)
        span_pages.append(page_num)
        span_sections.append(_infer_slide_or_page_heading(page_text, fallback=f"Page {page_num}"))
        buffer_parts.append(page_text)

    full_text = "".join(buffer_parts)
    if not full_text.strip():
        return []

    def _span_idx_for_offset(offset: int) -> int:
        i_span = bisect.bisect_right(span_starts, offset) - 1
        return max(0, min(i_span, len(span_pages) - 1))

    step = chunk_size - chunk_overlap
    total_len = len(full_text)
    start = 0

    while start < total_len:
        end = min(start + chunk_size, total_len)
        window = full_text[start:end]
        stripped = window.strip()
        if stripped:
            leading_ws = len(window) - len(window.lstrip())
            trailing_ws = len(window) - len(window.rstrip())
            actual_start = start + leading_ws
            actual_end = end - trailing_ws

            s_idx = _span_idx_for_offset(actual_start)
            e_idx = _span_idx_for_offset(max(actual_start, actual_end - 1))
            page_start = span_pages[s_idx]
            page_end = max(page_start, span_pages[e_idx])
            _emit_chunk(
                body=stripped,
                page_start=page_start,
                page_end=page_end,
                char_offset=actual_start,
                section=span_sections[s_idx],
            )
        if end >= total_len:
            break
        start += step

    return chunks


@dataclass(frozen=True)
class _CachedDocRow:
    """In-memory snapshot of one row from SQLite `documents` for O(1) stat-cache pre-filtering."""

    rel_path: str
    file_sha256: str
    mtime_ns: int
    file_size_bytes: int
    subject: str
    doc_type: DocType
    page_count: int


@dataclass
class _ParsedCandidate:
    """Result of parallel hash + extraction + chunking for one file before bulk DB commit."""

    entry: ScannedFileEntry
    subject: str
    doc_type: DocType
    file_sha256: str
    page_count: int
    chunks: list[DocumentChunk]
    status: str  # "parsed" | "skipped_sha_unchanged" | "error"
    error: str | None = None


class VaultIngestor:
    """Vault-jailed, high-throughput incremental page-aware document ingestor backed by SQLite WAL."""

    def __init__(
        self,
        vault_root: Path | str,
        db_path: Path | str,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        max_workers: int | None = None,
        file_batch_size: int = DEFAULT_FILE_BATCH_SIZE,
    ) -> None:
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1; got {chunk_size}.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(f"chunk_overlap must satisfy 0 <= overlap < chunk_size; got {chunk_overlap}.")
        if file_batch_size < 1:
            raise ValueError(f"file_batch_size must be >= 1; got {file_batch_size}.")
        self.vault = VaultJail(vault_root)
        self.db_path = Path(db_path).resolve()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_workers = (
            max(1, min(8, max_workers))
            if max_workers is not None
            else min(8, max(2, os.cpu_count() or 2))
        )
        self.file_batch_size = file_batch_size

    def _ensure_stat_schema(self) -> None:
        """Ensure legacy SQLite databases have the `mtime_ns` column before reading/writing."""
        conn = connect_rw(self.db_path)
        try:
            ensure_documents_stat_columns(conn)
            conn.commit()
        finally:
            conn.close()

    def _preload_cached_documents(self) -> dict[str, _CachedDocRow]:
        """Load all indexed documents into an in-memory dict in ONE bulk read-only SQLite SELECT."""
        if not self.db_path.is_file():
            return {}
        conn = connect_ro(self.db_path)
        try:
            cols = {
                str(row[1]).lower()
                for row in conn.execute("PRAGMA table_info(documents);").fetchall()
            }
            has_mtime = "mtime_ns" in cols
            query = (
                "SELECT vault_rel_path, file_sha256, mtime_ns, file_size_bytes, "
                "subject, doc_type, page_count FROM documents"
                if has_mtime
                else "SELECT vault_rel_path, file_sha256, 0 AS mtime_ns, file_size_bytes, "
                "subject, doc_type, page_count FROM documents"
            )
            rows = conn.execute(query).fetchall()
        except sqlite3.Error:
            return {}
        finally:
            conn.close()

        cached: dict[str, _CachedDocRow] = {}
        for row in rows:
            rel_path = str(row["vault_rel_path"])
            cached[rel_path] = _CachedDocRow(
                rel_path=rel_path,
                file_sha256=str(row["file_sha256"]),
                mtime_ns=int(row["mtime_ns"] or 0),
                file_size_bytes=int(row["file_size_bytes"] or 0),
                subject=str(row["subject"]),
                doc_type=row["doc_type"],
                page_count=int(row["page_count"] or 0),
            )
        return cached

    def _lookup_cached_by_rel_path(self, rel_path: str) -> _CachedDocRow | None:
        """Check SQLite documents strictly read-only by vault_rel_path for fast single-file stat-cache skip."""
        if not self.db_path.is_file():
            return None
        conn = connect_ro(self.db_path)
        try:
            cols = {
                str(row[1]).lower()
                for row in conn.execute("PRAGMA table_info(documents);").fetchall()
            }
            has_mtime = "mtime_ns" in cols
            query = (
                "SELECT vault_rel_path, file_sha256, mtime_ns, file_size_bytes, "
                "subject, doc_type, page_count FROM documents WHERE vault_rel_path = ?"
                if has_mtime
                else "SELECT vault_rel_path, file_sha256, 0 AS mtime_ns, file_size_bytes, "
                "subject, doc_type, page_count FROM documents WHERE vault_rel_path = ?"
            )
            row = conn.execute(query, (rel_path,)).fetchone()
        except sqlite3.Error:
            return None
        finally:
            conn.close()
        if row is None:
            return None
        return _CachedDocRow(
            rel_path=str(row["vault_rel_path"]),
            file_sha256=str(row["file_sha256"]),
            mtime_ns=int(row["mtime_ns"] or 0),
            file_size_bytes=int(row["file_size_bytes"] or 0),
            subject=str(row["subject"]),
            doc_type=row["doc_type"],
            page_count=int(row["page_count"] or 0),
        )

    def _lookup_existing_unchanged(
        self,
        *,
        file_sha256: str,
        rel_path: str,
        subject: str,
    ) -> sqlite3.Row | None:
        """Check SQLite documents strictly read-only to skip already-indexed unchanged files."""
        conn = connect_ro(self.db_path)
        try:
            row = conn.execute(
                """
                SELECT file_sha256, vault_rel_path, subject, doc_type, page_count
                FROM documents
                WHERE file_sha256 = ? AND vault_rel_path = ? AND subject = ? AND page_count > 0
                """,
                (file_sha256, rel_path, subject),
            ).fetchone()
        finally:
            conn.close()
        return row

    def _upsert_document_metadata(
        self,
        *,
        file_sha256: str,
        rel_path: str,
        filename: str,
        subject: str,
        doc_type: DocType,
        page_count: int,
        file_size_bytes: int,
        mtime_ns: int = 0,
    ) -> str | None:
        """Upsert documents row in SQLite WAL; returns previous_sha256 if rel_path was superseded."""
        conn = connect_rw(self.db_path, bulk=True)
        try:
            ensure_documents_stat_columns(conn)
            prev_map = self._bulk_upsert_documents_on_conn(
                conn,
                [
                    (
                        file_sha256,
                        rel_path,
                        filename,
                        subject,
                        doc_type,
                        page_count,
                        file_size_bytes,
                        max(0, int(mtime_ns)),
                    )
                ],
                touch_updates=[],
            )
            conn.commit()
            return prev_map.get(rel_path)
        finally:
            conn.close()

    def _bulk_upsert_documents_on_conn(
        self,
        conn: sqlite3.Connection,
        rows: Sequence[tuple[str, str, str, str, DocType, int, int, int]],
        *,
        touch_updates: Sequence[tuple[int, int, str]],
    ) -> dict[str, str | None]:
        """Upsert a batch of documents in ONE SQLite WAL transaction using `executemany`.

        Each row tuple is:
            (file_sha256, rel_path, filename, subject, doc_type, page_count, file_size_bytes, mtime_ns)
        Returns mapping `rel_path -> previous_sha256` for any superseded paths.
        """
        previous_by_rel: dict[str, str | None] = {}

        if touch_updates:
            conn.executemany(
                """
                UPDATE documents
                SET mtime_ns = ?,
                    file_size_bytes = ?,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE file_sha256 = ?
                """,
                touch_updates,
            )

        if not rows:
            return previous_by_rel

        # Handle modified files at an existing vault_rel_path without violating UNIQUE or ON DELETE RESTRICT.
        for file_sha256, rel_path, *_rest in rows:
            prior_at_path = conn.execute(
                "SELECT file_sha256 FROM documents WHERE vault_rel_path = ? AND file_sha256 != ?",
                (rel_path, file_sha256),
            ).fetchone()
            if prior_at_path is not None:
                previous_sha256 = str(prior_at_path["file_sha256"])
                previous_by_rel[rel_path] = previous_sha256
                has_ops = conn.execute(
                    "SELECT 1 FROM file_ops_log WHERE file_sha256 = ? LIMIT 1",
                    (previous_sha256,),
                ).fetchone()
                if has_ops is None:
                    conn.execute("DELETE FROM documents WHERE file_sha256 = ?", (previous_sha256,))
                else:
                    superseded_path = f"_superseded/{previous_sha256[:16]}/{rel_path}"
                    conn.execute(
                        """
                        UPDATE documents
                        SET vault_rel_path = ?, is_archived = 1,
                            updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                        WHERE file_sha256 = ?
                        """,
                        (superseded_path, previous_sha256),
                    )
            else:
                previous_by_rel[rel_path] = None

        upsert_params = [
            (
                file_sha256,
                rel_path,
                filename,
                subject,
                doc_type,
                page_count,
                file_size_bytes,
                mtime_ns,
                1 if rel_path.startswith("_archive/") else 0,
            )
            for (
                file_sha256,
                rel_path,
                filename,
                subject,
                doc_type,
                page_count,
                file_size_bytes,
                mtime_ns,
            ) in rows
        ]

        conn.executemany(
            """
            INSERT INTO documents (
                file_sha256,
                vault_rel_path,
                filename,
                subject,
                doc_type,
                page_count,
                file_size_bytes,
                mtime_ns,
                is_archived
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(file_sha256) DO UPDATE SET
                vault_rel_path = excluded.vault_rel_path,
                filename = excluded.filename,
                subject = excluded.subject,
                doc_type = excluded.doc_type,
                page_count = excluded.page_count,
                file_size_bytes = excluded.file_size_bytes,
                mtime_ns = excluded.mtime_ns,
                is_archived = excluded.is_archived,
                updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
            """,
            upsert_params,
        )
        return previous_by_rel

    def _parse_candidate_worker(
        self,
        entry: ScannedFileEntry,
        *,
        subject_override: str | None,
        cached: _CachedDocRow | None,
        force: bool,
        cancel_event: threading.Event | None,
    ) -> _ParsedCandidate | None:
        """Worker-pool task: compute SHA-256, check SHA fallback cache, extract pages, and chunk."""
        if cancel_event is not None and cancel_event.is_set():
            return None

        target_subject = infer_subject_from_rel_path(entry.rel_path, explicit_subject=subject_override)
        doc_type = infer_doc_type_from_rel_path(entry.rel_path)

        try:
            file_sha256 = compute_sha256(entry.abs_path)
        except UNREADABLE_DOCUMENT_ERRORS as exc:
            reason = format_unreadable_file_reason(exc)
            logger.warning("Skipping unreadable file '%s' during hashing: %s", entry.rel_path, reason)
            return _ParsedCandidate(
                entry=entry,
                subject=target_subject,
                doc_type=doc_type,
                file_sha256="0" * 64,
                page_count=0,
                chunks=[],
                status="error",
                error=reason,
            )

        # Fallback SHA-256 skip when mtime/size changed or legacy DB row had mtime_ns == 0.
        if (
            not force
            and cached is not None
            and cached.file_sha256 == file_sha256
            and cached.subject == target_subject
            and cached.page_count > 0
        ):
            return _ParsedCandidate(
                entry=entry,
                subject=target_subject,
                doc_type=doc_type,
                file_sha256=file_sha256,
                page_count=cached.page_count,
                chunks=[],
                status="skipped_sha_unchanged",
            )

        if cancel_event is not None and cancel_event.is_set():
            return None

        try:
            pages = extract_pages(entry.abs_path)
        except UNREADABLE_DOCUMENT_ERRORS as exc:
            reason = format_unreadable_file_reason(exc)
            logger.warning("Skipping unreadable/malformed document '%s': %s", entry.rel_path, reason)
            return _ParsedCandidate(
                entry=entry,
                subject=target_subject,
                doc_type=doc_type,
                file_sha256=file_sha256,
                page_count=0,
                chunks=[],
                status="error",
                error=reason,
            )

        page_count = max(1, len(pages)) if pages else 0
        chunks = chunk_pages(
            pages,
            file_sha256=file_sha256,
            rel_path=entry.rel_path,
            subject=target_subject,
            doc_type=doc_type,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        return _ParsedCandidate(
            entry=entry,
            subject=target_subject,
            doc_type=doc_type,
            file_sha256=file_sha256,
            page_count=page_count,
            chunks=chunks,
            status="parsed",
        )

    def ingest_file(
        self,
        rel_path: str,
        *,
        subject: str | None = None,
        force: bool = False,
    ) -> IngestionFileResult:
        """Ingest a single Vault-jailed file incrementally without mutating Vault files."""
        resolved = self.vault.resolve_path(rel_path)
        norm_rel = self.vault.to_rel_path(resolved)
        if not resolved.is_file():
            raise FileNotFoundError(f"File not found inside Vault: {norm_rel}")

        target_subject = infer_subject_from_rel_path(norm_rel, explicit_subject=subject)
        doc_type = infer_doc_type_from_rel_path(norm_rel)

        if resolved.suffix.lower() not in SUPPORTED_EXTENSIONS:
            file_sha256 = compute_sha256(resolved)
            return IngestionFileResult(
                rel_path=norm_rel,
                file_sha256=file_sha256,
                subject=target_subject,
                doc_type=doc_type,
                page_count=0,
                status="unsupported",
                chunks=[],
            )

        st = resolved.stat()
        file_size_bytes = int(st.st_size)
        mtime_ns = int(st.st_mtime_ns)

        # Fast stat-cache pre-filter: skip without opening/hashing when (mtime_ns, file_size) match.
        if not force:
            cached = self._lookup_cached_by_rel_path(norm_rel)
            if (
                cached is not None
                and cached.mtime_ns > 0
                and cached.mtime_ns == mtime_ns
                and cached.file_size_bytes == file_size_bytes
                and cached.subject == target_subject
                and cached.page_count > 0
            ):
                return IngestionFileResult(
                    rel_path=norm_rel,
                    file_sha256=cached.file_sha256,
                    subject=target_subject,
                    doc_type=doc_type,
                    page_count=cached.page_count,
                    status="skipped_unchanged",
                    chunks=[],
                )

        file_sha256 = compute_sha256(resolved)

        if not force:
            unchanged = self._lookup_existing_unchanged(
                file_sha256=file_sha256,
                rel_path=norm_rel,
                subject=target_subject,
            )
            if unchanged is not None:
                # Opportunistically persist mtime_ns so subsequent scans hit stat-cache in microseconds.
                conn = connect_rw(self.db_path, bulk=True)
                try:
                    ensure_documents_stat_columns(conn)
                    conn.execute(
                        "UPDATE documents SET mtime_ns = ?, file_size_bytes = ? WHERE file_sha256 = ?",
                        (mtime_ns, file_size_bytes, file_sha256),
                    )
                    conn.commit()
                finally:
                    conn.close()
                return IngestionFileResult(
                    rel_path=norm_rel,
                    file_sha256=file_sha256,
                    subject=target_subject,
                    doc_type=doc_type,
                    page_count=int(unchanged["page_count"]),
                    status="skipped_unchanged",
                    chunks=[],
                )

        try:
            pages = extract_pages(resolved)
        except UNREADABLE_DOCUMENT_ERRORS as exc:
            reason = format_unreadable_file_reason(exc)
            logger.warning("Skipping unreadable/malformed document '%s': %s", norm_rel, reason)
            return IngestionFileResult(
                rel_path=norm_rel,
                file_sha256=file_sha256,
                subject=target_subject,
                doc_type=doc_type,
                page_count=0,
                status="empty",
                chunks=[],
                error=reason,
            )
        page_count = max(1, len(pages)) if pages else 0
        chunks = chunk_pages(
            pages,
            file_sha256=file_sha256,
            rel_path=norm_rel,
            subject=target_subject,
            doc_type=doc_type,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        previous_sha256 = self._upsert_document_metadata(
            file_sha256=file_sha256,
            rel_path=norm_rel,
            filename=resolved.name,
            subject=target_subject,
            doc_type=doc_type,
            page_count=page_count,
            file_size_bytes=file_size_bytes,
            mtime_ns=mtime_ns,
        )

        if not chunks:
            status = "empty"
        elif previous_sha256 is not None:
            status = "reindexed"
        else:
            status = "indexed"

        return IngestionFileResult(
            rel_path=norm_rel,
            file_sha256=file_sha256,
            previous_sha256=previous_sha256,
            subject=target_subject,
            doc_type=doc_type,
            page_count=page_count,
            status=status,
            chunks=chunks,
        )

    def ingest_vault(
        self,
        *,
        subject: str | None = None,
        include_archive: bool = False,
        force: bool = False,
        cancel_event: threading.Event | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        on_batch_chunks: Callable[[list[DocumentChunk], list[str]], int] | None = None,
        collect_results: bool = True,
    ) -> IngestionSummary:
        """High-throughput Vault ingestion with pruning, stat-cache skip, parallel parsing, and bulk commits."""
        if not self.vault.vault_root.is_dir():
            return IngestionSummary(
                indexed_count=0,
                reindexed_count=0,
                skipped_count=0,
                empty_count=0,
                total_chunks=0,
                pruned_dirs_count=0,
                ignored_unsupported_count=0,
                cancelled=False,
                files=[],
            )

        exclude_top = frozenset() if include_archive else frozenset({"_archive"})
        scan = scan_directory_fast(
            self.vault.vault_root,
            allowed_extensions=SUPPORTED_EXTENSIONS,
            exclude_top_dirs=exclude_top,
        )
        entries = scan.files
        total_files = len(entries)

        if on_progress is not None:
            on_progress(
                {
                    "processed_files": 0,
                    "total_files": total_files,
                    "indexed_files": 0,
                    "reindexed_files": 0,
                    "skipped_files": 0,
                    "empty_files": 0,
                    "pruned_dirs_count": scan.pruned_dirs_count,
                    "ignored_unsupported_count": scan.ignored_unsupported_count,
                    "chunks_created": 0,
                    "current_file": "",
                    "skipped_errors": [],
                }
            )

        if not entries:
            return IngestionSummary(
                indexed_count=0,
                reindexed_count=0,
                skipped_count=0,
                empty_count=0,
                total_chunks=0,
                pruned_dirs_count=scan.pruned_dirs_count,
                ignored_unsupported_count=scan.ignored_unsupported_count,
                cancelled=bool(cancel_event and cancel_event.is_set()),
                files=[],
            )

        # Ensure backward-compatible schema migration once before bulk read/write.
        self._ensure_stat_schema()
        cached_by_rel = self._preload_cached_documents()

        results: list[IngestionFileResult] = []
        skipped_errors: list[SkippedFileError] = []
        indexed_count = 0
        reindexed_count = 0
        skipped_count = 0
        empty_count = 0
        total_chunks = 0
        processed_files = 0
        cancelled = False

        # Pass 1: Microsecond stat-cache pre-filter (ZERO file opens / ZERO SHA-256 / ZERO parsers).
        to_parse: list[ScannedFileEntry] = []
        for entry in entries:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break

            target_subject = infer_subject_from_rel_path(entry.rel_path, explicit_subject=subject)
            doc_type = infer_doc_type_from_rel_path(entry.rel_path)
            cached = cached_by_rel.get(entry.rel_path)

            if (
                not force
                and cached is not None
                and cached.mtime_ns > 0
                and cached.mtime_ns == entry.mtime_ns
                and cached.file_size_bytes == entry.size_bytes
                and cached.subject == target_subject
                and cached.page_count > 0
            ):
                skipped_count += 1
                processed_files += 1
                if collect_results:
                    results.append(
                        IngestionFileResult(
                            rel_path=entry.rel_path,
                            file_sha256=cached.file_sha256,
                            subject=target_subject,
                            doc_type=doc_type,
                            page_count=cached.page_count,
                            status="skipped_unchanged",
                            chunks=[],
                        )
                    )
                continue

            to_parse.append(entry)

        if on_progress is not None and processed_files > 0:
            on_progress(
                {
                    "processed_files": processed_files,
                    "total_files": total_files,
                    "indexed_files": indexed_count,
                    "reindexed_files": reindexed_count,
                    "skipped_files": skipped_count,
                    "empty_files": empty_count,
                    "pruned_dirs_count": scan.pruned_dirs_count,
                    "ignored_unsupported_count": scan.ignored_unsupported_count,
                    "chunks_created": total_chunks,
                    "current_file": to_parse[0].rel_path if to_parse else "",
                    "skipped_errors": [err.model_dump() for err in skipped_errors],
                }
            )

        if cancelled or not to_parse:
            return IngestionSummary(
                indexed_count=indexed_count,
                reindexed_count=reindexed_count,
                skipped_count=skipped_count,
                empty_count=empty_count,
                total_chunks=total_chunks,
                pruned_dirs_count=scan.pruned_dirs_count,
                ignored_unsupported_count=scan.ignored_unsupported_count,
                cancelled=cancelled,
                files=results,
                skipped_errors=skipped_errors,
            )

        # Pass 2: Parallel document parsing in bounded waves + bulk SQLite WAL transactions + streaming LanceDB flush.
        conn = connect_rw(self.db_path, bulk=True)
        try:
            ensure_documents_stat_columns(conn)
            worker_count = min(self.max_workers, max(1, len(to_parse)))
            with ThreadPoolExecutor(
                max_workers=worker_count,
                thread_name_prefix="sdesk-ingest",
            ) as executor:
                for batch_start in range(0, len(to_parse), self.file_batch_size):
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        break

                    wave = to_parse[batch_start : batch_start + self.file_batch_size]
                    futures = [
                        executor.submit(
                            self._parse_candidate_worker,
                            entry,
                            subject_override=subject,
                            cached=cached_by_rel.get(entry.rel_path),
                            force=force,
                            cancel_event=cancel_event,
                        )
                        for entry in wave
                    ]

                    parsed_wave: list[_ParsedCandidate] = []
                    for fut in futures:
                        candidate = fut.result()
                        if candidate is None:
                            cancelled = True
                            continue
                        parsed_wave.append(candidate)

                    if not parsed_wave:
                        continue

                    db_upsert_rows: list[tuple[str, str, str, str, DocType, int, int, int]] = []
                    touch_updates: list[tuple[int, int, str]] = []
                    parsed_ok: list[_ParsedCandidate] = []

                    for cand in parsed_wave:
                        if cand.status == "skipped_sha_unchanged":
                            touch_updates.append(
                                (cand.entry.mtime_ns, cand.entry.size_bytes, cand.file_sha256)
                            )
                            skipped_count += 1
                            processed_files += 1
                            if collect_results:
                                results.append(
                                    IngestionFileResult(
                                        rel_path=cand.entry.rel_path,
                                        file_sha256=cand.file_sha256,
                                        subject=cand.subject,
                                        doc_type=cand.doc_type,
                                        page_count=cand.page_count,
                                        status="skipped_unchanged",
                                        chunks=[],
                                    )
                                )
                        elif cand.status == "error":
                            reason = cand.error or "Unreadable document"
                            skipped_errors.append(SkippedFileError(path=cand.entry.rel_path, reason=reason))
                            empty_count += 1
                            processed_files += 1
                            if collect_results:
                                results.append(
                                    IngestionFileResult(
                                        rel_path=cand.entry.rel_path,
                                        file_sha256=cand.file_sha256,
                                        subject=cand.subject,
                                        doc_type=cand.doc_type,
                                        page_count=0,
                                        status="empty",
                                        chunks=[],
                                        error=reason,
                                    )
                                )
                        else:
                            parsed_ok.append(cand)
                            db_upsert_rows.append(
                                (
                                    cand.file_sha256,
                                    cand.entry.rel_path,
                                    cand.entry.abs_path.name,
                                    cand.subject,
                                    cand.doc_type,
                                    cand.page_count,
                                    cand.entry.size_bytes,
                                    cand.entry.mtime_ns,
                                )
                            )

                    previous_by_rel = self._bulk_upsert_documents_on_conn(
                        conn,
                        db_upsert_rows,
                        touch_updates=touch_updates,
                    )
                    conn.commit()

                    wave_chunks: list[DocumentChunk] = []
                    wave_prev_shas: list[str] = []
                    last_rel = parsed_wave[-1].entry.rel_path

                    for cand in parsed_ok:
                        prev_sha = previous_by_rel.get(cand.entry.rel_path)
                        if prev_sha is not None:
                            wave_prev_shas.append(prev_sha)
                        if not cand.chunks:
                            status_val = "empty"
                            empty_count += 1
                        elif prev_sha is not None:
                            status_val = "reindexed"
                            reindexed_count += 1
                        else:
                            status_val = "indexed"
                            indexed_count += 1

                        total_chunks += len(cand.chunks)
                        processed_files += 1
                        if cand.chunks:
                            wave_chunks.extend(cand.chunks)

                        if collect_results:
                            results.append(
                                IngestionFileResult(
                                    rel_path=cand.entry.rel_path,
                                    file_sha256=cand.file_sha256,
                                    previous_sha256=prev_sha,
                                    subject=cand.subject,
                                    doc_type=cand.doc_type,
                                    page_count=cand.page_count,
                                    status=status_val,
                                    chunks=cand.chunks,
                                )
                            )

                    if on_batch_chunks is not None and (wave_chunks or wave_prev_shas):
                        on_batch_chunks(wave_chunks, wave_prev_shas)

                    if on_progress is not None:
                        on_progress(
                            {
                                "processed_files": processed_files,
                                "total_files": total_files,
                                "indexed_files": indexed_count,
                                "reindexed_files": reindexed_count,
                                "skipped_files": skipped_count,
                                "empty_files": empty_count,
                                "pruned_dirs_count": scan.pruned_dirs_count,
                                "ignored_unsupported_count": scan.ignored_unsupported_count,
                                "chunks_created": total_chunks,
                                "current_file": last_rel,
                                "skipped_errors": [err.model_dump() for err in skipped_errors],
                            }
                        )
        finally:
            conn.close()

        return IngestionSummary(
            indexed_count=indexed_count,
            reindexed_count=reindexed_count,
            skipped_count=skipped_count,
            empty_count=empty_count,
            total_chunks=total_chunks,
            pruned_dirs_count=scan.pruned_dirs_count,
            ignored_unsupported_count=scan.ignored_unsupported_count,
            cancelled=cancelled,
            files=results,
            skipped_errors=skipped_errors,
        )
