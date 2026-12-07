"""Page-aware document ingestion and deterministic chunking inside the Vault.

Binding contracts:
- docs/ARCHITECTURE.md Sections 1.2, 3, 6 (100% offline, CPU-only, Vault-jail read-only)
- docs/SCHEMAS.md Sections 1-3 (SQLite WAL documents table, LanceDB document_chunks metadata)
- plans/milestone-2-local-rag.md Slice 10
"""

from __future__ import annotations

import bisect
import re
import sqlite3
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import pymupdf

from scholardesk.db import connect_ro, connect_rw
from scholardesk.rag_schemas import DocumentChunk, IngestionFileResult, IngestionSummary
from scholardesk.schemas import DocType
from scholardesk.vault import VaultJail, VaultJailViolation, compute_sha256

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".md", ".txt"})
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120
DEFAULT_FALLBACK_SUBJECT = "general"

_DOC_TYPE_PATTERNS: tuple[tuple[DocType, re.Pattern[str]], ...] = (
    ("syllabus", re.compile(r"(?:^|[/_.\-\s])syllabus(?:$|[/_.\-\s])", re.IGNORECASE)),
    ("lecture", re.compile(r"(?:^|[/_.\-\s])(?:lectures?|lec\d*)(?:$|[/_.\-\s])", re.IGNORECASE)),
    ("assignment", re.compile(r"(?:^|[/_.\-\s])(?:assignments?|homework|hw\d*|lab\d*)(?:$|[/_.\-\s])", re.IGNORECASE)),
    ("textbook", re.compile(r"(?:^|[/_.\-\s])(?:textbooks?|books?)(?:$|[/_.\-\s])", re.IGNORECASE)),
    ("paper", re.compile(r"(?:^|[/_.\-\s])papers?(?:$|[/_.\-\s])", re.IGNORECASE)),
    ("notes", re.compile(r"(?:^|[/_.\-\s])notes?(?:$|[/_.\-\s])", re.IGNORECASE)),
)


def infer_subject_from_rel_path(rel_path: str, *, explicit_subject: str | None = None) -> str:
    """Derive subject from explicit override, top-level Vault folder, or 'general' fallback."""
    if explicit_subject is not None and explicit_subject.strip():
        return explicit_subject.strip()[:64]

    normalized = rel_path.replace("\\", "/").strip("/")
    parts = [part for part in normalized.split("/") if part and part != "."]
    if len(parts) <= 1:
        return DEFAULT_FALLBACK_SUBJECT

    top_folder = parts[0].strip()
    if not top_folder or top_folder.startswith(".") or top_folder.lower() in ("inbox", "_archive"):
        return DEFAULT_FALLBACK_SUBJECT
    return top_folder[:64]


def infer_doc_type_from_rel_path(rel_path: str) -> DocType:
    """Deterministically infer a valid DocType from a normalized Vault-relative path."""
    normalized = rel_path.replace("\\", "/")
    for doc_type, pattern in _DOC_TYPE_PATTERNS:
        if pattern.search(normalized):
            return doc_type
    return "other"


def extract_pages(path: Path) -> list[tuple[int, str]]:
    """Extract 1-based (page_number, normalized_text) tuples strictly read-only."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension '{suffix}' for ingestion: {path.name}")

    if suffix == ".pdf":
        pages: list[tuple[int, str]] = []
        with pymupdf.open(str(path)) as doc:
            for page_idx, page in enumerate(doc, start=1):
                raw_text = str(page.get_text("text"))
                normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
                pages.append((page_idx, normalized))
        return pages

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        raw_text = handle.read()
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    return [(1, normalized)]


def chunk_pages(
    pages: Sequence[tuple[int, str]],
    *,
    file_sha256: str,
    rel_path: str,
    subject: str,
    doc_type: DocType = "other",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Deterministically chunk page-indexed text while tracking exact page spans and char offsets."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1; got {chunk_size}.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(f"chunk_overlap must satisfy 0 <= overlap < chunk_size; got {chunk_overlap}.")

    # Concatenate non-empty pages into a unified buffer while recording exact page spans.
    buffer_parts: list[str] = []
    span_starts: list[int] = []
    span_pages: list[int] = []
    cursor = 0

    for page_num, page_text in pages:
        if page_num < 1:
            raise ValueError(f"Page numbers must be >= 1; got {page_num}.")
        if not page_text or not page_text.strip():
            continue
        if buffer_parts:
            buffer_parts.append("\n\n")
            cursor += 2
        span_starts.append(cursor)
        span_pages.append(page_num)
        buffer_parts.append(page_text)
        cursor += len(page_text)

    full_text = "".join(buffer_parts)
    if not full_text.strip():
        return []

    def _page_for_offset(offset: int) -> int:
        idx = bisect.bisect_right(span_starts, offset) - 1
        idx = max(0, min(idx, len(span_pages) - 1))
        return span_pages[idx]

    filename = PurePosixPath(rel_path.replace("\\", "/")).name
    step = chunk_size - chunk_overlap
    total_len = len(full_text)
    chunks: list[DocumentChunk] = []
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

            page_start = _page_for_offset(actual_start)
            page_end = max(page_start, _page_for_offset(max(actual_start, actual_end - 1)))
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
                    page_end=page_end,
                    chunk_index=chunk_index,
                    char_offset=actual_start,
                    text=stripped,
                )
            )
        if end >= total_len:
            break
        start += step

    return chunks


class VaultIngestor:
    """Vault-jailed, incremental page-aware document ingestor backed by SQLite WAL."""

    def __init__(
        self,
        vault_root: Path | str,
        db_path: Path | str,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1; got {chunk_size}.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(f"chunk_overlap must satisfy 0 <= overlap < chunk_size; got {chunk_overlap}.")
        self.vault = VaultJail(vault_root)
        self.db_path = Path(db_path).resolve()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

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
    ) -> str | None:
        """Upsert documents row in SQLite WAL; returns previous_sha256 if rel_path was superseded."""
        is_archived = 1 if rel_path.startswith("_archive/") else 0
        previous_sha256: str | None = None

        conn = connect_rw(self.db_path)
        try:
            # Handle modified file at the same vault_rel_path without violating UNIQUE or ON DELETE RESTRICT.
            prior_at_path = conn.execute(
                "SELECT file_sha256 FROM documents WHERE vault_rel_path = ? AND file_sha256 != ?",
                (rel_path, file_sha256),
            ).fetchone()
            if prior_at_path is not None:
                previous_sha256 = str(prior_at_path["file_sha256"])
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

            existing_sha = conn.execute(
                "SELECT 1 FROM documents WHERE file_sha256 = ?",
                (file_sha256,),
            ).fetchone()
            if existing_sha is not None:
                conn.execute(
                    """
                    UPDATE documents
                    SET vault_rel_path = ?,
                        filename = ?,
                        subject = ?,
                        doc_type = ?,
                        page_count = ?,
                        file_size_bytes = ?,
                        is_archived = ?,
                        updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                    WHERE file_sha256 = ?
                    """,
                    (
                        rel_path,
                        filename,
                        subject,
                        doc_type,
                        page_count,
                        file_size_bytes,
                        is_archived,
                        file_sha256,
                    ),
                )
            else:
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
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        file_sha256,
                        rel_path,
                        filename,
                        subject,
                        doc_type,
                        page_count,
                        file_size_bytes,
                        is_archived,
                    ),
                )
            conn.commit()
        finally:
            conn.close()

        return previous_sha256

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

        file_sha256 = compute_sha256(resolved)
        target_subject = infer_subject_from_rel_path(norm_rel, explicit_subject=subject)
        doc_type = infer_doc_type_from_rel_path(norm_rel)

        if resolved.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return IngestionFileResult(
                rel_path=norm_rel,
                file_sha256=file_sha256,
                subject=target_subject,
                doc_type=doc_type,
                page_count=0,
                status="unsupported",
                chunks=[],
            )

        if not force:
            unchanged = self._lookup_existing_unchanged(
                file_sha256=file_sha256,
                rel_path=norm_rel,
                subject=target_subject,
            )
            if unchanged is not None:
                return IngestionFileResult(
                    rel_path=norm_rel,
                    file_sha256=file_sha256,
                    subject=target_subject,
                    doc_type=doc_type,
                    page_count=int(unchanged["page_count"]),
                    status="skipped_unchanged",
                    chunks=[],
                )

        pages = extract_pages(resolved)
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
            file_size_bytes=resolved.stat().st_size,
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
    ) -> IngestionSummary:
        """Scan and incrementally ingest all supported files inside the Vault."""
        if not self.vault.vault_root.is_dir():
            return IngestionSummary(
                indexed_count=0,
                reindexed_count=0,
                skipped_count=0,
                empty_count=0,
                total_chunks=0,
                files=[],
            )

        rel_paths: list[str] = []
        for path in sorted(self.vault.vault_root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            try:
                rel = self.vault.to_rel_path(path)
            except VaultJailViolation:
                continue
            parts = rel.split("/")
            if any(part.startswith(".") for part in parts):
                continue
            if not include_archive and parts[0] == "_archive":
                continue
            rel_paths.append(rel)

        results: list[IngestionFileResult] = []
        indexed_count = 0
        reindexed_count = 0
        skipped_count = 0
        empty_count = 0
        total_chunks = 0

        for rel in sorted(rel_paths):
            res = self.ingest_file(rel, subject=subject, force=force)
            results.append(res)
            total_chunks += len(res.chunks)
            if res.status == "indexed":
                indexed_count += 1
            elif res.status == "reindexed":
                reindexed_count += 1
            elif res.status == "skipped_unchanged":
                skipped_count += 1
            elif res.status == "empty":
                empty_count += 1

        return IngestionSummary(
            indexed_count=indexed_count,
            reindexed_count=reindexed_count,
            skipped_count=skipped_count,
            empty_count=empty_count,
            total_chunks=total_chunks,
            files=results,
        )
