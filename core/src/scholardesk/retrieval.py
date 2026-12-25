"""Local Hybrid Retrieval Engine: Embedded LanceDB + Pure-Python Okapi BM25 + RRF (k=60).

Binding contracts:
- docs/ARCHITECTURE.md Sections 1.2, 3, 6 (100% offline, CPU-only retrieval, storage outside Vault)
- docs/SCHEMAS.md Section 3 (LanceDB document_chunks schema & mandatory subject pre-filter)
- .agents/rules/security-and-eval.md Section 1 (SUBJECT_FILTER_REQUIRED, zero cross-subject leakage)
- plans/milestone-2-local-rag.md Slice 11
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import unicodedata
import urllib.error
import urllib.request
from collections import Counter, OrderedDict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import lancedb
import pyarrow as pa

from scholardesk.db import connect_ro, connect_rw
from scholardesk.llm_runtime import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    LlamaRuntimeError,
    UrlopenCallable,
    _default_urlopen,
    validate_loopback_url,
)
from scholardesk.rag_schemas import DocumentChunk, RetrievalHit
from scholardesk.schemas import DocType

DEFAULT_EMBEDDING_DIM = 1024
DEFAULT_RRF_K = 60
DEFAULT_W_VEC = 0.6
DEFAULT_W_BM25 = 0.4
DEFAULT_TABLE_NAME = "document_chunks"
DEFAULT_CANDIDATE_K = 20
DEFAULT_EMBEDDING_CACHE_SIZE = 256
DEFAULT_BM25_CACHE_SIZE = 32
DEFAULT_BRANCH_TIMEOUT_SECONDS = 15.0
DEFAULT_EMBED_BATCH_SIZE = 128
DEFAULT_LANCEDB_WRITE_BATCH_SIZE = 1000
DEFAULT_LANCEDB_DELETE_BATCH_SIZE = 200
ALL_VAULT_SUBJECT = "all"

_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
_FTS5_PRIMARY_WEIGHT = 1.0
_FTS5_KEYWORD_WEIGHT = 0.35


class SubjectFilterRequiredError(ValueError):
    """Ring-1 containment error raised when a retrieval query omits a non-empty subject filter."""

    code: str = "SUBJECT_FILTER_REQUIRED"

    def __init__(
        self,
        message: str = "A non-empty subject filter is mandatory for all hybrid retrieval queries.",
    ) -> None:
        super().__init__(message)


class Embedder(Protocol):
    """Pluggable offline embedding interface (default 1024-dim matching Qwen3-Embedding-0.6B)."""

    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def strip_vietnamese_diacritics(text: str) -> str:
    """Fold Vietnamese diacritics (including đ/Đ) into unaccented lowercase ASCII for dual FTS5/BM25."""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", replaced)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.casefold()


def tokenize_text(text: str) -> list[str]:
    """Extract normalized Unicode word tokens (handles Vietnamese diacritics and LaTeX identifiers)."""
    return _TOKEN_RE.findall(text.casefold())


def _tokenize_dual(text: str) -> list[str]:
    """Return accented tokens plus distinct unaccented equivalents for bilingual/Vietnamese matching."""
    accented = tokenize_text(text)
    unaccented = tokenize_text(strip_vietnamese_diacritics(text))
    combined = list(accented)
    for orig, folded in zip(accented, unaccented, strict=False):
        if folded and folded != orig:
            combined.append(folded)
    return combined


def _l2_normalize(vector: list[float]) -> list[float]:
    norm_sq = sum(val * val for val in vector)
    if norm_sq <= 0.0 or not math.isfinite(norm_sq):
        result = [0.0] * len(vector)
        if result:
            result[0] = 1.0
        return result
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return [float(val * inv_norm) for val in vector]


class DeterministicHashEmbedder:
    """Zero-network, deterministic L2-normalized feature-hashing embedder for fast offline retrieval/tests."""

    def __init__(self, dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        if dim < 1:
            raise ValueError(f"Embedding dimension must be >= 1; got {dim}.")
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        tokens = tokenize_text(text)
        if not tokens:
            vec = [0.0] * self.dim
            vec[0] = 1.0
            return vec

        # Combine accented + unaccented unigrams and bigrams via signed blake2b feature hashing.
        features: list[tuple[str, float]] = [(tok, 1.0) for tok in tokens]
        folded_tokens = tokenize_text(strip_vietnamese_diacritics(text))
        for orig, folded in zip(tokens, folded_tokens, strict=False):
            if folded and folded != orig:
                features.append((folded, 0.55))
        for idx in range(len(tokens) - 1):
            features.append((f"{tokens[idx]}::{tokens[idx + 1]}", 0.5))

        vec = [0.0] * self.dim
        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        return _l2_normalize(vec)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


def _extract_embedding_vector(parsed: Any) -> list[float]:
    """Parse llama-server /embedding JSON payloads into a flat float list."""
    raw: Any = None
    if isinstance(parsed, dict):
        if "embedding" in parsed:
            raw = parsed["embedding"]
        elif "data" in parsed and isinstance(parsed["data"], list) and parsed["data"]:
            first = parsed["data"][0]
            if isinstance(first, dict) and "embedding" in first:
                raw = first["embedding"]
    elif isinstance(parsed, list) and parsed:
        first = parsed[0]
        if isinstance(first, dict) and "embedding" in first:
            raw = first["embedding"]

    # Newer llama-server builds may wrap token/sequence embeddings as [[float, ...]].
    if isinstance(raw, list) and raw and isinstance(raw[0], list):
        raw = raw[0]

    if not isinstance(raw, list) or not raw:
        raise LlamaRuntimeError("Local llama-server returned malformed or empty embedding payload.")

    result: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise LlamaRuntimeError("Local llama-server embedding contains non-numeric values.")
        val = float(item)
        if not math.isfinite(val):
            raise LlamaRuntimeError("Local llama-server embedding contains non-finite values.")
        result.append(val)
    return result


class LlamaServerEmbedder:
    """Loopback-only HTTP embedder targeting local llama-server /embedding endpoint."""

    def __init__(
        self,
        base_url: str = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}",
        *,
        dim: int = DEFAULT_EMBEDDING_DIM,
        timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        urlopen_fn: UrlopenCallable = _default_urlopen,
    ) -> None:
        if dim < 1:
            raise ValueError(f"Embedding dimension must be >= 1; got {dim}.")
        self.base_url = validate_loopback_url(base_url)
        self.dim = dim
        self.timeout_seconds = timeout_seconds
        self._urlopen = urlopen_fn

    def _embed_single(self, text: str) -> list[float]:
        endpoint = f"{validate_loopback_url(self.base_url)}/embedding"
        payload = json.dumps({"content": text}, sort_keys=True).encode("utf-8")
        request = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with self._urlopen(request, timeout=self.timeout_seconds) as response:
                raw_bytes = response.read()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LlamaRuntimeError(f"Local llama-server embedding request failed: {exc}") from exc

        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LlamaRuntimeError(f"Malformed JSON from local llama-server /embedding: {exc}") from exc

        vector = _extract_embedding_vector(parsed)
        if len(vector) != self.dim:
            raise LlamaRuntimeError(
                f"Local llama-server returned embedding dim {len(vector)}; expected {self.dim}."
            )

        norm_sq = sum(val * val for val in vector)
        if norm_sq <= 0.0:
            raise LlamaRuntimeError("Local llama-server returned a zero-norm embedding vector.")
        return _l2_normalize(vector)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_single(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_single(text)


class OkapiBM25Index:
    """Pure-Python Okapi BM25 lexical index (k1=1.5, b=0.75) with non-negative Lucene IDF."""

    def __init__(
        self,
        documents: Sequence[tuple[str, str]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self._doc_ids: list[str] = []
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._doc_freq: Counter[str] = Counter()

        for doc_id, text in documents:
            tokens = _tokenize_dual(text)
            tf = Counter(tokens)
            self._doc_ids.append(doc_id)
            self._doc_term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in tf:
                self._doc_freq[term] += 1

        self._num_docs = len(self._doc_ids)
        self._avg_doc_len = (sum(self._doc_lengths) / self._num_docs) if self._num_docs > 0 else 0.0

    def _idf(self, term: str) -> float:
        df = self._doc_freq.get(term, 0)
        if df == 0 or self._num_docs == 0:
            return 0.0
        # Non-negative Okapi BM25 IDF variant so small-corpus matches always score > 0.
        return math.log(1.0 + (self._num_docs - df + 0.5) / (df + 0.5))

    def score_all(
        self,
        query: str,
        *,
        search_keywords: Sequence[str] | None = None,
    ) -> dict[str, float]:
        """Compute BM25 scores for all indexed documents (normalized_query higher weight + keywords lower)."""
        if self._num_docs == 0:
            return {}
        query_terms = _tokenize_dual(query)
        kw_terms: list[str] = []
        if search_keywords:
            for kw in search_keywords:
                kw_terms.extend(_tokenize_dual(kw))
        if (not query_terms and not kw_terms) or self._avg_doc_len <= 0.0:
            return {doc_id: 0.0 for doc_id in self._doc_ids}

        scores: dict[str, float] = {}
        for idx, doc_id in enumerate(self._doc_ids):
            tf_map = self._doc_term_freqs[idx]
            doc_len = self._doc_lengths[idx]
            norm_factor = self.k1 * (1.0 - self.b + self.b * (doc_len / self._avg_doc_len))
            total = 0.0
            for term in query_terms:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf(term)
                total += _FTS5_PRIMARY_WEIGHT * idf * ((tf * (self.k1 + 1.0)) / (tf + norm_factor))
            for term in kw_terms:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf(term)
                total += _FTS5_KEYWORD_WEIGHT * idf * ((tf * (self.k1 + 1.0)) / (tf + norm_factor))
            scores[doc_id] = total
        return scores

    def search(
        self,
        query: str,
        *,
        search_keywords: Sequence[str] | None = None,
        top_k: int | None = None,
    ) -> list[tuple[str, float]]:
        """Return matching (doc_id, bm25_score) pairs with score > 0 sorted deterministically."""
        scores = self.score_all(query, search_keywords=search_keywords)
        ranked = [(doc_id, score) for doc_id, score in scores.items() if score > 0.0]
        ranked.sort(key=lambda item: (-item[1], item[0]))
        if top_k is not None:
            return ranked[:top_k]
        return ranked


_CHUNKS_FTS5_DDL = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    file_sha256 UNINDEXED,
    subject UNINDEXED,
    doc_type UNINDEXED,
    text_accented,
    text_unaccented,
    tokenize='unicode61 remove_diacritics 0'
);
"""


def _build_fts5_or_query(terms: Sequence[str]) -> str:
    """Build a safe, injection-proof SQLite FTS5 OR MATCH query string from word tokens."""
    unique_tokens: list[str] = []
    seen: set[str] = set()
    for raw in terms:
        for tok in tokenize_text(raw):
            if len(tok) < 1 or tok in seen:
                continue
            seen.add(tok)
            escaped = tok.replace('"', '""')
            unique_tokens.append(f'"{escaped}"')
        for tok in tokenize_text(strip_vietnamese_diacritics(raw)):
            if len(tok) < 1 or tok in seen:
                continue
            seen.add(tok)
            escaped = tok.replace('"', '""')
            unique_tokens.append(f'"{escaped}"')
    return " OR ".join(unique_tokens[:48])


class _ChunksFTS5Store:
    """Embedded SQLite FTS5 store indexing accented + unaccented chunk text (read paths strictly `mode=ro`)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(_CHUNKS_FTS5_DDL)

    def delete_by_sha256s(self, file_sha256s: Sequence[str]) -> None:
        cleaned = [sha for sha in set(file_sha256s) if _SHA256_RE.match(sha)]
        if not cleaned or not self.db_path.is_file():
            return
        with self._lock:
            conn = connect_rw(self.db_path, bulk=True)
            try:
                self._ensure_schema(conn)
                for start in range(0, len(cleaned), DEFAULT_LANCEDB_DELETE_BATCH_SIZE):
                    batch = cleaned[start : start + DEFAULT_LANCEDB_DELETE_BATCH_SIZE]
                    placeholders = ", ".join("?" for _ in batch)
                    conn.execute(
                        f"DELETE FROM chunks_fts WHERE file_sha256 IN ({placeholders})",
                        batch,
                    )
                conn.commit()
            finally:
                conn.close()

    def upsert_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        *,
        delete_sha256s: Sequence[str] = (),
    ) -> None:
        if not chunks and not delete_sha256s:
            return
        with self._lock:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = connect_rw(self.db_path, bulk=True)
            try:
                self._ensure_schema(conn)
                shas_to_clear = sorted(
                    {sha for sha in delete_sha256s if _SHA256_RE.match(sha)}
                    | {c.file_sha256 for c in chunks}
                )
                for start in range(0, len(shas_to_clear), DEFAULT_LANCEDB_DELETE_BATCH_SIZE):
                    batch = shas_to_clear[start : start + DEFAULT_LANCEDB_DELETE_BATCH_SIZE]
                    placeholders = ", ".join("?" for _ in batch)
                    conn.execute(
                        f"DELETE FROM chunks_fts WHERE file_sha256 IN ({placeholders})",
                        batch,
                    )
                if chunks:
                    rows = [
                        (
                            c.chunk_id,
                            c.file_sha256,
                            c.subject,
                            c.doc_type,
                            c.text,
                            strip_vietnamese_diacritics(c.text),
                        )
                        for c in chunks
                    ]
                    conn.executemany(
                        """
                        INSERT INTO chunks_fts (
                            chunk_id, file_sha256, subject, doc_type, text_accented, text_unaccented
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        rows,
                    )
                conn.commit()
            finally:
                conn.close()

    def search(
        self,
        query: str,
        *,
        search_keywords: Sequence[str] | None = None,
        subject: str,
        doc_type: DocType | None = None,
        limit: int = 40,
    ) -> list[tuple[str, float]] | None:
        """Query FTS5 strictly via `connect_ro` combining normalized_query (1.0x) OR search_keywords (0.35x).

        Returns `None` when the FTS5 store does not exist or is empty so caller can fall back to OkapiBM25Index.
        """
        if not self.db_path.is_file():
            return None

        primary_match = _build_fts5_or_query([query])
        kw_match = _build_fts5_or_query(list(search_keywords)) if search_keywords else ""
        if not primary_match and not kw_match:
            return []

        where_extra: list[str] = []
        extra_params: list[Any] = []
        if subject.casefold() != ALL_VAULT_SUBJECT:
            where_extra.append("subject = ?")
            extra_params.append(subject)
        if doc_type is not None:
            where_extra.append("doc_type = ?")
            extra_params.append(doc_type)
        extra_sql = (" AND " + " AND ".join(where_extra)) if where_extra else ""

        try:
            conn = connect_ro(self.db_path)
            try:
                has_tbl = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'chunks_fts';"
                ).fetchone()
                if has_tbl is None:
                    return None
                has_any = conn.execute("SELECT 1 FROM chunks_fts LIMIT 1;").fetchone()
                if has_any is None:
                    return None

                scores: dict[str, float] = {}
                fetch_limit = max(limit * 2, 40)

                if primary_match:
                    rows = conn.execute(
                        f"""
                        SELECT chunk_id, bm25(chunks_fts, 0.0, 0.0, 0.0, 0.0, 1.0, 0.85) AS rank_score
                        FROM chunks_fts
                        WHERE chunks_fts MATCH ?{extra_sql}
                        ORDER BY rank_score ASC
                        LIMIT ?
                        """,
                        [primary_match, *extra_params, fetch_limit],
                    ).fetchall()
                    for row in rows:
                        cid = str(row["chunk_id"])
                        bm25_pos = max(0.0001, -float(row["rank_score"]))
                        scores[cid] = scores.get(cid, 0.0) + (_FTS5_PRIMARY_WEIGHT * bm25_pos)

                if kw_match:
                    kw_rows = conn.execute(
                        f"""
                        SELECT chunk_id, bm25(chunks_fts, 0.0, 0.0, 0.0, 0.0, 1.0, 0.85) AS rank_score
                        FROM chunks_fts
                        WHERE chunks_fts MATCH ?{extra_sql}
                        ORDER BY rank_score ASC
                        LIMIT ?
                        """,
                        [kw_match, *extra_params, fetch_limit],
                    ).fetchall()
                    for row in kw_rows:
                        cid = str(row["chunk_id"])
                        bm25_pos = max(0.0001, -float(row["rank_score"]))
                        scores[cid] = scores.get(cid, 0.0) + (_FTS5_KEYWORD_WEIGHT * bm25_pos)
            finally:
                conn.close()
        except sqlite3.Error:
            return None

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:limit]


def rrf_fuse(
    ranked_lists: Sequence[Sequence[str]],
    *,
    k: int = DEFAULT_RRF_K,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked ID lists via Weighted Reciprocal Rank Fusion (default k=60)."""
    if k < 1:
        raise ValueError(f"RRF constant k must be >= 1; got {k}.")

    if weights is None:
        effective_weights = [1.0] * len(ranked_lists)
    else:
        if len(weights) != len(ranked_lists):
            raise ValueError(
                f"weights length ({len(weights)}) must match ranked_lists length ({len(ranked_lists)})."
            )
        effective_weights = [float(w) for w in weights]
        for w in effective_weights:
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(f"RRF weights must be finite and >= 0.0; got {w}.")

    fused: dict[str, float] = {}
    for ranked, weight in zip(ranked_lists, effective_weights, strict=True):
        if weight <= 0.0:
            continue
        seen_in_list: set[str] = set()
        rank = 0
        for doc_id in ranked:
            if doc_id in seen_in_list:
                continue
            seen_in_list.add(doc_id)
            rank += 1
            fused[doc_id] = fused.get(doc_id, 0.0) + (weight / (k + rank))

    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


def _validate_subject(subject: str) -> str:
    if not isinstance(subject, str) or not subject.strip():
        raise SubjectFilterRequiredError()
    cleaned = subject.strip()
    if "\x00" in cleaned:
        raise SubjectFilterRequiredError("Subject filter must not contain null bytes.")
    return cleaned


def _escape_sql_literal(value: str) -> str:
    return value.replace("'", "''")


def _build_filter_predicate(*, subject: str, doc_type: DocType | None = None) -> str | None:
    clauses: list[str] = []
    if subject.casefold() != ALL_VAULT_SUBJECT:
        escaped_subject = _escape_sql_literal(subject)
        clauses.append(f"subject = '{escaped_subject}'")
    if doc_type is not None:
        escaped_doc_type = _escape_sql_literal(doc_type)
        clauses.append(f"doc_type = '{escaped_doc_type}'")
    return " AND ".join(clauses) if clauses else None


class _RerankerProtocol(Protocol):
    """Duck-typed reranker interface (avoids circular import with scholardesk.reranker)."""

    def rerank(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
        top_k: int = 5,
    ) -> list[RetrievalHit]: ...


@dataclass(frozen=True)
class ChunkContextResult:
    """Read-only result of fetching a target chunk and its same-document neighboring window."""

    target: DocumentChunk
    chunks: tuple[DocumentChunk, ...]
    window_size: int


def _row_to_document_chunk(row: dict[str, Any]) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=str(row["chunk_id"]),
        file_sha256=str(row["file_sha256"]),
        rel_path=str(row["rel_path"]),
        filename=str(row["filename"]),
        subject=str(row["subject"]),
        doc_type=row["doc_type"],
        page_number=int(row["page_number"]),
        page_start=int(row["page_start"]),
        page_end=int(row["page_end"]),
        chunk_index=int(row["chunk_index"]),
        char_offset=int(row["char_offset"]),
        text=str(row["text"]),
    )


class HybridRetriever:
    """Offline embedded LanceDB + Pure-Python Okapi BM25 + RRF hybrid retriever."""

    def __init__(
        self,
        *,
        lancedb_dir: Path | str | None = None,
        vault_root: Path | str | None = None,
        db_path: Path | str | None = None,
        embedder: Embedder | None = None,
        table_name: str = DEFAULT_TABLE_NAME,
        rrf_k: int = DEFAULT_RRF_K,
        w_vec: float = DEFAULT_W_VEC,
        w_bm25: float = DEFAULT_W_BM25,
        embedding_cache_size: int = DEFAULT_EMBEDDING_CACHE_SIZE,
        bm25_cache_size: int = DEFAULT_BM25_CACHE_SIZE,
    ) -> None:
        if rrf_k < 1:
            raise ValueError(f"rrf_k must be >= 1; got {rrf_k}.")
        if not math.isfinite(w_vec) or w_vec < 0.0:
            raise ValueError(f"w_vec must be finite and >= 0.0; got {w_vec}.")
        if not math.isfinite(w_bm25) or w_bm25 < 0.0:
            raise ValueError(f"w_bm25 must be finite and >= 0.0; got {w_bm25}.")
        if embedding_cache_size < 0:
            raise ValueError(f"embedding_cache_size must be >= 0; got {embedding_cache_size}.")
        if bm25_cache_size < 0:
            raise ValueError(f"bm25_cache_size must be >= 0; got {bm25_cache_size}.")
        if lancedb_dir is None:
            if db_path is None:
                raise ValueError("Either lancedb_dir or db_path must be provided.")
            resolved_lancedb = (Path(db_path).resolve(strict=False).parent / "lancedb").resolve(strict=False)
        else:
            resolved_lancedb = Path(lancedb_dir).resolve(strict=False)

        if vault_root is not None:
            resolved_vault = Path(vault_root).resolve(strict=False)
            if resolved_lancedb.is_relative_to(resolved_vault):
                raise ValueError(
                    f"LanceDB storage must remain strictly outside the Vault root: {resolved_lancedb}"
                )

        self.lancedb_dir: Path = resolved_lancedb
        self.db_path: Path | None = Path(db_path).resolve(strict=False) if db_path is not None else None
        self.embedder: Embedder = embedder if embedder is not None else DeterministicHashEmbedder()
        self.table_name: str = table_name
        self.rrf_k: int = rrf_k
        self.w_vec: float = float(w_vec)
        self.w_bm25: float = float(w_bm25)
        self._fts_store = _ChunksFTS5Store(self.lancedb_dir / "chunks_fts.sqlite")

        # Persistent LanceDB connection/table handles & bounded caches for low-latency warm queries.
        self._lock = threading.RLock()
        self._db: lancedb.DBConnection | None = None
        self._table: lancedb.table.Table | None = None
        self._write_generation: int = 0
        self._embedding_cache_size = int(embedding_cache_size)
        self._embedding_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._embedding_cache_hits = 0
        self._embedding_cache_misses = 0
        self._bm25_cache_size = int(bm25_cache_size)
        self._bm25_cache: OrderedDict[
            tuple[str | None, int | None],
            tuple[OkapiBM25Index, dict[str, dict[str, Any]]],
        ] = OrderedDict()
        self._bm25_inflight: dict[tuple[str | None, int | None], threading.Event] = {}
        self._branch_executor = ThreadPoolExecutor(
            max_workers=4,
            thread_name_prefix="sdesk-retrieval",
        )

    def _arrow_schema(self) -> pa.Schema:
        return pa.schema(
            [
                pa.field("chunk_id", pa.string(), nullable=False),
                pa.field("file_sha256", pa.string(), nullable=False),
                pa.field("rel_path", pa.string(), nullable=False),
                pa.field("filename", pa.string(), nullable=False),
                pa.field("subject", pa.string(), nullable=False),
                pa.field("doc_type", pa.string(), nullable=False),
                pa.field("page_number", pa.int32(), nullable=False),
                pa.field("page_start", pa.int32(), nullable=False),
                pa.field("page_end", pa.int32(), nullable=False),
                pa.field("chunk_index", pa.int32(), nullable=False),
                pa.field("char_offset", pa.int32(), nullable=False),
                pa.field("text", pa.string(), nullable=False),
                pa.field("vector", pa.list_(pa.float32(), self.embedder.dim), nullable=False),
            ]
        )

    def _connect(self) -> lancedb.DBConnection:
        with self._lock:
            if self._db is None:
                self.lancedb_dir.mkdir(parents=True, exist_ok=True)
                self._db = lancedb.connect(str(self.lancedb_dir))
            return self._db

    def _table_exists(self, db: lancedb.DBConnection) -> bool:
        if hasattr(db, "list_tables"):
            listed = db.list_tables()
            names = listed.tables if hasattr(listed, "tables") else list(listed)
            return self.table_name in names
        return self.table_name in db.table_names()

    def _invalidate_caches(self, *, drop_table_handle: bool = False) -> None:
        with self._lock:
            self._write_generation += 1
            self._bm25_cache.clear()
            if drop_table_handle:
                self._table = None

    def current_index_version(self) -> str:
        """Return a fast monotonic version string that changes whenever Vault chunks are added/deleted."""
        with self._lock:
            gen = self._write_generation
        table = self._open_table_if_exists()
        table_ver = self._table_version(table) if table is not None else 0
        return f"g{gen}:v{table_ver if table_ver is not None else 0}"

    def _open_table_if_exists(self) -> lancedb.table.Table | None:
        with self._lock:
            if self._table is not None:
                return self._table
            if not self.lancedb_dir.exists():
                return None
            if self._db is None:
                self._db = lancedb.connect(str(self.lancedb_dir))
            if not self._table_exists(self._db):
                return None
            self._table = self._db.open_table(self.table_name)
            return self._table

    def _get_or_create_table(self) -> lancedb.table.Table:
        with self._lock:
            if self._table is not None:
                return self._table
            db = self._connect()
            if self._table_exists(db):
                self._table = db.open_table(self.table_name)
            else:
                self._table = db.create_table(self.table_name, schema=self._arrow_schema())
            return self._table

    def _table_version(self, table: lancedb.table.Table) -> int | None:
        try:
            ver = getattr(table, "version", None)
            if callable(ver):
                ver = ver()
            return int(ver) if ver is not None else None
        except Exception:
            return None

    def _embed_query_cached(self, query: str) -> list[float]:
        """Return query embedding using a bounded thread-safe in-memory LRU cache."""
        cache_key = " ".join(query.strip().split())
        if self._embedding_cache_size <= 0:
            return self.embedder.embed_query(query)

        with self._lock:
            cached = self._embedding_cache.get(cache_key)
            if cached is not None:
                self._embedding_cache.move_to_end(cache_key)
                self._embedding_cache_hits += 1
                return list(cached)

        vector = self.embedder.embed_query(query)
        with self._lock:
            self._embedding_cache_misses += 1
            self._embedding_cache[cache_key] = list(vector)
            self._embedding_cache.move_to_end(cache_key)
            while len(self._embedding_cache) > self._embedding_cache_size:
                self._embedding_cache.popitem(last=False)
        return vector

    def embedding_cache_info(self) -> dict[str, int]:
        """Return bounded query-embedding LRU cache statistics for diagnostics & tests."""
        with self._lock:
            return {
                "hits": self._embedding_cache_hits,
                "maxsize": self._embedding_cache_size,
                "misses": self._embedding_cache_misses,
                "size": len(self._embedding_cache),
            }

    def warm_up(self, *, reranker: _RerankerProtocol | None = None) -> dict[str, bool]:
        """Pre-load persistent LanceDB table handle, BM25 snapshot, embedder, and reranker."""
        table_loaded = False
        bm25_warmed = False
        embedder_warmed = False
        reranker_warmed = False

        try:
            table = self._open_table_if_exists()
            if table is not None:
                table_loaded = True
                scoped_count = int(table.count_rows())
                if scoped_count > 0:
                    columns = [
                        "chunk_id",
                        "file_sha256",
                        "rel_path",
                        "filename",
                        "subject",
                        "doc_type",
                        "page_number",
                        "page_start",
                        "page_end",
                        "text",
                    ]
                    self._get_or_build_bm25(table, None, columns, scoped_count)
                    bm25_warmed = True
        except Exception:
            pass

        try:
            _ = self.embedder.embed_query("warmup")
            embedder_warmed = True
        except Exception:
            pass

        if reranker is not None:
            try:
                _ = reranker.rerank("warmup", [], top_k=1)
                reranker_warmed = True
            except Exception:
                pass

        return {
            "bm25_warmed": bm25_warmed,
            "embedder_warmed": embedder_warmed,
            "reranker_warmed": reranker_warmed,
            "table_loaded": table_loaded,
        }

    def _get_or_build_bm25(
        self,
        table: lancedb.table.Table,
        predicate: str | None,
        columns: Sequence[str],
        scoped_count: int,
    ) -> tuple[OkapiBM25Index, dict[str, dict[str, Any]]]:
        version = self._table_version(table)
        cache_key = (predicate, version)

        owner = False
        inflight_event: threading.Event | None = None
        if self._bm25_cache_size > 0 and version is not None:
            with self._lock:
                cached = self._bm25_cache.get(cache_key)
                if cached is not None:
                    self._bm25_cache.move_to_end(cache_key)
                    return cached
                existing_evt = self._bm25_inflight.get(cache_key)
                if existing_evt is not None:
                    inflight_event = existing_evt
                else:
                    inflight_event = threading.Event()
                    self._bm25_inflight[cache_key] = inflight_event
                    owner = True

        if inflight_event is not None and not owner:
            inflight_event.wait(timeout=DEFAULT_BRANCH_TIMEOUT_SECONDS)
            with self._lock:
                cached = self._bm25_cache.get(cache_key)
                if cached is not None:
                    self._bm25_cache.move_to_end(cache_key)
                    return cached

        try:
            bm25_query = table.search()
            if predicate is not None:
                bm25_query = bm25_query.where(predicate)
            scoped_rows: list[dict[str, Any]] = bm25_query.select(list(columns)).limit(scoped_count).to_list()
            rows_by_id: dict[str, dict[str, Any]] = {str(row["chunk_id"]): row for row in scoped_rows}
            bm25_index = OkapiBM25Index([(str(row["chunk_id"]), str(row["text"])) for row in scoped_rows])

            if self._bm25_cache_size > 0 and version is not None:
                with self._lock:
                    self._bm25_cache[cache_key] = (bm25_index, rows_by_id)
                    self._bm25_cache.move_to_end(cache_key)
                    while len(self._bm25_cache) > self._bm25_cache_size:
                        self._bm25_cache.popitem(last=False)

            return bm25_index, rows_by_id
        finally:
            if owner and inflight_event is not None:
                with self._lock:
                    if self._bm25_inflight.get(cache_key) is inflight_event:
                        del self._bm25_inflight[cache_key]
                inflight_event.set()

    def delete_by_sha256(self, file_sha256: str) -> None:
        """Delete stale vector rows for a superseded file_sha256 using LanceDB table.delete()."""
        self.delete_by_sha256s([file_sha256])

    def delete_by_sha256s(self, file_sha256s: Sequence[str]) -> None:
        """Bulk-delete stale vector rows for a batch of SHA-256 digests using SQL IN (...) predicates."""
        cleaned: list[str] = []
        seen: set[str] = set()
        for sha in file_sha256s:
            if not _SHA256_RE.match(sha):
                raise ValueError(f"Invalid SHA-256 digest: {sha!r}")
            if sha not in seen:
                seen.add(sha)
                cleaned.append(sha)
        if not cleaned:
            return
        table = self._open_table_if_exists()
        if table is None:
            return
        for start in range(0, len(cleaned), DEFAULT_LANCEDB_DELETE_BATCH_SIZE):
            batch = cleaned[start : start + DEFAULT_LANCEDB_DELETE_BATCH_SIZE]
            if len(batch) == 1:
                table.delete(f"file_sha256 = '{_escape_sql_literal(batch[0])}'")
            else:
                quoted = ", ".join(f"'{_escape_sql_literal(s)}'" for s in batch)
                table.delete(f"file_sha256 IN ({quoted})")
        self._fts_store.delete_by_sha256s(cleaned)
        self._invalidate_caches()

    def index_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        *,
        previous_sha256: str | None = None,
        previous_sha256s: Sequence[str] | None = None,
        embed_batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
        write_batch_size: int = DEFAULT_LANCEDB_WRITE_BATCH_SIZE,
    ) -> int:
        """Bulk upsert DocumentChunks into LanceDB with batched embeddings and batched table.add() writes."""
        if embed_batch_size < 1:
            raise ValueError(f"embed_batch_size must be >= 1; got {embed_batch_size}.")
        if write_batch_size < 1:
            raise ValueError(f"write_batch_size must be >= 1; got {write_batch_size}.")

        stale_shas: list[str] = []
        if previous_sha256 is not None:
            stale_shas.append(previous_sha256)
        if previous_sha256s:
            stale_shas.extend(previous_sha256s)

        if not chunks:
            if stale_shas:
                self.delete_by_sha256s(stale_shas)
            return 0

        # Encode chunks in large batches (e.g., 128 chunks/call) instead of per-chunk or per-file.
        vectors: list[list[float]] = []
        chunk_list = list(chunks)
        for start in range(0, len(chunk_list), embed_batch_size):
            batch_texts = [c.text for c in chunk_list[start : start + embed_batch_size]]
            batch_vecs = self.embedder.embed_documents(batch_texts)
            if len(batch_vecs) != len(batch_texts):
                raise RuntimeError(
                    f"Embedder returned {len(batch_vecs)} vectors for {len(batch_texts)} chunks."
                )
            vectors.extend(batch_vecs)

        table = self._get_or_create_table()

        # Bulk-delete stale superseded SHAs + incoming SHAs via SQL IN (...) to avoid N per-file deletes.
        delete_targets = list(stale_shas)
        delete_targets.extend({chunk.file_sha256 for chunk in chunk_list})
        if delete_targets:
            unique_deletes = sorted(set(delete_targets))
            for sha in unique_deletes:
                if not _SHA256_RE.match(sha):
                    raise ValueError(f"Invalid SHA-256 digest: {sha!r}")
            for start in range(0, len(unique_deletes), DEFAULT_LANCEDB_DELETE_BATCH_SIZE):
                batch = unique_deletes[start : start + DEFAULT_LANCEDB_DELETE_BATCH_SIZE]
                if len(batch) == 1:
                    table.delete(f"file_sha256 = '{_escape_sql_literal(batch[0])}'")
                else:
                    quoted = ", ".join(f"'{_escape_sql_literal(s)}'" for s in batch)
                    table.delete(f"file_sha256 IN ({quoted})")

        total_written = 0
        for start in range(0, len(chunk_list), write_batch_size):
            batch_chunks = chunk_list[start : start + write_batch_size]
            batch_vecs = vectors[start : start + write_batch_size]
            records: list[dict[str, Any]] = []
            for chunk, vec in zip(batch_chunks, batch_vecs, strict=True):
                if len(vec) != self.embedder.dim:
                    raise RuntimeError(
                        f"Vector dimension mismatch: expected {self.embedder.dim}, got {len(vec)}."
                    )
                records.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "file_sha256": chunk.file_sha256,
                        "rel_path": chunk.rel_path,
                        "filename": chunk.filename,
                        "subject": chunk.subject,
                        "doc_type": chunk.doc_type,
                        "page_number": int(chunk.page_number),
                        "page_start": int(chunk.page_start),
                        "page_end": int(chunk.page_end),
                        "chunk_index": int(chunk.chunk_index),
                        "char_offset": int(chunk.char_offset),
                        "text": chunk.text,
                        "vector": [float(v) for v in vec],
                    }
                )
            table.add(records)
            total_written += len(records)

        self._fts_store.upsert_chunks(chunk_list, delete_sha256s=stale_shas)
        self._invalidate_caches()
        return total_written

    def count_chunks(self, *, subject: str | None = None) -> int:
        """Return total indexed chunk count, optionally filtered by subject."""
        table = self._open_table_if_exists()
        if table is None:
            return 0
        if subject is None or subject.strip().casefold() == ALL_VAULT_SUBJECT:
            return int(table.count_rows())
        cleaned = _validate_subject(subject)
        return int(table.count_rows(f"subject = '{_escape_sql_literal(cleaned)}'"))

    def list_subjects(self) -> list[str]:
        """Return sorted distinct non-empty subjects indexed in LanceDB (read-only)."""
        table = self._open_table_if_exists()
        if table is None:
            return []
        total = int(table.count_rows())
        if total <= 0:
            return []
        rows: list[dict[str, Any]] = table.search().select(["subject"]).limit(total).to_list()
        subjects = {
            str(row["subject"]).strip()
            for row in rows
            if isinstance(row.get("subject"), str)
            and str(row["subject"]).strip()
            and str(row["subject"]).strip().casefold() != ALL_VAULT_SUBJECT
        }
        return sorted(subjects)

    def fetch_chunk_context(
        self,
        chunk_id: str,
        *,
        subject: str,
        window_size: int = 1,
    ) -> ChunkContextResult | None:
        """Read-only lookup of a target chunk plus neighboring window scoped strictly to subject and rel_path."""
        cleaned_subject = _validate_subject(subject)
        if not isinstance(window_size, int) or isinstance(window_size, bool) or window_size < 0:
            raise ValueError(f"window_size must be a non-negative integer; got {window_size!r}.")
        if not isinstance(chunk_id, str) or not chunk_id.strip() or "\x00" in chunk_id:
            return None

        table = self._open_table_if_exists()
        if table is None:
            return None

        cleaned_chunk_id = chunk_id.strip()
        columns = [
            "chunk_id",
            "file_sha256",
            "rel_path",
            "filename",
            "subject",
            "doc_type",
            "page_number",
            "page_start",
            "page_end",
            "chunk_index",
            "char_offset",
            "text",
        ]

        escaped_subject = _escape_sql_literal(cleaned_subject)
        escaped_chunk_id = _escape_sql_literal(cleaned_chunk_id)
        target_predicate = f"chunk_id = '{escaped_chunk_id}' AND subject = '{escaped_subject}'"
        target_rows: list[dict[str, Any]] = (
            table.search().where(target_predicate).select(columns).limit(1).to_list()
        )
        if not target_rows:
            return None

        target = _row_to_document_chunk(target_rows[0])
        if target.subject != cleaned_subject:
            return None

        low_idx = max(0, target.chunk_index - window_size)
        high_idx = target.chunk_index + window_size
        escaped_rel_path = _escape_sql_literal(target.rel_path)
        window_predicate = (
            f"subject = '{escaped_subject}' "
            f"AND rel_path = '{escaped_rel_path}' "
            f"AND chunk_index >= {low_idx} "
            f"AND chunk_index <= {high_idx}"
        )
        window_count = int(table.count_rows(window_predicate))
        if window_count <= 0:
            return ChunkContextResult(target=target, chunks=(target,), window_size=window_size)

        window_rows: list[dict[str, Any]] = (
            table.search().where(window_predicate).select(columns).limit(window_count).to_list()
        )
        neighbors: list[DocumentChunk] = []
        seen_ids: set[str] = set()
        for row in window_rows:
            chunk = _row_to_document_chunk(row)
            if chunk.subject != cleaned_subject or chunk.rel_path != target.rel_path:
                continue
            if chunk.chunk_id in seen_ids:
                continue
            seen_ids.add(chunk.chunk_id)
            neighbors.append(chunk)

        if target.chunk_id not in seen_ids:
            neighbors.append(target)

        neighbors.sort(key=lambda item: (item.chunk_index, item.chunk_id))
        return ChunkContextResult(
            target=target,
            chunks=tuple(neighbors),
            window_size=window_size,
        )

    def _fetch_rows_by_chunk_ids(
        self,
        table: lancedb.table.Table,
        chunk_ids: Sequence[str],
        columns: Sequence[str],
        predicate: str | None,
    ) -> dict[str, dict[str, Any]]:
        """Fetch LanceDB metadata rows for specific FTS5-matched chunk IDs without full table scans."""
        unique_ids = sorted({cid for cid in chunk_ids if cid})
        if not unique_ids:
            return {}
        rows_by_id: dict[str, dict[str, Any]] = {}
        for start in range(0, len(unique_ids), 100):
            batch = unique_ids[start : start + 100]
            quoted = ", ".join(f"'{_escape_sql_literal(cid)}'" for cid in batch)
            id_pred = f"chunk_id IN ({quoted})"
            full_pred = f"({predicate}) AND ({id_pred})" if predicate is not None else id_pred
            batch_rows: list[dict[str, Any]] = (
                table.search().where(full_pred).select(list(columns)).limit(len(batch)).to_list()
            )
            for row in batch_rows:
                rows_by_id[str(row["chunk_id"])] = row
        return rows_by_id

    def search(
        self,
        query: str,
        *,
        subject: str,
        top_k: int = 5,
        doc_type: DocType | None = None,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        search_keywords: Sequence[str] | None = None,
        reranker: _RerankerProtocol | None = None,
    ) -> list[RetrievalHit]:
        """Run 5-Tier Hybrid Retrieval: Accented+Unaccented FTS5 + Multilingual Vector + Weighted RRF + Reranker."""
        cleaned_subject = _validate_subject(subject)
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1; got {top_k}.")
        if candidate_k < 1:
            raise ValueError(f"candidate_k must be >= 1; got {candidate_k}.")
        if not query or not query.strip():
            return []

        table = self._open_table_if_exists()
        if table is None:
            return []

        predicate = _build_filter_predicate(subject=cleaned_subject, doc_type=doc_type)
        scoped_count = int(table.count_rows(predicate)) if predicate is not None else int(table.count_rows())
        if scoped_count == 0:
            return []

        columns = [
            "chunk_id",
            "file_sha256",
            "rel_path",
            "filename",
            "subject",
            "doc_type",
            "page_number",
            "page_start",
            "page_end",
            "text",
        ]

        effective_candidate_k = min(max(candidate_k, top_k), scoped_count)
        kw_list = [kw.strip() for kw in (search_keywords or ()) if isinstance(kw, str) and kw.strip()]

        def _run_bm25_branch() -> tuple[dict[str, float], list[str], dict[str, dict[str, Any]]]:
            fts_ranked = self._fts_store.search(
                query,
                search_keywords=kw_list or None,
                subject=cleaned_subject,
                doc_type=doc_type,
                limit=effective_candidate_k,
            )
            if fts_ranked is not None:
                ids = [doc_id for doc_id, _ in fts_ranked]
                fetched_rows = (
                    self._fetch_rows_by_chunk_ids(table, ids, columns, predicate) if ids else {}
                )
                return dict(fts_ranked), [cid for cid in ids if cid in fetched_rows], fetched_rows

            # Transparent fallback for pre-existing LanceDB stores created before chunks_fts.sqlite
            bm25_index, cached_rows = self._get_or_build_bm25(table, predicate, columns, scoped_count)
            bm25_ranked = bm25_index.search(
                query,
                search_keywords=kw_list or None,
                top_k=effective_candidate_k,
            )
            return dict(bm25_ranked), [doc_id for doc_id, _ in bm25_ranked], cached_rows

        def _run_dense_branch() -> tuple[list[str], dict[str, float], dict[str, dict[str, Any]]]:
            # Tier 3 Law: feed ONLY normalized_query into vector encoding (NEVER search_keywords).
            query_vector = self._embed_query_cached(query)
            dense_query = table.search(query_vector).metric("cosine")
            if predicate is not None:
                dense_query = dense_query.where(predicate, prefilter=True)
            dense_rows: list[dict[str, Any]] = (
                dense_query.select([*columns, "_distance"]).limit(effective_candidate_k).to_list()
            )
            dense_ids_local: list[str] = []
            vector_scores_local: dict[str, float] = {}
            dense_rows_by_id: dict[str, dict[str, Any]] = {}
            for row in dense_rows:
                cid = str(row["chunk_id"])
                distance = float(row.get("_distance", 1.0))
                sim = 1.0 - distance if math.isfinite(distance) else 0.0
                dense_ids_local.append(cid)
                vector_scores_local[cid] = sim
                dense_rows_by_id[cid] = row
            return dense_ids_local, vector_scores_local, dense_rows_by_id

        # Run independent FTS5/BM25 and Dense Vector branches concurrently with graceful timeout degradation.
        dense_future = self._branch_executor.submit(_run_dense_branch)
        bm25_future = self._branch_executor.submit(_run_bm25_branch)

        try:
            dense_ids, vector_scores, dense_rows_by_id = dense_future.result(
                timeout=DEFAULT_BRANCH_TIMEOUT_SECONDS
            )
        except TimeoutError:
            dense_ids, vector_scores, dense_rows_by_id = [], {}, {}

        try:
            bm25_scores, bm25_ids, bm25_rows_by_id = bm25_future.result(
                timeout=DEFAULT_BRANCH_TIMEOUT_SECONDS
            )
        except TimeoutError:
            bm25_scores, bm25_ids, bm25_rows_by_id = {}, [], {}

        if not dense_ids and not bm25_ids:
            return []

        rows_by_id: dict[str, dict[str, Any]] = dict(bm25_rows_by_id)
        for cid, row in dense_rows_by_id.items():
            if cid not in rows_by_id:
                rows_by_id[cid] = row

        # Tier 4: Weighted Reciprocal Rank Fusion (k=60, w_vec=0.6, w_bm25=0.4). Never add raw scores.
        fused = rrf_fuse(
            [dense_ids, bm25_ids],
            k=self.rrf_k,
            weights=[self.w_vec, self.w_bm25],
        )
        limit = effective_candidate_k if reranker is not None else top_k

        hits: list[RetrievalHit] = []
        for chunk_id, rrf_score in fused[:limit]:
            row = rows_by_id.get(chunk_id)
            if row is None:
                continue
            hits.append(
                RetrievalHit(
                    chunk_id=chunk_id,
                    file_sha256=str(row["file_sha256"]),
                    rel_path=str(row["rel_path"]),
                    filename=str(row["filename"]),
                    subject=str(row["subject"]),
                    doc_type=row["doc_type"],
                    page_number=int(row["page_number"]),
                    page_start=int(row["page_start"]),
                    page_end=int(row["page_end"]),
                    text=str(row["text"]),
                    vector_score=vector_scores.get(chunk_id, 0.0),
                    bm25_score=bm25_scores.get(chunk_id, 0.0),
                    rrf_score=rrf_score,
                )
            )
        if reranker is not None:
            # Tier 5 Law: score Top 15-20 candidates strictly against normalized_query (NEVER search_keywords).
            return reranker.rerank(query, hits, top_k=top_k)
        return hits
