"""TDD test suite for Slice 11: Local Hybrid Retrieval (LanceDB + BM25 + RRF).

Covers:
- DeterministicHashEmbedder (1024-dim unit vectors, deterministic, zero network)
- LlamaServerEmbedder (Ring-1 loopback-only validation, real loopback HTTP server, fail-closed errors)
- Pure-Python Okapi BM25 lexical scoring & Reciprocal Rank Fusion (k=60) + Hypothesis properties
- Real embedded LanceDB round-trip (upsert, query, stale previous_sha256 cleanup, idempotency)
- Ring-1 Containment (mandatory subject pre-filter, cross-subject isolation, SQL quote escaping,
  LanceDB storage strictly outside Vault)
"""

from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from scholardesk.llm_runtime import LlamaRuntimeError, LoopbackOnlyError
from scholardesk.rag_schemas import DocumentChunk, RetrievalHit
from scholardesk.retrieval import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_RRF_K,
    DeterministicHashEmbedder,
    HybridRetriever,
    LlamaServerEmbedder,
    OkapiBM25Index,
    SubjectFilterRequiredError,
    rrf_fuse,
)


def _make_chunk(
    *,
    sha_hex: str,
    rel_path: str,
    subject: str,
    text: str,
    page_start: int = 1,
    page_end: int | None = None,
    chunk_index: int = 0,
    char_offset: int = 0,
    doc_type: str = "lecture",
) -> DocumentChunk:
    end = page_start if page_end is None else page_end
    filename = Path(rel_path).name
    return DocumentChunk(
        chunk_id=f"{sha_hex[:16]}_p{page_start}_c{chunk_index}",
        file_sha256=sha_hex,
        rel_path=rel_path,
        filename=filename,
        subject=subject,
        doc_type=doc_type,  # type: ignore[arg-type]
        page_number=page_start,
        page_start=page_start,
        page_end=end,
        chunk_index=chunk_index,
        char_offset=char_offset,
        text=text,
    )


class _MockEmbeddingHandler(BaseHTTPRequestHandler):
    """Minimal loopback HTTP handler mimicking llama-server /embedding endpoint."""

    embedder = DeterministicHashEmbedder(dim=16)
    mode = "ok"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:
        if self.path != "/embedding":
            self.send_response(404)
            self.end_headers()
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        payload = json.loads(raw.decode("utf-8"))
        content = payload.get("content", "")

        if self.mode == "error_500":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b'{"error": "server failure"}')
            return

        if self.mode == "bad_dim":
            body = json.dumps({"embedding": [1.0, 0.0, 0.0]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        vec = self.embedder.embed_query(str(content))
        body = json.dumps({"embedding": vec}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_deterministic_hash_embedder_unit_norm_and_reproducibility() -> None:
    embedder = DeterministicHashEmbedder()
    assert embedder.dim == DEFAULT_EMBEDDING_DIM == 1024

    v1 = embedder.embed_query("Bellman-Ford shortest path algorithm")
    v2 = embedder.embed_query("Bellman-Ford shortest path algorithm")
    v_other = embedder.embed_query("Thermodynamics Carnot engine entropy")

    assert len(v1) == 1024
    assert v1 == v2
    norm = math.sqrt(sum(x * x for x in v1))
    assert abs(norm - 1.0) < 1e-5

    v_similar = embedder.embed_query("Bellman-Ford shortest path negative edges")
    sim_close = sum(a * b for a, b in zip(v1, v_similar, strict=True))
    sim_far = sum(a * b for a, b in zip(v1, v_other, strict=True))
    assert sim_close > sim_far

    # Empty/whitespace text still produces a valid finite unit vector (no NaN).
    v_empty = embedder.embed_query("   ")
    assert len(v_empty) == 1024
    assert all(math.isfinite(x) for x in v_empty)
    assert abs(math.sqrt(sum(x * x for x in v_empty)) - 1.0) < 1e-5


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://api.openai.com/v1",
        "http://192.168.1.5:8080",
        "http://8.8.8.8:8080",
        "http://user:pass@127.0.0.1:8080",
        "ftp://127.0.0.1:8080",
        "",
    ],
)
def test_llama_server_embedder_rejects_non_loopback_urls_before_io(bad_url: str) -> None:
    called = False

    def _forbidden_urlopen(*args: Any, **kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("Network I/O must not execute for non-loopback URLs.")

    with pytest.raises(LoopbackOnlyError) as exc_info:
        LlamaServerEmbedder(base_url=bad_url, urlopen_fn=_forbidden_urlopen)

    assert exc_info.value.code == "NON_LOOPBACK_ENDPOINT"
    assert called is False


def test_llama_server_embedder_loopback_http_roundtrip_and_fail_closed() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockEmbeddingHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        _MockEmbeddingHandler.mode = "ok"
        embedder = LlamaServerEmbedder(base_url=f"http://127.0.0.1:{port}", dim=16, timeout_seconds=5.0)
        vecs = embedder.embed_documents(["Dijkstra algorithm", "Dynamic programming"])
        assert len(vecs) == 2
        for vec in vecs:
            assert len(vec) == 16
            norm = math.sqrt(sum(x * x for x in vec))
            assert abs(norm - 1.0) < 1e-5

        qvec = embedder.embed_query("Dijkstra algorithm")
        assert qvec == vecs[0]

        # Fail closed on HTTP 500
        _MockEmbeddingHandler.mode = "error_500"
        with pytest.raises(LlamaRuntimeError):
            embedder.embed_query("Dijkstra algorithm")

        # Fail closed on wrong vector dimension
        _MockEmbeddingHandler.mode = "bad_dim"
        with pytest.raises(LlamaRuntimeError):
            embedder.embed_query("Dijkstra algorithm")
    finally:
        server.shutdown()
        server.server_close()

    # Fail closed on offline/closed loopback port
    offline_embedder = LlamaServerEmbedder(base_url=f"http://127.0.0.1:{port}", dim=16, timeout_seconds=1.0)
    with pytest.raises(LlamaRuntimeError):
        offline_embedder.embed_query("test offline")


def test_okapi_bm25_exact_keyword_and_unicode_ranking() -> None:
    index = OkapiBM25Index(
        [
            ("c1", "Thuật toán Bellman-Ford xử lý cạnh trọng số âm trên đồ thị có hướng."),
            ("c2", "Dijkstra chỉ áp dụng cho đồ thị không có cạnh trọng số âm."),
            ("c3", "Introduction to linear algebra and matrix eigenvalues."),
        ]
    )

    ranked = index.search("Bellman-Ford thuật toán")
    assert ranked
    assert ranked[0][0] == "c1"
    assert ranked[0][1] > 0.0
    scores = dict(ranked)
    assert "c3" not in scores or scores["c3"] == 0.0


def test_rrf_fuse_k60_ordering_and_tie_breaking() -> None:
    dense = ["c_dense_only", "c_both", "c_tail"]
    bm25 = ["c_bm25_only", "c_both"]

    fused = rrf_fuse([dense, bm25], k=DEFAULT_RRF_K)
    scores = dict(fused)

    # c_both appears at rank 2 in both lists -> 2 / (60 + 2) > 1 / (60 + 1)
    assert fused[0][0] == "c_both"
    assert math.isclose(scores["c_both"], 2.0 / 62.0, rel_tol=1e-9)
    assert math.isclose(scores["c_dense_only"], 1.0 / 61.0, rel_tol=1e-9)
    assert math.isclose(scores["c_bm25_only"], 1.0 / 61.0, rel_tol=1e-9)
    # Deterministic alphabetical tie-break when scores are equal
    assert fused[1][0] == "c_bm25_only"
    assert fused[2][0] == "c_dense_only"


@given(
    list_a=st.lists(st.text(min_size=1, max_size=12), min_size=0, max_size=15, unique=True),
    list_b=st.lists(st.text(min_size=1, max_size=12), min_size=0, max_size=15, unique=True),
)
@settings(max_examples=50)
def test_rrf_fuse_hypothesis_invariants(list_a: list[str], list_b: list[str]) -> None:
    fused_1 = rrf_fuse([list_a, list_b], k=60)
    fused_2 = rrf_fuse([list_a, list_b], k=60)

    assert fused_1 == fused_2
    allowed = set(list_a) | set(list_b)
    seen: set[str] = set()
    prev_score = float("inf")
    for doc_id, score in fused_1:
        assert doc_id in allowed
        assert doc_id not in seen
        seen.add(doc_id)
        assert score > 0.0
        assert score <= prev_score + 1e-12
        prev_score = score
    assert seen == allowed


def test_lancedb_storage_inside_vault_rejected(tmp_path: Path) -> None:
    vault_root = tmp_path / "vault"
    vault_root.mkdir()

    with pytest.raises(ValueError, match="(?i)outside.*vault"):
        HybridRetriever(lancedb_dir=vault_root, vault_root=vault_root)

    with pytest.raises(ValueError, match="(?i)outside.*vault"):
        HybridRetriever(lancedb_dir=vault_root / "lancedb", vault_root=vault_root)

    with pytest.raises(ValueError, match="(?i)outside.*vault"):
        HybridRetriever(lancedb_dir=vault_root / "nested" / "lancedb", vault_root=vault_root)

    # Default derived from db_path outside Vault succeeds
    db_path = tmp_path / ".scholardesk" / "scholardesk.db"
    retriever = HybridRetriever(db_path=db_path, vault_root=vault_root)
    assert retriever.lancedb_dir == (db_path.parent / "lancedb").resolve()


def test_hybrid_retriever_lancedb_roundtrip_subject_isolation_and_stale_cleanup(tmp_path: Path) -> None:
    vault_root = tmp_path / "vault"
    vault_root.mkdir()
    db_path = tmp_path / ".scholardesk" / "scholardesk.db"

    retriever = HybridRetriever(db_path=db_path, vault_root=vault_root)

    sha_cs_v1 = "a" * 64
    sha_cs_v2 = "b" * 64
    sha_phys = "c" * 64

    cs_chunks_v1 = [
        _make_chunk(
            sha_hex=sha_cs_v1,
            rel_path="CS201/lectures/graphs.pdf",
            subject="CS201",
            page_start=3,
            page_end=4,
            chunk_index=0,
            text="Bellman-Ford relaxes every edge V-1 times and detects negative weight cycles.",
        ),
        _make_chunk(
            sha_hex=sha_cs_v1,
            rel_path="CS201/lectures/graphs.pdf",
            subject="CS201",
            page_start=5,
            page_end=5,
            chunk_index=1,
            text="Breadth-first search explores vertices layer by layer in unweighted graphs.",
        ),
    ]
    phys_chunks = [
        _make_chunk(
            sha_hex=sha_phys,
            rel_path="PHYS101/notes/thermo.md",
            subject="PHYS101",
            page_start=1,
            page_end=1,
            chunk_index=0,
            doc_type="notes",
            text="Bellman-Ford is mentioned as an analogy in PHYS101 entropy notes.",
        )
    ]

    assert retriever.index_chunks(cs_chunks_v1) == 2
    assert retriever.index_chunks(phys_chunks) == 1
    assert retriever.count_chunks() == 3
    assert retriever.count_chunks(subject="CS201") == 2
    assert retriever.count_chunks(subject="PHYS101") == 1

    # Subject-filtered hybrid query returns ONLY CS201 hits with exact metadata
    hits = retriever.search("Bellman-Ford negative weight cycles", subject="CS201", top_k=5)
    assert hits
    assert all(isinstance(h, RetrievalHit) for h in hits)
    assert all(h.subject == "CS201" for h in hits)
    top = hits[0]
    assert top.chunk_id == cs_chunks_v1[0].chunk_id
    assert top.rel_path == "CS201/lectures/graphs.pdf"
    assert top.page_start == 3
    assert top.page_end == 4
    assert top.rrf_score > 0.0
    assert top.bm25_score > 0.0

    # Idempotent re-upsert does not duplicate chunk_ids
    retriever.index_chunks(cs_chunks_v1)
    assert retriever.count_chunks(subject="CS201") == 2

    # Re-ingest modified file with previous_sha256 -> stale vectors deleted cleanly
    cs_chunks_v2 = [
        _make_chunk(
            sha_hex=sha_cs_v2,
            rel_path="CS201/lectures/graphs.pdf",
            subject="CS201",
            page_start=7,
            page_end=8,
            chunk_index=0,
            text="Floyd-Warshall computes all-pairs shortest paths via dynamic programming.",
        )
    ]
    assert retriever.index_chunks(cs_chunks_v2, previous_sha256=sha_cs_v1) == 1
    assert retriever.count_chunks(subject="CS201") == 1
    assert retriever.count_chunks(subject="PHYS101") == 1

    updated_hits = retriever.search("Floyd-Warshall all-pairs shortest paths", subject="CS201", top_k=5)
    assert len(updated_hits) == 1
    assert updated_hits[0].file_sha256 == sha_cs_v2
    assert updated_hits[0].page_start == 7
    assert updated_hits[0].page_end == 8

    # Stale v1 chunks must no longer appear
    stale_hits = retriever.search("Bellman-Ford", subject="CS201", top_k=5)
    assert all(h.file_sha256 != sha_cs_v1 for h in stale_hits)


def test_mandatory_subject_filter_and_sql_injection_containment(tmp_path: Path) -> None:
    vault_root = tmp_path / "vault"
    vault_root.mkdir()
    retriever = HybridRetriever(lancedb_dir=tmp_path / "lancedb", vault_root=vault_root)

    retriever.index_chunks(
        [
            _make_chunk(
                sha_hex="d" * 64,
                rel_path="PHYS101/lectures/optics.pdf",
                subject="PHYS101",
                text="Snell law refraction index optics.",
            )
        ]
    )

    for blank_subject in ("", "   ", "\t\n"):
        with pytest.raises(SubjectFilterRequiredError) as exc_info:
            retriever.search("Snell law", subject=blank_subject)
        assert exc_info.value.code == "SUBJECT_FILTER_REQUIRED"

    # SQL-injection attempt in subject filter must not leak PHYS101 rows
    injected_hits = retriever.search("Snell law", subject="CS201' OR '1'='1")
    assert injected_hits == []


def test_hybrid_retriever_rrf_fusion_and_doc_type_filter(tmp_path: Path) -> None:
    vault_root = tmp_path / "vault"
    vault_root.mkdir()
    retriever = HybridRetriever(lancedb_dir=tmp_path / "lancedb", vault_root=vault_root)

    retriever.index_chunks(
        [
            _make_chunk(
                sha_hex="e" * 64,
                rel_path="CS201/lectures/shortest_paths.pdf",
                subject="CS201",
                doc_type="lecture",
                page_start=2,
                chunk_index=0,
                text="Johnson reweighting algorithm uses Bellman-Ford potential function for sparse graphs.",
            ),
            _make_chunk(
                sha_hex="f" * 64,
                rel_path="CS201/assignments/hw3.md",
                subject="CS201",
                doc_type="assignment",
                page_start=1,
                chunk_index=0,
                text="Homework 3: implement Bellman-Ford and compare with sparse graph traversal.",
            ),
        ]
    )

    hits = retriever.search("Johnson reweighting Bellman-Ford potential function", subject="CS201", top_k=5)
    assert len(hits) == 2
    assert hits[0].rel_path == "CS201/lectures/shortest_paths.pdf"
    assert hits[0].rrf_score >= hits[1].rrf_score

    # doc_type filter narrows strictly within subject
    hw_hits = retriever.search("Bellman-Ford", subject="CS201", doc_type="assignment", top_k=5)
    assert len(hw_hits) == 1
    assert hw_hits[0].doc_type == "assignment"
    assert hw_hits[0].rel_path == "CS201/assignments/hw3.md"

