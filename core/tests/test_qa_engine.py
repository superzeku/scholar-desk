"""TDD test suite for Slice 12: Grounded QA Engine (Loopback LLM + Citation Enforcement).

Covers:
- Layer-1 static KV-cache-safe QA_SYSTEM_PROMPT invariant & valid GROUNDED_ANSWER_GBNF grammar
- Ring-1 loopback-only llm_url containment (rejected before retrieval or network I/O)
- Ring-1 mandatory subject filter containment (SUBJECT_FILTER_REQUIRED)
- Happy path against a local mock loopback HTTP server with verified citations & QATrace
- Layer-5 behavioral trace assertion (search_before_answer_rate == 1.0)
- Layer-3 fail-closed REFUSED on:
  (a) zero or below-threshold retrieval hits (zero LLM calls made),
  (b) unreachable local llama-server,
  (c) malformed / schema-invalid LLM JSON,
  (d) hallucinated chunk_id, mismatched rel_path / page_start, or missing inline citation.
"""

from __future__ import annotations

import importlib
import json
import pkgutil
import re
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from scholardesk.llm_runtime import LoopbackOnlyError
from scholardesk.qa_engine import (
    DEFAULT_QA_MAX_TOKENS,
    MAX_QA_CYCLES,
    MAX_QUOTE_SPAN_CHARS,
    GroundedQAEngine,
    GroundingGate,
)
from scholardesk.qa_system_prompt import (
    FIXED_QA_SCHEMA_SEGMENT,
    GROUNDED_ANSWER_GBNF,
    QA_SYSTEM_PROMPT,
)
from scholardesk.rag_schemas import DocumentChunk
from scholardesk.retrieval import (
    DeterministicHashEmbedder,
    HybridRetriever,
    SubjectFilterRequiredError,
)
from scholardesk.topic_classifier import TOPIC_REFINEMENT_GBNF
from scholardesk.triage_stage_b import TRIAGE_PROPOSAL_GBNF


class _MockLoopbackLlamaServer:
    """In-process loopback-only HTTP server mocking llama-server /v1/chat/completions."""

    def __init__(self, responses: list[str], *, raw_http_bodies: list[bytes] | None = None) -> None:
        self._responses = list(responses)
        self._raw_http_bodies = list(raw_http_bodies) if raw_http_bodies is not None else None
        self.received_payloads: list[dict[str, Any]] = []
        self._call_index = 0
        self._lock = threading.Lock()

        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                with parent._lock:
                    parent.received_payloads.append(payload)
                    idx = parent._call_index
                    parent._call_index += 1

                if parent._raw_http_bodies is not None:
                    body_bytes = parent._raw_http_bodies[min(idx, len(parent._raw_http_bodies) - 1)]
                else:
                    content = parent._responses[min(idx, len(parent._responses) - 1)]
                    body = {
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": content,
                                },
                            }
                        ]
                    }
                    body_bytes = json.dumps(body).encode("utf-8")

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body_bytes)))
                self.end_headers()
                self.wfile.write(body_bytes)

            def log_message(self, format: str, *args: object) -> None:
                return None

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    @property
    def call_count(self) -> int:
        with self._lock:
            return len(self.received_payloads)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


@contextmanager
def _running_mock_server(
    responses: list[str],
    *,
    raw_http_bodies: list[bytes] | None = None,
) -> Iterator[_MockLoopbackLlamaServer]:
    server = _MockLoopbackLlamaServer(responses, raw_http_bodies=raw_http_bodies)
    server.start()
    try:
        yield server
    finally:
        server.stop()


def _closed_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _seed_retriever(tmp_path: Path) -> tuple[HybridRetriever, DocumentChunk]:
    vault_root = tmp_path / "vault"
    vault_root.mkdir(parents=True, exist_ok=True)
    lancedb_dir = tmp_path / "state" / "lancedb"
    retriever = HybridRetriever(
        lancedb_dir=lancedb_dir,
        vault_root=vault_root,
        embedder=DeterministicHashEmbedder(dim=128),
    )
    chunk_cs = DocumentChunk(
        chunk_id="aaaaaaaaaaaaaaaa_p12_c0",
        file_sha256="a" * 64,
        rel_path="CS201/lectures/CS201_Graphs.pdf",
        filename="CS201_Graphs.pdf",
        subject="CS201",
        doc_type="lecture",
        page_number=12,
        page_start=12,
        page_end=13,
        chunk_index=0,
        char_offset=0,
        text=(
            "The Bellman-Ford algorithm computes single-source shortest paths in weighted directed "
            "graphs even with negative edge weights in O(VE) time and detects negative weight cycles."
        ),
    )
    chunk_phys = DocumentChunk(
        chunk_id="bbbbbbbbbbbbbbbb_p4_c0",
        file_sha256="b" * 64,
        rel_path="PHYS101/lectures/PHYS101_Optics.pdf",
        filename="PHYS101_Optics.pdf",
        subject="PHYS101",
        doc_type="lecture",
        page_number=4,
        page_start=4,
        page_end=4,
        chunk_index=0,
        char_offset=0,
        text="Snell's law relates the angles of incidence and refraction across optical media.",
    )
    retriever.index_chunks([chunk_cs, chunk_phys])
    return retriever, chunk_cs


# ---------------------------------------------------------------------------
# 1. Layer-1 Static System Prompt & GBNF Grammar Invariants
# ---------------------------------------------------------------------------


def test_qa_system_prompt_is_static_and_kv_cache_safe() -> None:
    assert isinstance(QA_SYSTEM_PROMPT, str)
    assert len(QA_SYSTEM_PROMPT.strip()) >= 80
    # Must contain zero dynamic timestamps or date tokens.
    for forbidden in ("datetime.now", "time.time", "date.today", "2025-", "2026-", "UTC"):
        assert forbidden not in QA_SYSTEM_PROMPT
    assert re.search(r"\b\d{4}-\d{2}-\d{2}\b", QA_SYSTEM_PROMPT) is None
    # Fixed schema segment must be valid canonical sorted JSON.
    parsed_schema = json.loads(FIXED_QA_SCHEMA_SEGMENT)
    assert FIXED_QA_SCHEMA_SEGMENT == json.dumps(parsed_schema, sort_keys=True)


def test_grounded_answer_gbnf_defines_required_rules_and_fields() -> None:
    assert "root ::=" in GROUNDED_ANSWER_GBNF
    for required_field in (
        "answer_markdown",
        "citations",
        "confidence",
        "refusal_reason",
        "status",
        "subject",
        "chunk_id",
        "filename",
        "rel_path",
        "page_number",
        "page_start",
        "page_end",
        "quote_span",
    ):
        assert required_field in GROUNDED_ANSWER_GBNF
    assert "GROUNDED" in GROUNDED_ANSWER_GBNF
    assert "REFUSED" in GROUNDED_ANSWER_GBNF


def test_all_gbnf_grammars_have_single_line_rules_and_compatible_quantifiers() -> None:
    """Regression test: llama.cpp GBNF treats newlines as rule terminators; forbid multi-line continuations."""
    import scholardesk

    rule_line_re = re.compile(r"^[a-zA-Z0-9_-]+\s*::=\s*.+$")
    brace_quantifier_re = re.compile(r"\{\d+(?:,\d*)?\}")

    discovered: dict[str, str] = {}
    for module_info in pkgutil.iter_modules(scholardesk.__path__):
        mod = importlib.import_module(f"scholardesk.{module_info.name}")
        for attr_name in dir(mod):
            if attr_name.endswith("_GBNF"):
                val = getattr(mod, attr_name)
                if isinstance(val, str):
                    discovered[f"{module_info.name}.{attr_name}"] = val

    # Ensure all known GBNF constants are discovered and verified.
    assert "qa_system_prompt.GROUNDED_ANSWER_GBNF" in discovered
    assert "topic_classifier.TOPIC_REFINEMENT_GBNF" in discovered
    assert "triage_stage_b.TRIAGE_PROPOSAL_GBNF" in discovered

    for qualified_name, grammar in discovered.items():
        non_empty_lines = [line for line in grammar.splitlines() if line.strip()]
        assert non_empty_lines, f"{qualified_name} must not be empty"
        assert any(line.startswith("root ::=") for line in non_empty_lines), (
            f"{qualified_name} must define a root rule"
        )
        for line_no, line in enumerate(non_empty_lines, start=1):
            assert rule_line_re.match(line), (
                f"{qualified_name} line {line_no} is not a complete single-line GBNF rule: {line!r}"
            )
            assert brace_quantifier_re.search(line) is None, (
                f"{qualified_name} line {line_no} uses unsupported brace quantifier: {line!r}"
            )

    # Verify schema field constraints remain intact across all 3 grammars.
    for field in ("confidence", "proposed_filename", "reason", "topic_slug"):
        assert f'\\"{field}\\"' in TOPIC_REFINEMENT_GBNF
    for field in (
        "confidence",
        "doc_type",
        "file_sha256",
        "op_type",
        "rationale",
        "src_rel_path",
        "subject",
        "target_rel_path",
    ):
        assert f'\\"{field}\\"' in TRIAGE_PROPOSAL_GBNF
    assert "delete" not in TRIAGE_PROPOSAL_GBNF.lower()


# ---------------------------------------------------------------------------
# 2. Ring-1 Containment: Loopback-Only URL & Mandatory Subject Filter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "remote_url",
    [
        "https://api.openai.com/v1",
        "https://api.anthropic.com",
        "http://192.168.1.5:8080",
        "http://0.0.0.0:8080",
        "http://user:pass@127.0.0.1:8080",
    ],
)
def test_non_loopback_llm_url_rejected_before_retrieval_or_network_io(
    tmp_path: Path, remote_url: str
) -> None:
    class _SpyRetriever:
        def __init__(self) -> None:
            self.called = False

        def search(self, *_args: Any, **_kwargs: Any) -> list[Any]:
            self.called = True
            return []

    spy = _SpyRetriever()
    with pytest.raises(LoopbackOnlyError):
        GroundedQAEngine(retriever=spy, llm_url=remote_url)  # type: ignore[arg-type]
    assert spy.called is False


@pytest.mark.parametrize("bad_subject", ["", "   ", "\t\n"])
def test_empty_subject_rejected_with_subject_filter_required(
    tmp_path: Path, bad_subject: str
) -> None:
    retriever, _ = _seed_retriever(tmp_path)
    engine = GroundedQAEngine(retriever=retriever, llm_url="http://127.0.0.1:8080")
    with pytest.raises(SubjectFilterRequiredError) as exc_info:
        engine.ask("What is Bellman-Ford?", subject=bad_subject)
    assert exc_info.value.code == "SUBJECT_FILTER_REQUIRED"


# ---------------------------------------------------------------------------
# 3. Happy Path (Mock Loopback HTTP Server) & Layer-5 Behavioral Trace
# ---------------------------------------------------------------------------


def test_grounded_answer_happy_path_with_verified_citations_and_trace(tmp_path: Path) -> None:
    retriever, chunk = _seed_retriever(tmp_path)
    valid_payload = json.dumps(
        {
            "answer_markdown": (
                "The Bellman-Ford algorithm computes single-source shortest paths in O(VE) time "
                "and supports negative edge weights [CS201_Graphs.pdf - Page 12]."
            ),
            "citations": [
                {
                    "chunk_id": chunk.chunk_id,
                    "filename": chunk.filename,
                    "rel_path": chunk.rel_path,
                    "page_number": chunk.page_start,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "quote_span": "computes single-source shortest paths in weighted directed graphs",
                }
            ],
            "confidence": 0.92,
            "refusal_reason": None,
            "status": "GROUNDED",
            "subject": "CS201",
        },
        sort_keys=True,
    )

    with _running_mock_server([valid_payload]) as server:
        engine = GroundedQAEngine(retriever=retriever, llm_url=server.base_url)
        result = engine.ask("How does Bellman-Ford handle negative weights?", subject="CS201")

    assert result.answer.status == "GROUNDED"
    assert result.answer.refusal_reason is None
    assert result.answer.subject == "CS201"
    assert len(result.answer.citations) == 1
    cit = result.answer.citations[0]
    assert cit.chunk_id == chunk.chunk_id
    assert cit.rel_path == chunk.rel_path
    assert cit.page_start == 12
    assert cit.page_end == 13

    # Layer-5 behavioral trace: mandatory search-before-answer.
    assert result.trace.events == ["hybrid_search", "llm_complete", "grounding_gate"]
    assert result.trace.events.index("hybrid_search") < result.trace.events.index("llm_complete")
    assert result.trace.subject == "CS201"
    assert chunk.chunk_id in result.trace.retrieved_chunk_ids
    assert result.trace.top_rrf_score > 0.0
    assert result.trace.cycles_used == 1
    assert result.trace.gate_verdict == "GROUNDED"

    # Verify KV-cache static system prompt and GBNF grammar were sent over loopback.
    assert server.call_count == 1
    sent = server.received_payloads[0]
    assert sent["cache_prompt"] is True
    assert sent["grammar"] == GROUNDED_ANSWER_GBNF
    assert sent["messages"][0]["role"] == "system"
    assert sent["messages"][0]["content"] == QA_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# 4. Layer-3 Fail-Closed Refusal Cases
# ---------------------------------------------------------------------------


def test_fail_closed_refused_on_zero_hits_with_zero_llm_calls(tmp_path: Path) -> None:
    retriever, _ = _seed_retriever(tmp_path)
    with _running_mock_server(["{}"]) as server:
        engine = GroundedQAEngine(retriever=retriever, llm_url=server.base_url)
        result = engine.ask("Explain quantum entanglement", subject="BIO999")

    assert server.call_count == 0
    assert result.answer.status == "REFUSED"
    assert result.answer.citations == []
    assert result.answer.refusal_reason is not None
    assert "insufficient_evidence" in result.answer.refusal_reason
    assert result.trace.events == ["hybrid_search", "grounding_gate"]
    assert result.trace.retrieved_chunk_ids == []
    assert result.trace.cycles_used == 0
    assert result.trace.gate_verdict == "REFUSED"


def test_fail_closed_refused_on_low_score_with_zero_llm_calls(tmp_path: Path) -> None:
    retriever, _ = _seed_retriever(tmp_path)
    with _running_mock_server(["{}"]) as server:
        engine = GroundedQAEngine(
            retriever=retriever,
            llm_url=server.base_url,
            min_score_threshold=0.95,
        )
        result = engine.ask("Bellman-Ford shortest paths", subject="CS201")

    assert server.call_count == 0
    assert result.answer.status == "REFUSED"
    assert result.answer.citations == []
    assert result.answer.refusal_reason is not None
    assert "insufficient_evidence" in result.answer.refusal_reason
    assert result.trace.cycles_used == 0
    assert result.trace.gate_verdict == "REFUSED"


def test_fail_closed_refused_on_unreachable_llama_server(tmp_path: Path) -> None:
    retriever, chunk = _seed_retriever(tmp_path)
    dead_port = _closed_loopback_port()
    engine = GroundedQAEngine(
        retriever=retriever,
        llm_url=f"http://127.0.0.1:{dead_port}",
        request_timeout_seconds=1.0,
    )
    result = engine.ask("What is Bellman-Ford?", subject="CS201")

    assert result.answer.status == "REFUSED"
    assert result.answer.citations == []
    assert result.answer.refusal_reason is not None
    assert "insufficient_evidence" in result.answer.refusal_reason
    assert chunk.chunk_id in result.trace.retrieved_chunk_ids
    assert result.trace.gate_verdict == "REFUSED"


def test_fail_closed_refused_on_malformed_llm_json(tmp_path: Path) -> None:
    retriever, _ = _seed_retriever(tmp_path)
    with _running_mock_server(["{not-valid-json"]) as server:
        engine = GroundedQAEngine(retriever=retriever, llm_url=server.base_url)
        result = engine.ask("What is Bellman-Ford?", subject="CS201")

    assert server.call_count == MAX_QA_CYCLES
    assert result.answer.status == "REFUSED"
    assert result.answer.citations == []
    assert result.answer.refusal_reason is not None
    assert "insufficient_evidence" in result.answer.refusal_reason
    assert result.trace.cycles_used == MAX_QA_CYCLES
    assert result.trace.gate_verdict == "REFUSED"


def test_fail_closed_refused_on_hallucinated_chunk_id(tmp_path: Path) -> None:
    retriever, chunk = _seed_retriever(tmp_path)
    hallucinated_payload = json.dumps(
        {
            "answer_markdown": "Bellman-Ford runs in O(VE) [CS201_Graphs.pdf - Page 12].",
            "citations": [
                {
                    "chunk_id": "ffffffffffffffff_p99_c0",
                    "filename": chunk.filename,
                    "rel_path": chunk.rel_path,
                    "page_number": chunk.page_start,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "quote_span": "Bellman-Ford algorithm",
                }
            ],
            "confidence": 0.90,
            "refusal_reason": None,
            "status": "GROUNDED",
            "subject": "CS201",
        }
    )

    with _running_mock_server([hallucinated_payload]) as server:
        engine = GroundedQAEngine(retriever=retriever, llm_url=server.base_url)
        result = engine.ask("What is Bellman-Ford?", subject="CS201")

    assert server.call_count == MAX_QA_CYCLES
    assert result.answer.status == "REFUSED"
    assert result.answer.citations == []
    assert result.answer.refusal_reason is not None
    assert "insufficient_evidence" in result.answer.refusal_reason
    assert result.trace.gate_verdict == "REFUSED"


def test_fail_closed_refused_on_wrong_page_start_in_citation(tmp_path: Path) -> None:
    retriever, chunk = _seed_retriever(tmp_path)
    wrong_page_payload = json.dumps(
        {
            "answer_markdown": "Bellman-Ford runs in O(VE) [CS201_Graphs.pdf - Page 99].",
            "citations": [
                {
                    "chunk_id": chunk.chunk_id,
                    "filename": chunk.filename,
                    "rel_path": chunk.rel_path,
                    "page_number": 99,
                    "page_start": 99,
                    "page_end": 99,
                    "quote_span": "Bellman-Ford algorithm",
                }
            ],
            "confidence": 0.88,
            "refusal_reason": None,
            "status": "GROUNDED",
            "subject": "CS201",
        }
    )

    with _running_mock_server([wrong_page_payload]) as server:
        engine = GroundedQAEngine(retriever=retriever, llm_url=server.base_url)
        result = engine.ask("What is Bellman-Ford?", subject="CS201")

    assert server.call_count == MAX_QA_CYCLES
    assert result.answer.status == "REFUSED"
    assert result.answer.citations == []
    assert result.trace.gate_verdict == "REFUSED"


def test_fail_closed_refused_on_missing_inline_citation(tmp_path: Path) -> None:
    retriever, chunk = _seed_retriever(tmp_path)
    missing_inline_payload = json.dumps(
        {
            "answer_markdown": "Bellman-Ford runs in O(VE) time and handles negative weights.",
            "citations": [
                {
                    "chunk_id": chunk.chunk_id,
                    "filename": chunk.filename,
                    "rel_path": chunk.rel_path,
                    "page_number": chunk.page_start,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "quote_span": "Bellman-Ford algorithm",
                }
            ],
            "confidence": 0.91,
            "refusal_reason": None,
            "status": "GROUNDED",
            "subject": "CS201",
        }
    )

    with _running_mock_server([missing_inline_payload]) as server:
        engine = GroundedQAEngine(retriever=retriever, llm_url=server.base_url)
        result = engine.ask("What is Bellman-Ford?", subject="CS201")

    assert server.call_count == MAX_QA_CYCLES
    assert result.answer.status == "REFUSED"
    assert result.answer.citations == []
    assert result.trace.gate_verdict == "REFUSED"


def test_grounded_retry_succeeds_after_cycle_1_citation_error(tmp_path: Path) -> None:
    retriever, chunk = _seed_retriever(tmp_path)
    bad_first = json.dumps(
        {
            "answer_markdown": "Bellman-Ford runs in O(VE) [CS201_Graphs.pdf - Page 12].",
            "citations": [
                {
                    "chunk_id": "deadbeefdeadbeef_p1_c0",
                    "filename": chunk.filename,
                    "rel_path": chunk.rel_path,
                    "page_number": chunk.page_start,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "quote_span": "Bellman-Ford algorithm",
                }
            ],
            "confidence": 0.85,
            "refusal_reason": None,
            "status": "GROUNDED",
            "subject": "CS201",
        }
    )
    good_second = json.dumps(
        {
            "answer_markdown": "Bellman-Ford runs in O(VE) [CS201_Graphs.pdf - Page 12].",
            "citations": [
                {
                    "chunk_id": chunk.chunk_id,
                    "filename": chunk.filename,
                    "rel_path": chunk.rel_path,
                    "page_number": chunk.page_start,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "quote_span": "Bellman-Ford algorithm",
                }
            ],
            "confidence": 0.93,
            "refusal_reason": None,
            "status": "GROUNDED",
            "subject": "CS201",
        }
    )

    with _running_mock_server([bad_first, good_second]) as server:
        engine = GroundedQAEngine(retriever=retriever, llm_url=server.base_url)
        result = engine.ask("What is Bellman-Ford?", subject="CS201")

    assert server.call_count == 2
    assert result.answer.status == "GROUNDED"
    assert result.trace.cycles_used == 2
    assert len(result.validation_errors) == 1
    assert "[VALIDATION_DIAGNOSTICS]" in server.received_payloads[1]["messages"][1]["content"]


def test_grounding_gate_rejects_mismatched_rel_path(tmp_path: Path) -> None:
    retriever, chunk = _seed_retriever(tmp_path)
    hits = retriever.search("Bellman-Ford", subject="CS201", top_k=3)
    gate = GroundingGate()
    tampered = json.dumps(
        {
            "answer_markdown": "Bellman-Ford runs in O(VE) [CS201_Graphs.pdf - Page 12].",
            "citations": [
                {
                    "chunk_id": chunk.chunk_id,
                    "filename": chunk.filename,
                    "rel_path": "CS201/lectures/OTHER_FILE.pdf",
                    "page_number": chunk.page_start,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "quote_span": "Bellman-Ford algorithm",
                }
            ],
            "confidence": 0.90,
            "refusal_reason": None,
            "status": "GROUNDED",
            "subject": "CS201",
        }
    )
    answer, error = gate.verify_answer(tampered, requested_subject="CS201", retrieved_hits=hits)
    assert answer is None
    assert error is not None and "rel_path" in error


def test_normalizes_empty_refusal_reason_long_utf8_quote_span_and_bounds_max_tokens(
    tmp_path: Path,
) -> None:
    """Harmless small-model formatting quirks are normalized while max_tokens is explicitly bounded."""
    retriever, chunk = _seed_retriever(tmp_path)
    long_vi_quote = (
        "Thuật toán Bellman-Ford tính đường đi ngắn nhất từ một đỉnh nguồn trong đồ thị có hướng "
        "có trọng số âm với độ phức tạp O(VE) và phát hiện chu trình âm. "
    ) * 5
    assert len(long_vi_quote) > MAX_QUOTE_SPAN_CHARS

    quirky_payload = json.dumps(
        {
            "answer_markdown": (
                "Thuật toán Bellman-Ford tìm đường đi ngắn nhất với cạnh âm [CS201_Graphs.pdf - Page 12]."
            ),
            "citations": [
                {
                    "chunk_id": chunk.chunk_id,
                    "filename": chunk.filename,
                    "rel_path": chunk.rel_path,
                    "page_number": chunk.page_start,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "quote_span": long_vi_quote,
                }
            ],
            "confidence": 0.91,
            "refusal_reason": "   ",
            "status": "GROUNDED",
            "subject": "CS201",
        },
        ensure_ascii=False,
    )

    with _running_mock_server([quirky_payload]) as server:
        engine = GroundedQAEngine(retriever=retriever, llm_url=server.base_url)
        result = engine.ask("Thuật toán Bellman-Ford hoạt động thế nào?", subject="CS201")

    assert result.answer.status == "GROUNDED"
    assert result.answer.refusal_reason is None
    assert len(result.answer.citations) == 1
    truncated_quote = result.answer.citations[0].quote_span
    assert 1 <= len(truncated_quote) <= MAX_QUOTE_SPAN_CHARS
    # Verify UTF-8 round-trip integrity after truncation.
    assert truncated_quote.encode("utf-8").decode("utf-8") == truncated_quote
    assert server.received_payloads[0]["max_tokens"] == DEFAULT_QA_MAX_TOKENS


def test_schema_validation_errors_surface_compact_field_diagnostics_and_reject_grounding_violations(
    tmp_path: Path,
) -> None:
    """Real grounding violations remain strictly rejected with compact 'field: msg' diagnostics."""
    retriever, chunk = _seed_retriever(tmp_path)
    hits = retriever.search("Bellman-Ford", subject="CS201", top_k=3)
    gate = GroundingGate()

    # 1. Missing citations on GROUNDED answer must still fail closed with clear reason.
    missing_citations = json.dumps(
        {
            "answer_markdown": "Bellman-Ford runs in O(VE) [CS201_Graphs.pdf - Page 12].",
            "citations": [],
            "confidence": 0.90,
            "refusal_reason": "",
            "status": "GROUNDED",
            "subject": "CS201",
        }
    )
    ans1, err1 = gate.verify_answer(missing_citations, requested_subject="CS201", retrieved_hits=hits)
    assert ans1 is None
    assert err1 is not None
    assert "citations" in err1

    # 2. Bad page bounds (page_end < page_start) must fail closed and surface field path.
    bad_page_bounds = json.dumps(
        {
            "answer_markdown": "Bellman-Ford runs in O(VE) [CS201_Graphs.pdf - Page 12].",
            "citations": [
                {
                    "chunk_id": chunk.chunk_id,
                    "filename": chunk.filename,
                    "rel_path": chunk.rel_path,
                    "page_number": 12,
                    "page_start": 12,
                    "page_end": 10,
                    "quote_span": "Bellman-Ford algorithm",
                }
            ],
            "confidence": 0.90,
            "refusal_reason": "",
            "status": "GROUNDED",
            "subject": "CS201",
        }
    )
    ans2, err2 = gate.verify_answer(bad_page_bounds, requested_subject="CS201", retrieved_hits=hits)
    assert ans2 is None
    assert err2 is not None
    assert "citations.0" in err2
    assert "page_end" in err2

    # 3. Invalid / hallucinated chunk_id must still be strictly rejected.
    bad_chunk_id = json.dumps(
        {
            "answer_markdown": "Bellman-Ford runs in O(VE) [CS201_Graphs.pdf - Page 12].",
            "citations": [
                {
                    "chunk_id": "0000000000000000_p12_c9",
                    "filename": chunk.filename,
                    "rel_path": chunk.rel_path,
                    "page_number": chunk.page_start,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "quote_span": "Bellman-Ford algorithm",
                }
            ],
            "confidence": 0.90,
            "refusal_reason": "",
            "status": "GROUNDED",
            "subject": "CS201",
        }
    )
    ans3, err3 = gate.verify_answer(bad_chunk_id, requested_subject="CS201", retrieved_hits=hits)
    assert ans3 is None
    assert err3 is not None
    assert "Hallucinated citation chunk_id" in err3
